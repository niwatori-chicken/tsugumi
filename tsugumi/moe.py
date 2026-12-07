"""Sparse MoE block of Qwen3.5/3.6-MoE (e.g. Qwen3.6-35B-A3B). Work in progress (branch moe-probe, doc/12).

Method B (this file, for correctness and a baseline): every row goes through all E routed experts as a few dense
matmuls, and the router's weights (zero for the experts not in a row's top k) are applied in between, so the shapes
do not depend on the routing and both the T-row decode trace and the large-T prefill trace work unchanged.

Experts are stored in groups of G: per group gate [H, G*I], up [H, G*I] (expert j of the group in columns j*I..)
and down [G*I, H] (expert j in rows j*I..; K padded to the gate's padded N). For a group,
  a = silu(x @ gate) * (x @ up) * (R_g @ X_g),   out += a @ down
where R_g [rows, G] are the routing weights of the group's experts and X_g [G, Np] the 0/1 matrix that spreads
expert j's weight over its I columns. The sum over the group's experts is the down matmul's K loop.
Routing weights: softmax over the logits >= the k-th largest one (== softmax over all, renormalized over top k).
TSUGUMI_MOE_ROUTED=0 skips the routed experts (shared expert + router only)."""
import os

import torch
import ttnn

from .env import env
from .ops import DecodeLinear, has_cache

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG


def make_mlp(dev, sd, prefix, H, tc, prec, cache_prefix):
    """The MLP of a decoder layer: MoEDecode when the checkpoint has a router, else the dense MLPDecode."""
    from .model import MLPDecode
    if prefix + "gate.weight" in sd:
        return MoEDecode(dev, sd, prefix, H, tc, prec, cache_prefix)
    return MLPDecode(dev, sd, prefix, H, tc["intermediate_size"], prec, cache_prefix)


class MoEDecode:
    def __init__(self, dev, sd, prefix, H, tc, prec, cache_prefix):
        from .model import MLPDecode
        self.dev, self.H = dev, H
        self.E, self.k = tc["num_experts"], tc["num_experts_per_tok"]
        I = self.I = tc["moe_intermediate_size"]
        self.shared = MLPDecode(dev, sd, prefix + "shared_expert.", H, tc["shared_expert_intermediate_size"], prec,
                                cache_prefix + ".shared")
        # router logits and the shared expert's gate logit in one matmul: [H, E + 1] (bfp8: the choice of experts is
        # discrete, so the router is kept finer than the bfp4 weights)
        cf = cache_prefix + ".router"
        rdt = ttnn.bfloat8_b
        w = None
        if not has_cache(cf, rdt):
            w = torch.cat([sd[prefix + "gate.weight"], sd[prefix + "shared_expert_gate.weight"]], 0).T.contiguous()
            w = w.to(torch.bfloat16)
        self.router = DecodeLinear(dev, w, rdt, cache_file=cf, shape=(H, self.E + 1), name="moe_router")
        self.routed = env("MOE_ROUTED", "1") == "1"
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                   fp32_dest_acc_en=True, packer_l1_acc=True)
        self.groups = []
        if not self.routed:
            return
        self.impl = env("MOE_IMPL", "C")
        if self.impl == "C":
            self._init_c(dev, sd, prefix, H, prec, cache_prefix)
            return
        G = self.G = int(env("MOE_GROUP", "32"))
        gu_dt, dn_dt = prec["mlp_gu"], prec["mlp_down"]
        gu = dn = None
        for g in range(self.E // G):
            cg = f"{cache_prefix}.ex{G}.{g}"
            need = not all(has_cache(f"{cg}.{s}", d) for s, d in (("gate", gu_dt), ("up", gu_dt), ("down", dn_dt)))
            wg = wu = wd = None
            if need:
                if gu is None:
                    gu = sd[prefix + "experts.gate_up_proj"]  # [E, 2I, H]
                    dn = sd[prefix + "experts.down_proj"]  # [E, H, I]
                blk = gu[g * G:(g + 1) * G]  # [G, 2I, H]
                wg = blk[:, :I].permute(2, 0, 1).reshape(H, G * I).contiguous().to(torch.bfloat16)
                wu = blk[:, I:].permute(2, 0, 1).reshape(H, G * I).contiguous().to(torch.bfloat16)
            lg = DecodeLinear(dev, wg, gu_dt, cache_file=f"{cg}.gate", shape=(H, G * I), name="moe_gate")
            lu = DecodeLinear(dev, wu, gu_dt, cache_file=f"{cg}.up", shape=(H, G * I), name="moe_up")
            Kp = lg.Np
            if need:
                wd = dn[g * G:(g + 1) * G].permute(0, 2, 1).reshape(G * I, H).to(torch.bfloat16)
                wd = torch.nn.functional.pad(wd, (0, 0, 0, Kp - G * I))
            ld = DecodeLinear(dev, wd, dn_dt, cache_file=f"{cg}.down", shape=(Kp, H), name="moe_down")
            del wg, wu, wd
            self.groups.append((lg, lu, ld))
        del gu, dn
        X = torch.zeros(1, 1, 32, Kp)
        for j in range(G):
            X[0, 0, j, j * I:(j + 1) * I] = 1.0
        self.X = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # rows >= G zero

    # ---- method C: rows sorted by expert, grouped GEMM (tsugumi/moe_gemm.py) ----
    def _init_c(self, dev, sd, prefix, H, prec, cache_prefix):
        from .ops import load_or_convert
        from .moe_gemm import MoEGemm
        E, I = self.E, self.I
        gu = dn = None
        cg, cd = f"{cache_prefix}.exC.gu", f"{cache_prefix}.exC.dn"
        dt = ttnn.bfloat4_b
        w = None
        if not has_cache(cg, dt):
            gu = sd[prefix + "experts.gate_up_proj"]  # [E, 2I, H]: gate rows then up rows
            w = gu.transpose(1, 2).reshape(1, 1, E * H, 2 * I).contiguous().to(torch.bfloat16)
        self.w_gu = load_or_convert(dev, w, dt, _DRAM, cg)
        del w, gu
        w = None
        if not has_cache(cd, dt):
            dn = sd[prefix + "experts.down_proj"]  # [E, H, I]
            w = dn.transpose(1, 2).reshape(1, 1, E * I, H).contiguous().to(torch.bfloat16)
        self.w_dn = load_or_convert(dev, w, dt, _DRAM, cd)
        del w, dn
        # bank-local layout (tsugumi/moe_bl.py): built on the device from the cached interleaved stacks, which are
        # then freed (decode streams one bank per core; prefill's MoEGemm addresses the same layout)
        self.bl = env("MOE_BL", "1") == "1"
        # the shared expert as expert E of the bank-local weights (decode modes with the top k in the kernel: one
        # more slot, no shared-expert ops and no combine op); only when its own weights are bfp4 too (no change of
        # precision: Qwen3.6's "mixed" keeps its down projection bfp8)
        self.shared_in = (self.bl and env("MOE_SHARED_IN", "1") == "1" and self.shared.w1.N == I
                          and prec["mlp_gu"] == dt and prec["mlp_down"] == dt)
        if self.bl:
            from .moe_bl import to_bank_layout
            sh = None
            if self.shared_in:
                sp = prefix + "shared_expert."
                cs = (f"{cache_prefix}.exC.sgu", f"{cache_prefix}.exC.sdn")
                w = None
                if not has_cache(cs[0], dt):  # [H, 2I]: gate columns then up columns
                    w = torch.cat([sd[sp + "gate_proj.weight"], sd[sp + "up_proj.weight"]], 0).T.contiguous()
                    w = w.reshape(1, 1, H, 2 * I).to(torch.bfloat16)
                s_gu = load_or_convert(dev, w, dt, _DRAM, cs[0])
                w = None
                if not has_cache(cs[1], dt):  # [I, H]
                    w = sd[sp + "down_proj.weight"].T.contiguous().reshape(1, 1, I, H).to(torch.bfloat16)
                s_dn = load_or_convert(dev, w, dt, _DRAM, cs[1])
                del w
                sh = (s_gu, s_dn)
            gu_bl, dn_bl = to_bank_layout(dev, self.w_gu, self.w_dn, H, I, E, shared=sh)
            ttnn.deallocate(self.w_gu)
            ttnn.deallocate(self.w_dn)
            if sh is not None:
                ttnn.deallocate(sh[0])
                ttnn.deallocate(sh[1])
            self.w_gu, self.w_dn = gu_bl, dn_bl
        self.dec = {}  # T -> MoEDecodeExperts / MoEDecodeBL (T-row decode modes)
        self.eng = None  # set by the engine (current mode's T)
        self.mm_gu = MoEGemm(dev, H, 2 * I, NN=int(env("MOE_NN_GU", "16")), RT=1, CT=4, layout=1 if self.bl else 0)
        # gate/up GEMM writing silu(gate) * up (bank-local weights only; TSUGUMI_MOE_PF_FUSE=0: two outputs + op)
        self.mm_gf = MoEGemm(dev, H, 2 * I, NN=int(env("MOE_NN_GU", "16")), RT=1, CT=4, layout=1, fuse=True) \
            if self.bl else None
        self.mm_dn = MoEGemm(dev, I, H, NN=int(env("MOE_NN_DN", "32")), RT=1, CT=4, layout=2 if self.bl else 0)
        self.zrows = ttnn.from_torch(torch.zeros(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev)

    def _routed_c(self, h, logits, overlap=None):
        """h [1,1,T,H] DRAM TILE, logits [1,1,T,E] -> routed experts' output [1,1,T,H] DRAM (host round trip for
        the schedule). overlap: device work independent of the routing (the shared expert), enqueued while the host
        waits for the top-k and builds the schedule (TSUGUMI_MOE_PF_ASYNC, default 1: the top-k is read without
        blocking; the device ran idle ~0.6 ms a layer there, doc/14) -> (output, overlap())."""
        import numpy as np
        T, H, E, k, I = h.shape[-2], self.H, self.E, self.k, self.I
        prof = env("MOE_PF_PROF", "0")  # wall time per stage into self.pf_prof: 1 synchronizing, 2 host only
        if prof != "0":
            import time as _t
            self.pf_prof = getattr(self, "pf_prof", {})
            sync = prof == "1"
            if sync:
                ttnn.synchronize_device(self.dev)
            _tl = [_t.perf_counter()]

            def tick(lab):
                if sync:
                    ttnn.synchronize_device(self.dev)
                _tl.append(_t.perf_counter())
                self.pf_prof[lab] = self.pf_prof.get(lab, 0.0) + _tl[-1] - _tl[-2]
        else:
            tick = lambda lab: None
        val, idx = ttnn.topk(logits, k=k, dim=-1, largest=True, sorted=True)
        tick("topk")
        comb = env("MOE_PF_COMB", "1") == "1" and H % 512 == 0 and self.mm_dn.RT == 1
        if comb and self.mm_gf is not None and env("MOE_PF_FUSE", "1") == "1" and env("MOE_PF_GATH", "1") == "1" \
                and env("MOE_PF_DEV", "1") == "1" and T % 32 == 0:
            return self._routed_dev(h, val, idx, overlap, tick)
        extra, hr = None, None
        if comb and env("MOE_PF_ASYNC", "1") == "1":
            hv = ttnn.from_device(val, blocking=False)
            hi = ttnn.from_device(idx, blocking=False)
            ev = ttnn.record_event(self.dev, ttnn.QueueId(0))
            hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM)
            extra = overlap() if overlap is not None else None
            tick("enqueue shared")
            ttnn.event_synchronize(ev)
            tick("wait top-k")
            wv = torch.softmax(ttnn.to_torch(hv).reshape(T, k).float(), dim=-1).to(torch.bfloat16)
            ix = ttnn.to_torch(hi).reshape(T, k).to(torch.int64).numpy()
            ttnn.deallocate(val)
            ttnn.deallocate(idx)
        else:
            extra = overlap() if overlap is not None else None
            if comb:  # routing weights on the host (softmax over the top k in fp32): they go in the combine's table
                wv = torch.softmax(ttnn.to_torch(val).reshape(T, k).float(), dim=-1).to(torch.bfloat16)
            else:
                w = ttnn.softmax(val, dim=-1, compute_kernel_config=self.ck)
            ttnn.deallocate(val)
            ix = ttnn.to_torch(idx).reshape(T, k).to(torch.int64).numpy()
            ttnn.deallocate(idx)
        tick("readback")
        # schedule: rows sorted by expert, each expert's rows padded to whole row tiles
        ef = ix.reshape(-1)
        order = np.argsort(ef.astype(np.int16), kind="stable")  # int16: radix sort (12x faster than int64)
        cnt = np.bincount(ef, minlength=E)
        tiles = (cnt + 31) // 32
        toff = np.concatenate([[0], np.cumsum(tiles)[:-1]])
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        # sorted entry j (expert es[j]) goes to row toff[e] * 32 + j - start[e]; entry i is token i // k
        p = np.arange(len(ef), dtype=np.int32) + (toff * 32 - start).astype(np.int32)[ef[order]]
        pos = np.empty(len(ef), dtype=np.int32)
        pos[order] = p
        Rm = -(-(T * k + 31 * E) // 32) * 32  # fixed per T: every row count fits
        src = np.full(Rm, T, dtype=np.int32)  # rows not used: a zero row (index T)
        src[p] = order // k
        up = lambda a, dt, lay: ttnn.from_torch(torch.from_numpy(a), dtype=dt, layout=lay, device=self.dev)
        if not comb:
            src_t = up(src.reshape(1, Rm), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            pos_t = up(pos.reshape(T, k).T.copy().astype(np.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)  # [k, T]
        tick("schedule")
        # gather the rows: X[r] = h[src[r]]
        gath = comb and self.mm_gf is not None and env("MOE_PF_FUSE", "1") == "1" and env("MOE_PF_GATH", "1") == "1"
        if gath:  # the fused gate/up GEMM reads the rows itself (moe_gemm GATH)
            if hr is None:
                hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM)
            st = up(src.reshape(Rm // 32, 32).astype(np.uint32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            tick("gather")
            a2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev,
                                                _DRAM)
            self.mm_gf(hr, self.w_gu, a2, self.mm_gf.units(tiles, toff), gather=(hr, st, T))
            ttnn.deallocate(hr)
            ttnn.deallocate(st)
            tick("gemm gu")
        elif comb:
            if hr is None:
                hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM)
            st = up(src.reshape(Rm // 32, 32).astype(np.uint32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            X = self._pf_gather(hr, st, Rm, T)
            ttnn.deallocate(hr)
            ttnn.deallocate(st)
        else:
            X = self._gather_old(h, src_t, Rm, T)
        if not gath:
            tick("gather")
        al = lambda: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                    self.dev, _DRAM)
        if gath:
            pass
        elif self.mm_gf is not None and env("MOE_PF_FUSE", "1") == "1":
            a2 = al()
            self.mm_gf(X, self.w_gu, a2, self.mm_gf.units(tiles, toff))  # silu(gate) * up
            ttnn.deallocate(X)
            tick("gemm gu")
        else:
            g, u = al(), al()
            # gate and up halves straight into two tensors
            self.mm_gu(X, self.w_gu, g, self.mm_gu.units(tiles, toff), Y2=u)
            ttnn.deallocate(X)
            tick("gemm gu")
            a2 = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=_DRAM)
            ttnn.deallocate(g)
            ttnn.deallocate(u)
            tick("silu*u")
        if comb:
            tbl = np.empty((T, 2 * k), dtype=np.uint32)
            tbl[:, :k] = pos.reshape(T, k)
            tbl[:, k:] = wv.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF
            Y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, H]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                               self.dev, _DRAM)
            self.mm_dn(a2, self.w_dn, Y, self.mm_dn.units(tiles, toff))  # rows written untilized
            ttnn.deallocate(a2)
            tick("gemm dn")
            tb = up(tbl, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            out = self._pf_combine(Y, tb, T)
            tick("combine")
            ttnn.deallocate(Y)
            ttnn.deallocate(tb)
            return (out, extra) if overlap is not None else out
        Y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, _DRAM)
        self.mm_dn(a2, self.w_dn, Y, self.mm_dn.units(tiles, toff))
        ttnn.deallocate(a2)
        tick("gemm dn")
        # combine: out[t] = sum_j Y[pos[t, j]]
        Yr = ttnn.reshape(ttnn.to_layout(Y, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM), (Rm, H))
        ttnn.deallocate(Y)
        O = ttnn.embedding(pos_t, Yr, layout=ttnn.TILE_LAYOUT, memory_config=_DRAM)  # [k, T, H]
        ttnn.deallocate(Yr)
        ttnn.deallocate(pos_t)
        O = ttnn.reshape(O, (1, k, T, H))
        # routing weights [T, k] -> [1, k, T, 1], applied per gathered row
        wT = ttnn.reshape(ttnn.to_layout(ttnn.transpose(w, -2, -1), ttnn.ROW_MAJOR_LAYOUT), (1, k, T, 1))
        wT = ttnn.to_layout(wT, ttnn.TILE_LAYOUT)
        ttnn.deallocate(w)
        Ow = ttnn.multiply(O, wT, memory_config=_DRAM)
        ttnn.deallocate(O)
        ttnn.deallocate(wT)
        out = ttnn.sum(Ow, dim=1, keepdim=True, memory_config=_DRAM)
        ttnn.deallocate(Ow)
        tick("combine")
        return (out, extra) if overlap is not None else out

    def _routed_dev(self, h, val, idx, overlap, tick):
        """_routed_c with the schedule made on the device (kernels/moe_route.cpp, TSUGUMI_MOE_PF_DEV, default 1): no
        host round trip, so the device runs the layer without waiting (the host ~0.65 ms a layer, doc/14)."""
        T, H, E, k, I = h.shape[-2], self.H, self.E, self.k, self.I
        Rm = -(-(T * k + 31 * E) // 32) * 32
        ws = ttnn.softmax(val, dim=-1, compute_kernel_config=self.ck, memory_config=_DRAM)
        ttnn.deallocate(val)
        hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM)
        st, tb, sg, sd = self._pf_route(idx, ws, T, Rm)
        ttnn.deallocate(idx)
        ttnn.deallocate(ws)
        tick("route")
        extra = overlap() if overlap is not None else None
        tick("enqueue shared")
        a2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, _DRAM)
        ws_ = env("MOE_PF_WS", "1") == "1"  # routing weights applied in the gate/up GEMM: combine just sums
        self.mm_gf.launch(hr, self.w_gu, a2, sg, gather=(hr, st, T), wscale=ws_)  # gather + gate/up + silu * up
        for t in (hr, st, sg):
            ttnn.deallocate(t)
        tick("gemm gu")
        Y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, H]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.dev,
                                           _DRAM)
        self.mm_dn.launch(a2, self.w_dn, Y, sd)
        ttnn.deallocate(a2)
        ttnn.deallocate(sd)
        tick("gemm dn")
        # the shared expert's output added in the combine (TSUGUMI_MOE_PF_CTILE, default 1: tilized in the kernel)
        ctile = env("MOE_PF_CTILE", "1") == "1"
        out = self._pf_combine(Y, tb, T, now=ws_, add=extra if ctile else None, tiled=ctile)
        ttnn.deallocate(Y)
        ttnn.deallocate(tb)
        tick("combine")
        if ctile and extra is not None:
            ttnn.deallocate(extra)
            extra = None  # (in out)
        return (out, extra) if overlap is not None else out

    def _pf_route(self, idx, ws, T, Rm):
        """kernels/moe_route.cpp on one core: idx [T, k] uint16 / ws [T, k] bf16 (TILE) -> SRC [Rm/32, 32], TBL [T, 2k],
        the gate/up and down GEMM schedules [n cores, SW] (row-major uint32, DRAM)."""
        import os as _os
        E, k = self.E, self.k
        g, d = self.mm_gf, self.mm_dn
        nc = len(g.coords)
        assert g.U == d.U and g.nr_max == d.nr_max
        assert max(g.max_units(Rm, E), d.max_units(Rm, E)) <= nc * g.U, "raise MoEGemm U"
        mc = _os.environ.get("MOE_ROUTE_MC", "1") == "1"  # C + 2 cores (moe_route_mc.cpp); 0: one core
        TT = T // 32
        C = max(c for c in range(1, 17) if TT % c == 0) if mc else 1
        mk = lambda mem, *s: ttnn.allocate_tensor_on_device(ttnn.Shape(list(s)), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                                            self.dev, mem)
        # SRC in L1 for the multi-core one (its entries are scattered by inline writes, which DRAM does not take)
        st = mk(ttnn.L1_MEMORY_CONFIG if mc else _DRAM, 1, 1, Rm // 32, 32)
        tb, sg, sd = mk(_DRAM, 1, 1, T, 2 * k), mk(_DRAM, 1, 1, nc, g.SW), mk(_DRAM, 1, 1, nc, d.SW)
        ins = [idx, ws, st, tb, sg, sd]
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        ct = [T, k, E, Rm, nc, g.U, g.SW, g.nr_max, g.Nt // g.NN, g.NN // 2, d.Nt // d.NN, d.NN] + ([C] if mc else [])
        for t in ins:
            ct += acc(t)
        crt = [t.buffer_address() for t in ins]
        gx = self.dev.compute_with_storage_grid_size().x
        if mc:
            scratch = C * E * 4 + (TT // C) * 2048 + (T // C) * 2 * k * 4 + 128 + E * 4 + nc * g.U * 16 + nc * g.SW * 4
            for c in range(C + 2):
                w = self.dev.worker_core_from_logical_core(ttnn.CoreCoord(c % gx, c // gx))
                crt += [w.x, w.y]
            core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, (C + 1) // gx))])
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core, initial_value=0) for i in (0, 1)]
        else:
            scratch = TT * 2048 + Rm * 4 + T * 2 * k * 4 + nc * g.U * 16 + nc * g.SW * 4
            core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
            sems = []
        scratch = -(-scratch // 4096) * 4096
        kd = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "kernels")
        prog = ttnn.ProgramDescriptor(kernels=[ttnn.KernelDescriptor(
            kernel_source=_os.path.join(kd, "moe_route_mc.cpp" if mc else "moe_route.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core, compile_time_args=ct, common_runtime_args=crt, config=ttnn.ReaderConfigDescriptor(),
            defines=[("ROUTE_SKIP", _os.environ.get("ROUTE_SKIP", "0")), ("GRID_X", str(gx))])],
            cbs=[ttnn.CBDescriptor(total_size=scratch, core_ranges=core, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=4096)])],
            semaphores=sems)
        ttnn.generic_op(ins, prog)
        return st, tb, sg, sd

    def _gather_old(self, h, src_t, Rm, T):
        """X [Rm, H] tiled = rows src of [h; zero row] (concat + to_layout + embedding)."""
        H = self.H
        hz = ttnn.concat([h, self.zrows], dim=2, memory_config=_DRAM)
        hz_rm = ttnn.reshape(ttnn.to_layout(hz, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM), (T + 32, H))
        ttnn.deallocate(hz)
        X = ttnn.embedding(src_t, hz_rm, layout=ttnn.TILE_LAYOUT, memory_config=_DRAM)
        ttnn.deallocate(hz_rm)
        ttnn.deallocate(src_t)
        return ttnn.reshape(X, (1, 1, Rm, H))

    def _pf_kernels(self):
        import os as _os
        g = self.dev.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        kd = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "kernels")
        kern = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=_os.path.join(kd, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores, compile_time_args=ct, common_runtime_args=rt,
            defines=[("GRID_X", str(g.x)), ("PFC_DBG", _os.environ.get("PFC_DBG", "0"))], config=cfg)
        cb = lambda i, n, dt, ps: ttnn.CBDescriptor(total_size=n * ps, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
        return g.x * g.y, kern, cb

    def _pf_gather(self, HR, SRC, Rm, T, CW=256):
        """X [1,1,Rm,H] tiled = rows SRC of HR (row-major [T, H]; SRC >= T: zero rows) (kernels/moe_pf_gather_*)."""
        H = self.H
        RT, NB, PT = Rm // 32, H // CW, CW // 32
        nmax, kern, cb = self._pf_kernels()
        nc = min(nmax, RT * NB)
        X = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, _DRAM)
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        ck = ttnn.ComputeConfigDescriptor()
        ck.fp32_dest_acc_en = False
        prog = ttnn.ProgramDescriptor(kernels=[
            kern("moe_pf_gather_reader.cpp", [RT, NB, nc, 2 * CW, T] + acc(HR) + acc(SRC),
                 [HR.buffer_address(), SRC.buffer_address()], ttnn.ReaderConfigDescriptor()),
            kern("moe_pf_gather_writer.cpp", [RT, NB, nc, PT] + acc(X), [X.buffer_address()],
                 ttnn.WriterConfigDescriptor()),
            kern("moe_pf_gather_compute.cpp", [RT, NB, nc, PT], [], ck)],
            cbs=[cb(0, 2 * PT, ttnn.bfloat16, 2048), cb(2, 2 * PT, ttnn.bfloat16, 2048), cb(5, 1, ttnn.uint32, 128)])
        ttnn.generic_op([HR, SRC, X], prog)
        return X

    def _pf_combine(self, Y, TBL, T, now=False, add=None, tiled=False):
        """out [1,1,T,H] TILE = sum_j w[t, j] * Y[pos[t, j]] (kernels/moe_pf_comb_*.cpp): Y row-major [Rm, H], TBL
        row-major uint32 [T, 2k] (pos, then bf16 weight bits). now: Y rows already weighted (the weights unused).
        tiled: the kernel tilizes its blocks (no tilize op); add (tiled): + add [1,1,T,H] TILE (the shared expert)."""
        assert add is None or tiled
        import os as _os
        H, k = self.H, self.k
        CW = int(_os.environ.get("PFC_CW", "512"))  # columns of a block (rows read as CW*2 bytes; 256: 431 -> 387 us)
        PT = CW // 32  # 2 KB pseudo-tiles of a slot's [32, CW] block (a multiple of 4)
        TT, NB = T // 32, H // CW
        g = self.dev.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        nc = min(g.x * g.y, TT * NB)
        O = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, H]), ttnn.bfloat16,
                                           ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT, self.dev, _DRAM)
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        kd = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "kernels")
        kern = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=_os.path.join(kd, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores, compile_time_args=ct, common_runtime_args=rt,
            defines=[("GRID_X", str(g.x)), ("PFC_DBG", _os.environ.get("PFC_DBG", "0")),
                     ("PFC_NOW", "1" if now else "0"), ("PFC_TILE", "1" if tiled else "0"),
                     ("PFC_ADD", "1" if add is not None else "0")],
            config=cfg)
        cb = lambda i, n, dt, ps: ttnn.CBDescriptor(total_size=n * ps, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
        ck = ttnn.ComputeConfigDescriptor()
        ck.math_fidelity = ttnn.MathFidelity.HiFi4
        ck.fp32_dest_acc_en = True
        ck.math_approx_mode = False
        prog = ttnn.ProgramDescriptor(kernels=[
            kern("moe_pf_comb_reader.cpp", [TT, NB, k, nc, 2 * CW] + acc(Y) + acc(TBL) + (acc(add) if add else []),
                 [Y.buffer_address(), TBL.buffer_address()] + ([add.buffer_address()] if add else []),
                 ttnn.ReaderConfigDescriptor()),
            kern("moe_pf_comb_writer.cpp", [TT, NB, nc, 2 * CW] + acc(O), [O.buffer_address()], ttnn.WriterConfigDescriptor()),
            kern("moe_pf_comb_compute.cpp", [TT, NB, k, nc, PT], [], ck)],
            cbs=[cb(0, 2 * PT * k, ttnn.bfloat16, 2048), cb(1, PT * k, ttnn.bfloat16, 2048),
                 cb(2, 2 * PT, ttnn.bfloat16, 2048),
                 cb(5, 32, ttnn.uint32, 8 * k)] +  # table rows of 32 tokens
            ([cb(3, PT, ttnn.bfloat16, 2048)] if tiled else []) +  # the summed row-major block
            ([cb(4, 2 * PT, ttnn.bfloat16, 2048), cb(6, PT, ttnn.bfloat16, 2048)] if add else []))
        ttnn.generic_op([Y, TBL] + ([add] if add else []) + [O], prog)
        if tiled:
            return O
        out = ttnn.to_layout(O, ttnn.TILE_LAYOUT, memory_config=_DRAM)
        ttnn.deallocate(O)
        return out

    # ---- routing: [rows, E] weights, zero outside each row's top k ----
    def _route(self, logits, mem):
        val, _ = ttnn.topk(logits, k=self.k, dim=-1, largest=True, sorted=True)
        kth = ttnn.slice(val, (0, 0, 0, self.k - 1), (1, 1, val.shape[-2], self.k), memory_config=mem)
        ttnn.deallocate(val)
        keep = ttnn.ge(logits, kth, memory_config=mem)  # 1.0 / 0.0
        ttnn.deallocate(kth)
        # masked logits: logits - 1e4 * (1 - keep)
        pen = ttnn.multiply(ttnn.rsub(keep, 1.0, memory_config=mem), -1e4, memory_config=mem)
        ttnn.deallocate(keep)
        ml = ttnn.add(logits, pen, memory_config=mem)
        ttnn.deallocate(pen)
        R = ttnn.softmax(ml, dim=-1, memory_config=mem, compute_kernel_config=self.ck)
        ttnn.deallocate(ml)
        return R

    def _spread(self, R, g, rows, mem):
        """[rows, Np]: routing weight of group g's expert j over its I columns (0 in the padding)."""
        G = self.G
        Rg = ttnn.slice(R, (0, 0, 0, g * G), (1, 1, rows, (g + 1) * G), memory_config=mem)
        if G < 32:
            Rg = ttnn.pad(Rg, [(0, 0), (0, 0), (0, 0), (0, 32 - G)], 0.0)
        S = ttnn.matmul(Rg, self.X, memory_config=mem, compute_kernel_config=self.ck)
        ttnn.deallocate(Rg)
        return S

    def __call__(self, x):
        """T-row decode: x [1,1,32,H] (residual layout) -> [1,1,32,Np(H)] L1."""
        r = ttnn.to_memory_config(self.router(x, out_mem=None), _L1)  # [1,1,32,Np]: E logits, shared gate, pad
        if self.routed and self.impl == "C" and env("MOE_DEC", "kernel") != "host":
            return self._call_c(x, r)  # the kernels take the top k (and the shared gate) from r themselves
        sg = ttnn.slice(r, (0, 0, 0, self.E), (1, 1, 32, self.E + 1), memory_config=_L1)
        logits = ttnn.slice(r, (0, 0, 0, 0), (1, 1, 32, self.E), memory_config=_L1)
        ttnn.deallocate(r)
        if self.routed and self.impl == "C":
            return self._call_c_host(x, logits, sg)
        R = self._route(logits, _L1)
        ttnn.deallocate(logits)
        s = self.shared(x)  # [1,1,32,Np(H)] L1
        if s.shape[-1] != self.H:
            s2 = ttnn.slice(s, (0, 0, 0, 0), (1, 1, 32, self.H), memory_config=_L1)
            ttnn.deallocate(s)
            s = s2
        gt = ttnn.sigmoid(sg, memory_config=_L1)
        ttnn.deallocate(sg)
        out = ttnn.multiply(s, gt, memory_config=_L1)
        ttnn.deallocate(s)
        ttnn.deallocate(gt)
        if not self.groups:
            ttnn.deallocate(R)
            return out
        for g, (lg, lu, ld) in enumerate(self.groups):
            a = lg(x, out_mem=_L1)
            u = lu(x, out_mem=_L1)
            au = ttnn.multiply(a, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=_L1)
            ttnn.deallocate(a)
            ttnn.deallocate(u)
            S = self._spread(R, g, 32, _L1)
            w = ttnn.multiply(au, S, memory_config=_L1)
            ttnn.deallocate(au)
            ttnn.deallocate(S)
            d = ld(w, out_mem=_L1)
            ttnn.deallocate(w)
            if d.shape[-1] != out.shape[-1]:  # padded N of the shared and routed down projections can differ
                d2 = ttnn.slice(d, (0, 0, 0, 0), (1, 1, 32, out.shape[-1]), memory_config=_L1)
                ttnn.deallocate(d)
                d = d2
            out2 = ttnn.add(out, d, memory_config=_L1)
            ttnn.deallocate(out)
            ttnn.deallocate(d)
            out = out2
        ttnn.deallocate(R)
        return out

    def _call_c(self, x, r):
        """T-row decode, routed experts by kernels/moe_dec_*.cpp (tsugumi/moe_dec.py): r = the router output (L1
        interleaved; the kernels take the top k and the routing weights of its logit columns, and list the experts
        themselves), so the whole step stays in the trace. T = the engine's current mode (rows)."""
        from .moe_dec import MoEDecodeExperts
        from .moe_bl import MoEDecodeBL
        T = self.eng.T
        me = self.dec.get(T)
        if me is None:
            if self.bl:
                sh = self.shared_in and T <= int(os.environ.get("MOEDEC_ROUTE_MAX", "8"))  # top k in the kernel
                me = MoEDecodeBL(self.dev, self.H, self.I, self.E, self.k, T, shared_in=sh)
            else:
                me = MoEDecodeExperts(self.dev, self.H, self.I, self.E, self.k, T)
            self.dec[T] = me
        xi = ttnn.to_memory_config(x, _L1)  # the kernels read interleaved tensors
        if getattr(me, "shared_in", False):
            out = me(xi, r, self.w_gu, self.w_dn)  # routed + shared * sigmoid(gate): the shared expert is a slot
            ttnn.deallocate(xi)
            ttnn.deallocate(r)
            return out
        s = self.shared(x)  # [1,1,32,>=H] L1 interleaved
        out = me(xi, r, self.w_gu, self.w_dn, shared=s)  # routed + shared * sigmoid(gate)
        ttnn.deallocate(xi)
        ttnn.deallocate(r)
        ttnn.deallocate(s)
        return out

    def _call_c_host(self, x, logits, sg):
        """T-row decode with method C's prefill path (eager: the schedule needs a host round trip; no trace)."""
        s = self.shared(x)
        if s.shape[-1] != self.H:
            s2 = ttnn.slice(s, (0, 0, 0, 0), (1, 1, 32, self.H), memory_config=_L1)
            ttnn.deallocate(s)
            s = s2
        gt = ttnn.sigmoid(sg, memory_config=_L1)
        ttnn.deallocate(sg)
        out = ttnn.multiply(s, gt, memory_config=_L1)
        ttnn.deallocate(s)
        ttnn.deallocate(gt)
        h = ttnn.to_memory_config(x, _DRAM)
        lg = ttnn.to_memory_config(logits, _DRAM)
        ttnn.deallocate(logits)
        r = self._routed_c(h, lg)
        ttnn.deallocate(h)
        ttnn.deallocate(lg)
        o2 = ttnn.add(out, ttnn.to_memory_config(r, _L1), memory_config=_L1)
        ttnn.deallocate(out)
        ttnn.deallocate(r)
        return o2

    def prefill(self, h, pf):
        """Large-T prefill: h [1,1,T,H] DRAM -> [1,1,T,H] DRAM (pf: the LargePrefill, for its matmul helpers)."""
        T, H = h.shape[-2], self.H
        r = pf._mm(h, self.router, n=False)
        logits = ttnn.slice(r, (0, 0, 0, 0), (1, 1, T, self.E), memory_config=_DRAM)
        sg = ttnn.slice(r, (0, 0, 0, self.E), (1, 1, T, self.E + 1), memory_config=_DRAM)
        ttnn.deallocate(r)
        if self.routed and self.impl == "C":
            def shared():  # the shared expert, gated (enqueued while the host builds the routed schedule)
                s = pf._mlp(self.shared, h)
                gt = ttnn.sigmoid(sg, memory_config=_DRAM)
                ttnn.deallocate(sg)
                out = ttnn.multiply(s, gt, memory_config=_DRAM)
                ttnn.deallocate(s)
                ttnn.deallocate(gt)
                return out

            rr, out = self._routed_c(h, logits, overlap=shared)
            ttnn.deallocate(logits)
            if out is None:  # the shared expert was added in the combine
                return rr
            o2 = ttnn.add(out, rr, memory_config=_DRAM)
            ttnn.deallocate(out)
            ttnn.deallocate(rr)
            return o2
        R = self._route(logits, _DRAM)
        ttnn.deallocate(logits)
        s = pf._mlp(self.shared, h)  # [1,1,T,H]
        gt = ttnn.sigmoid(sg, memory_config=_DRAM)
        ttnn.deallocate(sg)
        out = ttnn.multiply(s, gt, memory_config=_DRAM)
        ttnn.deallocate(s)
        ttnn.deallocate(gt)
        for g, (lg, lu, ld) in enumerate(self.groups):
            a = pf._mm(h, lg, n=False)
            u = pf._mm(h, lu, n=False)
            au = ttnn.multiply(a, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=_DRAM)
            ttnn.deallocate(a)
            ttnn.deallocate(u)
            S = self._spread(R, g, T, _DRAM)
            w = ttnn.multiply(au, S, memory_config=_DRAM)
            ttnn.deallocate(au)
            ttnn.deallocate(S)
            d = pf._mm(w, ld, n=H)
            ttnn.deallocate(w)
            out2 = ttnn.add(out, d, memory_config=_DRAM)
            ttnn.deallocate(out)
            ttnn.deallocate(d)
            out = out2
        ttnn.deallocate(R)
        return out
