"""Large-T prompt prefill for Qwen4-35B-A3B (tsugumi/prefill.py LargePrefill, extended; doc/14).

Per chunk of T rows (eager ops, activations in DRAM), the 4-stream residual is h4 [1, HC, T, H] (stream s = batch
s; for T = 32 the same bytes as the T-row mode's stacked [HC*32, H]). New here, from ttnn ops:
  - the gated residual at large T: rms_norm of every stream row; down = sum_s hn_s @ Wd_s (batched matmul, fp32
    out: the stream partials nearly cancel); silu / 2 sigmoid; up -> [T, HC*H] -> streams; a = sum_s sigmoid(m_s)
    hn_s NW_s; inject h_s += o inj_s
  - PLE: k / q / v and the gate as in the T-row mode; the dilated causal conv as three row-shift matmuls over
    [carry (32 rows, history in rows 23..31); gn] (taps at 0, 3, 6, 9 rows back)
  - the MTP KV: (main h at the previous position, this token) -> joint norm -> fc_hidden + fc_embedding -> the MTP
    layer's gated residual -> k / v -> paged cache
The GDN (sigmoid gate), attention and MoE parts are LargePrefill's. Hand-off with the T-row mode as there, plus the
PLE conv history (decode: PLE.Hc rows 0..8 of every stream block) and the token history of the n-gram hash.
"""
import math
import time

import torch
import ttnn

from ..env import env
from ..prefill import DRAM, LargePrefill, _dbg
from .qsa_attn import Qwen4Attn


class Qwen4LargePrefill(LargePrefill):
    def __init__(self, eng, t_max=2048, t_min=64):
        super().__init__(eng, t_max=t_max, t_min=t_min)
        cx = eng.cx
        self.HC, self.H = cx.HC, cx.H
        self.ck = cx.ck
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        # per-gated-residual views / rows (made before the engine's trace capture)
        self.gr = {}
        grs = [L[k] for L in eng.layers for k in ("gr_attn", "gr_mlp")]
        if eng.mtp is not None:
            grs.append(eng.mtp.gr_attn)
        for gr in grs:
            self.gr[id(gr)] = dict(wd4=ttnn.reshape(gr.wd, (1, self.HC, self.H, gr.wd.shape[-1])),
                                   nw4=self._rows4(gr.nw))
        p = eng.ple
        self.ple_w = dict(nk=self._rows4(p.nk), nq=self._rows4(p.nq), nc=self._rows4(p.nc),
                          taps=[self._rows4(t) for t in p.taps])
        if eng.mtp is not None:
            m = eng.mtp
            self.mtp_nhid = self._rows4(m.n_hid)
            self.mtp_nemb = ttnn.slice(m.n_emb, (0, 0, 0, 0), (1, 1, 1, self.H), memory_config=DRAM)
        # PLE conv: row shifts by d = 3, 6, 9 over [carry (32 rows); gn (T rows)] per bucket
        self._ple_shift = {}
        T = t_min
        while T <= t_max:
            self._ple_shift[T] = []
            for d in (9, 6, 3):  # taps 0, 1, 2 (tap 3 is the row itself)
                S = torch.zeros(1, 1, T, T + 32)
                S[0, 0, torch.arange(T), 32 + torch.arange(T) - d] = 1.0
                self._ple_shift[T].append(up(S))
            T *= 2
        K1 = p.HIST
        M = torch.zeros(1, 1, 32, 32)  # decode history rows 0..8 -> carry rows 23..31
        M[0, 0, 32 - K1 + torch.arange(K1), torch.arange(K1)] = 1.0
        self._to_carry = up(M)
        self._from_carry = up(M.transpose(-1, -2).contiguous())
        self.ple_carry = None
        from concurrent.futures import ThreadPoolExecutor

        self._ahead = ThreadPoolExecutor(1)

    mark = None  # callable(label) after each part of a chunk (profiling), or None

    def _rows4(self, t):
        """Stacked [1,1,HC*32,H] with rows repeated per block -> [1,HC,1,H] (row 0 of every block)."""
        r = ttnn.reshape(t, (1, self.HC, 32, t.shape[-1]))
        return ttnn.slice(r, (0, 0, 0, 0), (1, self.HC, 1, t.shape[-1]), memory_config=DRAM)

    def _mmx(self, a, b, dtype=ttnn.bfloat16):
        return ttnn.matmul(a, b, memory_config=DRAM, compute_kernel_config=self.ck, dtype=dtype)

    # ---------------- gated residual ----------------
    def _gr(self, gr, h4, T):
        """h4 [1,HC,T,H] -> (a [1,1,T,H], injection weights [1,HC,T,1] or None)."""
        w = self.gr[id(gr)]
        HC, Rk = self.HC, gr.Rk
        hn = ttnn.rms_norm(h4, epsilon=self.eng.eps, memory_config=DRAM, compute_kernel_config=self.ck)
        d4 = self._mmx(hn, w["wd4"], dtype=ttnn.float32)  # [1,HC,T,Rk(+32)]
        d = self._sum_streams(d4, T)
        ttnn.deallocate(d4)
        act = ttnn.silu(ttnn.slice(d, (0, 0, 0, 0), (1, 1, T, Rk), memory_config=DRAM), memory_config=DRAM)
        act = ttnn.typecast(act, ttnn.bfloat16)
        inj = None
        if gr.combine:
            g = ttnn.slice(d, (0, 0, 0, Rk), (1, 1, T, Rk + HC), memory_config=DRAM)
            g = ttnn.typecast(ttnn.multiply(ttnn.sigmoid(g, memory_config=DRAM), 2.0, memory_config=DRAM),
                              ttnn.bfloat16)
            inj = ttnn.concat([ttnn.slice(g, (0, 0, 0, s), (1, 1, T, s + 1), memory_config=DRAM) for s in range(HC)],
                              dim=1, memory_config=DRAM)  # [1,HC,T,1]
            ttnn.deallocate(g)
        ttnn.deallocate(d)
        m = self._mmx(act, gr.wu)  # [1,1,T,HC*H]
        ttnn.deallocate(act)
        if env("QWEN4_PF_MIX", "1") == "1":  # sigmoid(m_s) * hn_s * nw_s summed over the streams in one kernel
            a = self.eng.cx.kern.mix(m, hn, gr.nw, HC)
            ttnn.deallocate(m)
            ttnn.deallocate(hn)
            return a, inj
        H = self.H
        m4 = ttnn.concat([ttnn.slice(m, (0, 0, 0, s * H), (1, 1, T, (s + 1) * H), memory_config=DRAM)
                          for s in range(HC)], dim=1, memory_config=DRAM)
        ttnn.deallocate(m)
        mh = ttnn.multiply(m4, hn, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=DRAM)
        ttnn.deallocate(m4)
        ttnn.deallocate(hn)
        mw = ttnn.multiply(mh, w["nw4"], memory_config=DRAM)
        ttnn.deallocate(mh)
        a = ttnn.sum(mw, dim=1, keepdim=True, memory_config=DRAM)
        ttnn.deallocate(mw)
        return ttnn.typecast(a, ttnn.bfloat16) if a.dtype != ttnn.bfloat16 else a, inj

    def _gr_f(self, gr, h4, T, pend):
        """The fused gated residual (QWEN4_PF_GRF, doc/14): the previous block's injection pend = (o, inj) applied on
        the way in with the RMS statistics (hc_pre), the down projection of the unnormalized streams, the stream sum
        scaled by 1/rms + silu / the injection weights (hc_gmid), the up projection, the mixing scaled by 1/rms.
        -> (a [1,1,T,H], inj [1,HC,T,32] or None, h4' (h4 itself when pend is None))."""
        w, k, HC = self.gr[id(gr)], self.eng.cx.kern, self.HC
        o, inj = pend if pend is not None else (None, None)
        h2, R = k.pre(h4, o, inj, self.eng.eps)
        if env("QWEN4_PF_DOWNK", "1") == "1":  # per-stream down with W multicast (kernels/gr_down_*.cpp, doc/14)
            d4 = k.down(h2, w["wd4"])
        else:
            d4 = self._mmx(h2, w["wd4"], dtype=ttnn.float32)  # [1,HC,T,Rk(+32)]
        act, injn = k.gmid(d4, R, gr.Rk // 32, gr.combine, HC)
        ttnn.deallocate(d4)
        if env("QWEN4_PF_UPMIX", "1") == "1":  # up projection fused into the mixing (M not written, doc/14)
            a = k.upmix(act, gr.wu, h2, gr.nw, HC, R)
            ttnn.deallocate(act)
        else:
            m = self._mmx(act, gr.wu)  # [1,1,T,HC*H]
            ttnn.deallocate(act)
            a = k.mix(m, h2, gr.nw, HC, R)
            ttnn.deallocate(m)
        ttnn.deallocate(R)
        return a, injn, h2

    def _apply_pend(self, h4, pend):
        """h4 + inj_s * o (hc_pre; its 1/rms output is not needed)."""
        h2, R = self.eng.cx.kern.pre(h4, pend[0], pend[1], self.eng.eps)
        ttnn.deallocate(R)
        return h2

    def _sum_streams(self, x4, T):
        """[1,HC,T,N] -> [1,1,T,N]: slices and adds (ttnn.sum over dim 1 of an fp32 tensor runs as transpose + reduce
        + transpose: ~1 ms at T=2048, doc/14)."""
        N = x4.shape[-1]
        acc = ttnn.slice(x4, (0, 0, 0, 0), (1, 1, T, N), memory_config=DRAM)
        for s in range(1, self.HC):
            p = ttnn.slice(x4, (0, s, 0, 0), (1, s + 1, T, N), memory_config=DRAM)
            a2 = ttnn.add(acc, p, memory_config=DRAM)
            ttnn.deallocate(acc)
            ttnn.deallocate(p)
            acc = a2
        return acc

    @staticmethod
    def _inject(h4, o, inj):
        oi = ttnn.multiply(inj, o, memory_config=DRAM)  # [1,HC,T,1] x [1,1,T,H]
        out = ttnn.add(h4, oi, memory_config=DRAM)
        ttnn.deallocate(oi)
        return out

    # ---------------- PLE ----------------
    def _ple(self, h4, e, T, n):
        eng, p, w = self.eng, self.eng.ple, self.ple_w
        H = self.H
        nrm = lambda x, wt: ttnn.multiply(ttnn.rms_norm(x, epsilon=eng.eps, memory_config=DRAM,
                                                        compute_kernel_config=self.ck), wt, memory_config=DRAM)
        kp = self._mmx(e, p.wk)  # [1,HC,T,H]
        k = nrm(kp, w["nk"])
        ttnn.deallocate(kp)
        q = nrm(h4, w["nq"])
        kq = ttnn.multiply(k, q, memory_config=DRAM)
        ttnn.deallocate(k)
        ttnn.deallocate(q)
        g = self._mmx(kq, eng.cx.onesH, dtype=ttnn.float32)  # [1,HC,T,32]: k_s . q_s in every column
        ttnn.deallocate(kq)
        g = ttnn.multiply(ttnn.slice(g, (0, 0, 0, 0), (1, self.HC, T, 1), memory_config=DRAM), 1.0 / math.sqrt(H),
                          memory_config=DRAM)
        sq = ttnn.sqrt(ttnn.clamp(ttnn.abs(g, memory_config=DRAM), min=1e-6, memory_config=DRAM), memory_config=DRAM)
        s = ttnn.sigmoid(ttnn.multiply(sq, ttnn.sign(g, memory_config=DRAM), memory_config=DRAM), memory_config=DRAM)
        ttnn.deallocate(g)
        ttnn.deallocate(sq)
        v = self._mmx(e, p.wv)  # [1,1,T,H]
        s = ttnn.typecast(s, ttnn.bfloat16)
        gv = ttnn.multiply(s, v, memory_config=DRAM)  # [1,HC,T,1] x [1,1,T,H] -> [1,HC,T,H]
        ttnn.deallocate(s)
        ttnn.deallocate(v)
        gn = nrm(gv, w["nc"])
        cat = ttnn.concat([self.ple_carry, gn], dim=2, memory_config=DRAM)  # [1,HC,T+32,H]
        conv = ttnn.multiply(gn, w["taps"][3], memory_config=DRAM)
        for j, (S, d) in enumerate(zip(self._ple_shift[T], (9, 6, 3))):
            if env("QWEN4_PLE_SHIFT_MM", "0") == "1":
                sj = ttnn.matmul(S, cat, memory_config=DRAM, compute_kernel_config=self.sel_ck)
            else:  # rows 32 - d .. of [carry; gn]: a row slice (the shift matmul took ~3 ms at T=2048)
                sj = ttnn.slice(cat, (0, 0, 32 - d, 0), (1, self.HC, 32 - d + T, H), memory_config=DRAM)
            t = ttnn.multiply(sj, w["taps"][j], memory_config=DRAM)
            ttnn.deallocate(sj)
            c2 = ttnn.add(conv, t, memory_config=DRAM)
            ttnn.deallocate(t)
            ttnn.deallocate(conv)
            conv = c2
        # carry rows 23..31 <- rows n-9..n-1 of [old carry; gn]
        K1 = p.HIST
        M = torch.zeros(1, 1, 32, T + 32)
        M[0, 0, 32 - K1 + torch.arange(K1), 32 + n - K1 + torch.arange(K1)] = 1.0
        Mt = ttnn.from_torch(M, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        c = ttnn.matmul(Mt, cat, memory_config=DRAM, compute_kernel_config=self.sel_ck)
        ttnn.deallocate(Mt)
        ttnn.deallocate(cat)
        ttnn.deallocate(self.ple_carry)
        self.ple_carry = c
        ttnn.deallocate(gn)
        cs = ttnn.silu(conv, memory_config=DRAM)
        ttnn.deallocate(conv)
        o = ttnn.add(gv, cs, memory_config=DRAM)
        ttnn.deallocate(gv)
        ttnn.deallocate(cs)
        out = ttnn.add(h4, o, memory_config=DRAM)
        ttnn.deallocate(o)
        return out

    def _warmup_more(self, mtp):
        """Every bucket once past position 2050, where the QSA indexer selects blocks: its score / KV-write kernels
        and the QSA attention kernels are made per T on first use and allocate device buffers. Made after the trace
        capture, a trace replay overwrote them and the next long prefill hung (test_reuse --qwen4, prompt 3,358)."""
        e = self.eng
        S = 2048
        T = self.t_min
        while T <= self.t_max:
            if S + T > e.max_seq:
                break
            for n in (T, T - 1):
                e.reset_spec()
                e.toks = [0] * S
                self.run([0] * n, start=S, with_mtp=mtp)
            T *= 2
        e.reset_spec()

    # ---------------- state hand-off ----------------
    def _enter(self):
        super()._enter()
        e, p = self.eng, self.eng.ple
        Mh = ttnn.from_torch(p.hist_matrix(e._a_prev, self.HC), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=self.dev)
        cat = ttnn.concat([p.Hc, p.Bp], dim=2, memory_config=DRAM)
        hist = ttnn.matmul(Mh, cat, memory_config=DRAM, compute_kernel_config=self.sel_ck)  # rows 0..8 per block
        ttnn.deallocate(cat)
        ttnn.deallocate(Mh)
        self.ple_carry = ttnn.matmul(self._to_carry, ttnn.reshape(hist, (1, self.HC, 32, self.H)),
                                     memory_config=DRAM, compute_kernel_config=self.sel_ck)
        ttnn.deallocate(hist)

    def _exit(self):
        p = self.eng.ple
        h = ttnn.matmul(self._from_carry, self.ple_carry, memory_config=DRAM, compute_kernel_config=self.sel_ck)
        ttnn.copy(ttnn.reshape(h, (1, 1, self.HC * 32, self.H)), p.Hc)  # with a_prev = 0 the next step keeps Hc
        ttnn.deallocate(h)
        ttnn.deallocate(self.ple_carry)
        self.ple_carry = None
        super()._exit()

    def _hand_tensors(self):
        return super()._hand_tensors() + [self.ple_carry]

    def _set_hand(self, ts):
        super()._set_hand(ts[:-1])
        self.ple_carry = ts[-1]

    def _host_from(self, ts):
        snap = super()._host_from(ts[:-1])
        snap["ple"] = ttnn.to_torch(ts[-1])
        return snap

    def restore_state(self, snap):
        snap = self._restore_dev(snap)
        if snap is None:
            return
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)
        gdn = {i: v for i, v in snap.items() if i != "ple"}
        self.state = {i: up(st, ttnn.float32) for i, (st, _) in gdn.items()}
        self.carry = {i: up(c, ttnn.bfloat16) for i, (_, c) in gdn.items()}
        self.ple_carry = up(snap["ple"], ttnn.bfloat16)
        self._exit()

    # ---------------- one chunk ----------------
    def _ngram_rows(self, hist, toks):
        """n-gram rows [len(toks), H] bf16 (host: hash + parallel SSD reads)."""
        e = self.eng
        return e.table.lookup(e.hash.rows(hist, toks)).to(torch.bfloat16)

    def _chunk(self, toks, pos, prev_hid, with_mtp, rows=None):
        """Rows toks at positions pos.. (pos % 64 == 0). rows: their n-gram rows (a future), else looked up here.
        Returns (h4 [1,HC,T,H] pre-mixer residual, T, n)."""
        e, dev = self.eng, self.dev
        n = len(toks)
        T = self._bucket(n)
        up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        t0 = time.perf_counter()
        xe = torch.zeros(1, 1, T, e.H, dtype=torch.bfloat16)
        xe[0, 0, :n] = e.embed_rows(toks)
        self.timing["embed"] = self.timing.get("embed", 0.0) + time.perf_counter() - t0

        def ngram_rows():  # waited for only at the PLE layer: the device runs the layers before it meanwhile
            t1 = time.perf_counter()
            eg = torch.zeros(1, 1, T, e.H, dtype=torch.bfloat16)
            eg[0, 0, :n] = rows.result() if rows is not None else self._ngram_rows(e.toks[:pos], toks)
            self.timing["ngram"] = self.timing.get("ngram", 0.0) + time.perf_counter() - t1
            return up(eg)
        tk = lambda k, t: self.timing.__setitem__(k, self.timing.get(k, 0.0) + time.perf_counter() - t)
        t0 = time.perf_counter()
        x = up(xe)
        h4 = ttnn.concat([x] * self.HC, dim=1, memory_config=DRAM)  # the embedding in every stream
        ttnn.deallocate(x)
        mask = None
        if n < T:
            mk = torch.zeros(1, 1, T, 1)
            mk[0, 0, :n] = 1.0
            mask = up(mk, ttnn.float32)
        tk("upload", t0)
        t0 = time.perf_counter()
        ct, st = e._rope_table(pos, T)
        cos, sin = up(ct), up(st)
        nb = T // self.BS
        e.pager.ensure(pos + T)
        blk = e.pager.blocks[pos // self.BS: pos // self.BS + nb]
        pt_chunk = ttnn.from_torch(torch.tensor(blk, dtype=torch.int32).view(1, nb), dtype=ttnn.int32, device=dev)
        pt_full = e.pager.pt1
        sdpa_cfg = self._sdpa_cfg(T, pos)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32),
                                        self.start_t)
        tk("rope_pt", t0)
        mark = self.mark or (lambda lab: None)  # profiling (scripts/qwen4_profile_prefill.py): sync after each part
        mark("input")
        if env("QWEN4_PF_GRF", "1") == "1":
            h4 = self._layers_f(h4, T, n, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg, mask, ngram_rows, mark)
        else:
            h4 = self._layers(h4, T, n, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg, mask, ngram_rows, mark)
        if with_mtp and e.mtp is not None:
            self._mtp_kv(xe, h4, prev_hid, T, pos, cos, sin, pt_chunk)
            mark("mtp")
        for t in (cos, sin, pt_chunk) + ((mask,) if mask is not None else ()):
            ttnn.deallocate(t)
        return h4, T, n

    def _layers_f(self, h4, T, n, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg, mask, ngram_rows, mark):
        """The layers with the fused gated residual (_gr_f): each block's injection is applied by the next one."""
        e = self.eng
        pend = None

        def gr(G, h4, pend):
            a, inj, h2 = self._gr_f(G, h4, T, pend)
            if h2 is not h4:
                ttnn.deallocate(h4)
            if pend is not None:
                ttnn.deallocate(pend[0])
                ttnn.deallocate(pend[1])
            return a, inj, h2

        for i, L in enumerate(e.layers):
            if i == e.ple_layer:
                if pend is not None:
                    h2 = self._apply_pend(h4, pend)
                    for t in (h4,) + pend:
                        ttnn.deallocate(t)
                    h4, pend = h2, None
                eng_rows = ngram_rows()
                h2 = self._ple(h4, eng_rows, T, n)
                ttnn.deallocate(eng_rows)
                ttnn.deallocate(h4)
                h4 = h2
                mark("ple")
            a, inj, h4 = gr(L["gr_attn"], h4, pend)
            mark("gr")
            if L["type"] == "linear_attention":
                o = self._gdn(i, L["mix"], a, T, n, mask)
                mark("gdn")
            else:
                o = self._attn(L["mix"], a, T, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg)
                mark("attn")
            ttnn.deallocate(a)
            a, inj, h4 = gr(L["gr_mlp"], h4, (o, inj))
            mark("gr")
            o = self._mlp(L["mlp"], a)
            ttnn.deallocate(a)
            mark("moe")
            pend = (o, inj)
            _dbg(self.dev, f'layer {i} done')
        h2 = self._apply_pend(h4, pend)
        for t in (h4,) + pend:
            ttnn.deallocate(t)
        mark("inject")
        return h2

    def _layers(self, h4, T, n, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg, mask, ngram_rows, mark):
        e = self.eng
        for i, L in enumerate(e.layers):
            if i == e.ple_layer:
                eng_rows = ngram_rows()
                h2 = self._ple(h4, eng_rows, T, n)
                ttnn.deallocate(eng_rows)
                ttnn.deallocate(h4)
                h4 = h2
                mark("ple")
            a, inj = self._gr(L["gr_attn"], h4, T)
            mark("gr")
            if L["type"] == "linear_attention":
                o = self._gdn(i, L["mix"], a, T, n, mask)
                mark("gdn")
            else:
                o = self._attn(L["mix"], a, T, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg)
                mark("attn")
            ttnn.deallocate(a)
            h2 = self._inject(h4, o, inj)
            for t in (o, inj, h4):
                ttnn.deallocate(t)
            h4 = h2
            mark("inject")
            a, inj = self._gr(L["gr_mlp"], h4, T)
            mark("gr")
            o = self._mlp(L["mlp"], a)
            ttnn.deallocate(a)
            mark("moe")
            h2 = self._inject(h4, o, inj)
            for t in (o, inj, h4):
                ttnn.deallocate(t)
            h4 = h2
            mark("inject")
            _dbg(self.dev, f'layer {i} done')
        return h4

    def _mtp_kv(self, xe, h4, prev_hid, T, pos, cos, sin, pt_chunk):
        """MTP row j at position pos+j = (main h at pos+j-1, token at pos+j): only its KV is needed."""
        e, mtp = self.eng, self.eng.mtp
        cat = ttnn.concat([prev_hid, h4], dim=2, memory_config=DRAM)  # [1,HC,T+32,H]
        hs = ttnn.matmul(self._shift_matrix(T), cat, memory_config=DRAM, compute_kernel_config=self.sel_ck)
        ttnn.deallocate(cat)
        # one RMS over the token's HC*H values
        sq = ttnn.multiply(hs, hs, memory_config=DRAM)
        rs = self._mmx(sq, e.cx.onesH, dtype=ttnn.float32)  # [1,HC,T,32]
        ttnn.deallocate(sq)
        tot = ttnn.sum(ttnn.slice(rs, (0, 0, 0, 0), (1, self.HC, T, 1), memory_config=DRAM), dim=1, keepdim=True,
                       memory_config=DRAM)
        ttnn.deallocate(rs)
        inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(tot, 1.0 / (self.HC * self.H), memory_config=DRAM), e.eps,
                                  memory_config=DRAM), memory_config=DRAM)
        ttnn.deallocate(tot)
        inv = ttnn.typecast(inv, ttnn.bfloat16)
        hn = ttnn.multiply(ttnn.multiply(hs, inv, memory_config=DRAM), self.mtp_nhid, memory_config=DRAM)
        ttnn.deallocate(hs)
        ttnn.deallocate(inv)
        hh = self._mmx(hn, mtp.w_h)  # [1,HC,T,H]
        ttnn.deallocate(hn)
        emb = ttnn.from_torch(xe, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        en = ttnn.multiply(ttnn.rms_norm(emb, epsilon=e.eps, memory_config=DRAM, compute_kernel_config=self.ck),
                           self.mtp_nemb, memory_config=DRAM)
        ttnn.deallocate(emb)
        ef = self._mmx(en, mtp.w_e)  # [1,1,T,H]
        ttnn.deallocate(en)
        h = ttnn.add(hh, ef, memory_config=DRAM)
        ttnn.deallocate(hh)
        ttnn.deallocate(ef)
        a, inj = self._gr(mtp.gr_attn, h, T)
        ttnn.deallocate(h)
        ttnn.deallocate(inj)
        q, k, v, gate = self._qkv_heads(mtp.attn, a, T, cos, sin)
        self._indexer(mtp.attn, a, T, pos, self.eng.pager.pt1, select=False)
        ttnn.deallocate(a)
        ttnn.deallocate(q)
        ttnn.deallocate(gate)
        self._fill_kv(mtp.attn, k, v, pt_chunk)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

    # ---- attention on the row-major FP8 KV cache (tsugumi/qwen4/qsa_attn.py; the shared path for bf16 tiles) ----
    def _qkv_heads(self, A, h, T, cos, sin):
        if not isinstance(A, Qwen4Attn):
            return super()._qkv_heads(A, h, T, cos, sin)
        NH, NKV, HD = A.NH, A.NKV, A.HD
        y = self._mm(h, A.wqkvg, n=False)
        qkv = ttnn.slice(y, (0, 0, 0, 0), (1, 1, T, (NH + 2 * NKV) * HD), memory_config=DRAM)
        gate = ttnn.slice(y, (0, 0, 0, (NH + 2 * NKV) * HD), (1, 1, T, (2 * NH + 2 * NKV) * HD), memory_config=DRAM)
        ttnn.deallocate(y)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=NH, num_kv_heads=NKV, transpose_k_heads=False,
                                                         memory_config=DRAM)
        ttnn.deallocate(qkv)
        # q pre-scaled by 1/sqrt(HD) (q_norm_s), as the attention kernel expects
        q = self._rope(A, ttnn.rms_norm(q, weight=A.q_norm_s, epsilon=1e-6, memory_config=DRAM,
                                        compute_kernel_config=self.norm_ck), cos, sin)
        k = self._rope(A, ttnn.rms_norm(k, weight=A.k_norm, epsilon=1e-6, memory_config=DRAM,
                                        compute_kernel_config=self.norm_ck), cos, sin)
        return q, k, v, gate

    def _indexer(self, A, h, T, pos, pt, select):
        """The QSA indexer's caches for the chunk (and its block ids when a row of the chunk sees more than 512
        blocks, i.e. past position 2050; else None: dense attention is exact)."""
        if not isinstance(A, Qwen4Attn) or A.idx is None:
            return None
        e = self.eng
        sel = select and pos + T - 1 > 2050
        return A.idx.prefill(h, T, pos, self.start_t, pt, e._rope_table, lambda x, w: self._mm(x, w, n=False),
                             select=sel)

    def _fill_kv(self, A, k, v, pt_chunk):
        if not isinstance(A, Qwen4Attn):
            return super()._fill_kv(A, k, v, pt_chunk)
        A.fill_prefill(k, v, self.start_t, self.eng.pager.pt1)

    def _attn(self, A, h, T, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg):
        if not isinstance(A, Qwen4Attn):
            return super()._attn(A, h, T, pos, cos, sin, pt_chunk, pt_full, sdpa_cfg)
        q, k, v, gate = self._qkv_heads(A, h, T, cos, sin)
        A.fill_prefill(k, v, self.start_t, pt_full)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        idx = self._indexer(A, h, T, pos, pt_full, select=True)
        o = A.attn_prefill(q, self.start_t, pt_full, pos, idx=idx)  # [1, NH, T, HD]
        ttnn.deallocate(q)
        if idx is not None:
            ttnn.deallocate(idx)
        if o.shape[1] != 1:
            o = ttnn.experimental.nlp_concat_heads(o, memory_config=DRAM)  # [1,1,T,NH*HD]
        o = ttnn.multiply(o, ttnn.sigmoid(gate, memory_config=DRAM), memory_config=DRAM)
        ttnn.deallocate(gate)
        out = self._mm(o, A.wo, n=self.eng.H)
        ttnn.deallocate(o)
        return out

    def _last_rows(self, h4, T, rows_at):
        """Stacked [1,1,HC*32,H]: row s*32 + at = h4[s, r] for (r, at) in rows_at."""
        M = torch.zeros(1, 1, self.HC * 32, self.HC * T)
        for s in range(self.HC):
            for r, at in rows_at:
                M[0, 0, s * 32 + at, s * T + r] = 1.0
        Mt = ttnn.from_torch(M, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        y = ttnn.matmul(Mt, ttnn.reshape(h4, (1, 1, self.HC * T, self.H)), memory_config=DRAM,
                        compute_kernel_config=self.sel_ck)
        ttnn.deallocate(Mt)
        return y

    # ---------------- driver ----------------
    def run(self, ids, start=0, with_mtp=True):
        """Prefill ids at positions start.. (start % 64 == 0). Returns (next token, next position, MTP draft)."""
        e = self.eng
        assert start % self.BS == 0 and start <= len(e.toks), (start, len(e.toks))
        t0 = time.perf_counter()
        self.timing = {}
        self._enter()
        prev_hid = None
        if with_mtp and e.mtp is not None:
            if start > 0 and getattr(e, "last_spec", None) is not None and e._a_prev > 0:
                # main pre-mixer h of the last row processed by the T-row mode -> row 31 of every stream
                prev_hid = ttnn.reshape(self._last_rows(ttnn.reshape(e.last_spec[2], (1, self.HC, 32, self.H)), 32,
                                                        [(e._a_prev - 1, 31)]), (1, self.HC, 32, self.H))
            else:
                prev_hid = ttnn.from_torch(torch.zeros(1, self.HC, 32, e.H), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=self.dev)
        # the n-gram rows of every chunk (host: hash + SSD reads) in a background thread, ahead of the device work
        full = e.toks[:start] + list(ids)
        futs = [self._ahead.submit(self._ngram_rows, full[:start + q], full[start + q:start + q + self.t_max])
                for q in range(0, len(ids), self.t_max)]
        pos, p = start, 0
        h4 = None
        while p < len(ids):
            n = min(self.t_max, len(ids) - p)
            if h4 is not None:
                ttnn.deallocate(h4)
            h4, T, n = self._chunk(ids[p:p + n], pos, prev_hid, with_mtp, rows=futs[p // self.t_max])
            e.toks = e.toks[:pos] + list(ids[p:p + n])
            if prev_hid is not None and p + n < len(ids):
                ttnn.deallocate(prev_hid)
                prev_hid = ttnn.reshape(self._last_rows(h4, T, [(n - 1, 31)]), (1, self.HC, 32, self.H))
            pos += n
            p += n
            if e.progress is not None:
                e.progress()
        self._exit()
        hl = self._last_rows(h4, T, [(n - 1, 0)])  # stacked [HC*32, H], row 0 of every stream
        ttnn.deallocate(h4)
        if prev_hid is not None:
            ttnn.deallocate(prev_hid)
        e.use_T(e.T_dec)
        if getattr(e, "hid_src", None) is not None:
            ttnn.copy(hl, e.hid_src)
        hl1 = ttnn.to_memory_config(hl, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(hl)
        y, _ = e.mixer(hl1)
        ttnn.deallocate(hl1)
        yr = ttnn.to_memory_config(y, e.resid_mem)
        ttnn.deallocate(y)
        logits, tk = e._logits_topk(e._lm_head_rows(yr))
        ttnn.deallocate(yr)
        e.last_topk = e.topk_to_host(tk, 1)
        nxt = e._pick_row(0)
        ttnn.deallocate(logits)
        for t in tk:
            ttnn.deallocate(t)
        draft = None
        if with_mtp and e.mtp is not None:
            draft = e.mtp.run([nxt], pos, [0])[0]
            e._mtp_last_rows = 1
        self.timing.update(t=time.perf_counter() - t0, n=len(ids))
        return nxt, pos, draft
