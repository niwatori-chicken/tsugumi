"""Qwen4 attention over a row-major FP8 e4m3 KV cache (doc/14, QSA). Qwen4 only: the shared attn.py / gqa_attn.py /
kv_kernel.py are not used for this cache.

Cache: per layer K and V, uint8 row-major [physical blocks * NKV * BS/4, 4*HD]; one page = 4 tokens (one QSA block)
of one kv head, 1 KiB at HD 256: page of (position p, kv head g) = (PT[p // BS] * NKV + g) * (BS // 4) + (p % BS) // 4.

  FP8KVWrite   (kernels/q4kv_write.cpp): T rows of K / V (bf16 tiles) -> the cache, rounded to e4m3 on the RISC-Vs
  QSAAttention (kernels/qsa_attn_*.cpp + the GQA combine): flash attention reading the FP8 rows, tilized to bf16 on
               the compute core. Decode / verify (T <= 32 rows, split-K + combine) and prefill (T % 32 == 0 query rows,
               one core per (kv head, 32 queries), output normalized in place).
Step 4-1 of the QSA plan: every key is selected (dense, causal). The selection comes in step 4-2.
"""
import os

import torch
import ttnn

from ..gqa_attn import GQAAttention, _cores

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels")
FP8 = ttnn.DataType.FP8_E4M3


def kv_cache(dev, nblocks, NKV, HD, block_size=64):
    """A zeroed FP8 cache (as uint8 bytes; 0x00 = +0.0)."""
    return ttnn.zeros([nblocks * NKV * (block_size // 4), 4 * HD], dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                      device=dev)


def _K(src, ct, rt, cfg, cores):
    dbg = os.environ.get("QSA_DBG", "0")  # timing experiments (kernels/qsa_attn_*.cpp)
    return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, src),
                                 source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                                 compile_time_args=ct, runtime_args=rt, config=cfg,
                                 defines=[("QSA_DBG", dbg)] if dbg != "0" else [])


def _cb(cores, index, ntiles, dtype, ps=None):
    ps = ps or {ttnn.float32: 4096, FP8: 1024, ttnn.uint32: 4}.get(dtype, 2048)
    return ttnn.CBDescriptor(total_size=ntiles * ps, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=ps)])


class RowWrite:
    """kernels/q4kv_write.cpp: T rows of bf16 tile sources -> a paged row-major cache (see the kernel).
    layout 0: sources [1, T, NKV, HD] (decode rows); 1: [1, NKV, ceil(T/32)*32, HD]. posmode 0: POS[t]; 1: POS[0] + t;
    2: POS[0] // 4 + t (block rows). rpp rows per cache page; elb 1: FP8 e4m3, 2: bf16. kinds 2: two sources /
    caches per call (K and V), 1: one."""

    def __init__(self, dev, T, NKV, HD, nblocks, block_size=64, layout=0, posmode=None, rpp=4, elb=1, kinds=2,
                 ncores=None):
        self.dev, self.T, self.NKV, self.HDT, self.BS, self.layout = dev, T, NKV, HD // 32, block_size, layout
        self.posmode = layout if posmode is None else posmode
        self.rpp, self.elb, self.kinds = rpp, elb, kinds
        grid = dev.compute_with_storage_grid_size()
        nr = T if layout == 0 else NKV * ((T + 31) // 32)
        n = min(nr, ncores or grid.x * grid.y)
        self.nc = n
        self.coords = [(i % grid.x, grid.y - 1 - i // grid.x) for i in range(n)]
        self.cores = _cores(self.coords)
        self.posb = ((T * 4 + 31) // 32) * 32 if self.posmode == 0 else 32
        self.ptb = ((nblocks * 4 + 31) // 32) * 32
        self.cbs = []
        for kind in range(kinds):
            b = kind * 4
            self.cbs += [_cb(self.cores, b, self.HDT, ttnn.bfloat16),
                         _cb(self.cores, b + 1, 1, ttnn.uint32, self.posb),
                         _cb(self.cores, b + 2, 1, ttnn.uint32, self.ptb),
                         _cb(self.cores, b + 3, 1, ttnn.uint32, 32 * HD * elb)]

    def __call__(self, k, v, kc, vc, pos, pt):
        """kinds 1: v and vc are None."""
        progs = []
        pairs = ((k, kc), (v, vc))[:self.kinds]
        for kind, (src, cache) in enumerate(pairs):
            ins = [src, pos, pt, cache]
            ct = [kind, self.layout, self.posmode, self.T, self.NKV, self.HDT, self.BS, self.posb, self.ptb,
                  self.rpp, self.elb]
            for t in ins:
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            addrs = [t.buffer_address() for t in ins]
            rt = [(xy, addrs + [i, self.nc]) for i, xy in enumerate(self.coords)]
            cfg = ttnn.ReaderConfigDescriptor() if kind == 0 else ttnn.WriterConfigDescriptor()
            progs.append(_K("q4kv_write.cpp", ct, rt, cfg, self.cores))
        io = [x for pr in pairs for x in pr] + [pos, pt]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=progs, cbs=self.cbs))


def FP8KVWrite(dev, T, NKV, HD, nblocks, block_size=64, layout=0, ncores=None):
    """The FP8 KV cache (K and V): layout 0 decode rows (POS[t]), layout 1 prefill [1, NKV, T, HD] (POS[0] + t)."""
    return RowWrite(dev, T, NKV, HD, nblocks, block_size, layout=layout, ncores=ncores)


class QSAAttention(GQAAttention):
    """T <= 32 (decode / verify): as GQAAttention (split-K, combine), output [1, 1, 32, NH*HD].
    prefill=True (T % 32 == 0): q [1, NH, T, HD]; output [1, NH, T, HD] bf16 (normalized), one unit per
    (kv head, 32 queries), the units dealt to the cores longest first."""

    def __init__(self, dev, T, NH=16, NKV=2, HD=256, block_size=64, chunk_tiles=2, splits=None, nblocks=4096,
                 prefill=False, fidelity=ttnn.MathFidelity.HiFi4, sel=False, nsel=512):
        """sel: attend only to the blocks in idx (QSA selection, see kernels/qsa_attn_reader.cpp) + the tails."""
        self.prefill, self.sel, self.nsel = prefill, sel, nsel
        if prefill:
            assert T % 32 == 0
            self._init_prefill(dev, T, NH, NKV, HD, block_size, chunk_tiles, nblocks, fidelity)
            return
        super().__init__(dev, T, NH=NH, NKV=NKV, HD=HD, block_size=block_size, chunk_tiles=chunk_tiles,
                         splits=splits, fidelity=fidelity, nblocks=nblocks, kv_dtype=ttnn.bfloat16)
        self._fp32_state()
        self.m_cbs = self._main_cbs(_cores(self.m_coords))
        # SEL: the union chunk count per kv head for the combine (see kernels/qsa_attn_reader.cpp, CNT)
        self.cnt = [ttnn.from_torch(torch.zeros(8, dtype=torch.int32), dtype=ttnn.uint32, device=dev,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(NKV)] if sel else None

    def _sel_cfg(self):
        """Membership bytes per block (1 bit per query of a unit) and the window size in bytes."""
        Q = {1: 32, 2: 4}.get(self.qmode, self.T)
        mb = 1 if Q <= 8 else 4
        # L1 is shared with the traces' buffers (decode: L1 activations; prefill: the traces' kept L1 outputs):
        # T <= 8 decode: 16 KB (64K tokens per window, + the union list 8-16 KB); T = 32 decode: 8 KB (8K tokens,
        # + 8 KB list); prefill: 16 KB (16K tokens, + 16 KB list)
        memb = 16384 if self.prefill else (8192 if self.qmode == 1 else 16384)
        return Q, mb, memb

    def _main_cbs(self, mc):
        RT, CT, HDT = self.RT, self.CT, self.HDT
        bf, f32 = ttnn.bfloat16, ttnn.float32
        return [
            _cb(mc, 0, RT * HDT, bf), _cb(mc, 1, CT * HDT, bf), _cb(mc, 2, CT * HDT, bf),  # Q, K, V (bf16 tiles)
            _cb(mc, 3, CT if self.qmode == 1 else (2 if self.qmode == 2 else 1) * RT * CT, bf), _cb(mc, 4, 1, bf), _cb(mc, 5, 1, bf),  # mask, ...
            _cb(mc, 6, RT * CT, f32), _cb(mc, 7, RT * CT, bf),  # S, P
            _cb(mc, 8, RT, f32), _cb(mc, 9, RT, f32), _cb(mc, 10, RT, f32), _cb(mc, 11, RT, f32),  # m, l
            _cb(mc, 12, RT, f32), _cb(mc, 13, RT * HDT, f32), _cb(mc, 14, RT * HDT, f32),  # alpha, O
            _cb(mc, 15, 2, bf), _cb(mc, 16, 2, f32), _cb(mc, 17, RT, f32), _cb(mc, 18, RT, f32),  # final
            _cb(mc, 19, 1, f32), _cb(mc, 20, HDT, bf),  # ones, scratch
            _cb(mc, 21, 1, ttnn.uint32, self._ptw()),  # page table (prefill: a window of it)
            _cb(mc, 22, 2 * CT * HDT, FP8), _cb(mc, 23, 2 * CT * HDT, FP8),  # K / V rows (FP8)
        ] + self._sel_cbs(mc)

    def _ptw(self):
        """Page-table bytes in L1: prefill a window of 512 entries (32K tokens; its CBs are near the L1 limit, and the
        whole table is 15.6 KB at 245K), decode all of it."""
        return min(self.ptb, 2048) if self.prefill and os.environ.get("QSA_PTW_FULL") != "1" else self.ptb

    def _sel_cbs(self, mc):
        if not self.sel:
            return []
        Q, mb, memb = self._sel_cfg()
        nl = min(memb // mb, Q * self.nsel + Q)  # union blocks of one window
        return [_cb(mc, 24, 1, ttnn.uint32, Q * self.nsel * 4), _cb(mc, 25, 1, ttnn.uint32, memb),
                _cb(mc, 26, 1, ttnn.uint32, (nl * 4 + 31) // 32 * 32)]

    def _init_prefill(self, dev, T, NH, NKV, HD, block_size, chunk_tiles, nblocks, fidelity):
        self.dev, self.T, self.NH, self.NKV, self.HD, self.BS = dev, T, NH, NKV, HD, block_size
        self.GH, self.HDT, self.CT, self.S = NH // NKV, HD // 32, chunk_tiles, 1
        # selection: units of 4 queries (4 x 8 heads = one row tile, QMODE 2): the union of 4 queries' blocks is ~1.5x
        # one query's, of 32 queries' ~3x (doc/14); dense: units of 32 queries (QMODE 1)
        self.q4 = self.sel and self.GH == 8 and os.environ.get("QSA_PF_Q4", "1") == "1"
        self.RT = 1 if self.q4 else self.GH
        self.qmode = 2 if self.q4 else 1
        self.posb = 32
        self.ptb = ((nblocks * 4 + 31) // 32) * 32
        grid = dev.compute_with_storage_grid_size()
        self.grid = grid
        self.m_ccfg = self._ccfg(fidelity)
        # QMODE 2 writes the heads concatenated, [1, 1, T, NH * HD] (no nlp_concat_heads)
        shape = [1, 1, T, NH * HD] if self.q4 else [1, NH, T, HD]
        self.out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                                  ttnn.DRAM_MEMORY_CONFIG)
        sc = torch.zeros(32, 32)
        sc[0, :] = 1.0
        sc[16, :] = 1.0
        self.sc = ttnn.from_torch(sc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self._fp32_state()
        self._plan_p0 = None

    def _fp32_state(self):
        """A tile of ones (c_CONST; -1e30 and 0 come from fill_tile), and the online-softmax state (l, a, O: CBs 10..14) unpacked
        to dest as fp32 (see kernels/qsa_attn_compute.cpp: precision)."""
        cf = torch.ones(32, 32)
        self.cf = ttnn.from_torch(cf, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(10, 15):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        self.m_ccfg.unpack_to_dest_mode = utd

    def _plan(self, p0):
        """Units (g, qt) longest first onto the least loaded core (work ~ keys = p0 + 32 qt + 32)."""
        if self._plan_p0 == p0:
            return
        NKV = self.NKV
        ncore = self.grid.x * self.grid.y
        Q = 4 if self.q4 else 32
        NQ = self.T // Q
        # work ~ keys: dense p0 + Q (qt + 1); q4 (selection): the union, ~min(keys, ~3K) + a fixed cost
        cost = (lambda qt: min(p0 + Q * qt + Q, 3200) + 512) if self.q4 else (lambda qt: p0 + Q * qt + Q)
        units = sorted(((g, qt) for g in range(NKV) for qt in range(NQ)), key=lambda u: -cost(u[1]))
        load = [0] * min(ncore, len(units))
        lists = [[] for _ in load]
        for g, qt in units:
            c = min(range(len(load)), key=lambda i: load[i])
            load[c] += cost(qt)
            lists[c].append((g, qt))
        self.p_coords = [(i % self.grid.x, i // self.grid.x) for i in range(len(lists))]
        self.p_units = lists
        self.p_cbs = self._main_cbs(_cores(self.p_coords))
        self._plan_p0 = p0

    def _reader_args(self, q, kc, vc, pos, pt, idx, S):
        assert (idx is not None) == self.sel
        Q, mb, memb = self._sel_cfg()
        ins = [q, kc, vc, pos, self.sc, self.cf, pt, idx if self.sel else pos]
        cntw = int(self.sel and not self.prefill)
        r_ct = [self.T, self.RT, self.CT, S, self.BS, self.NKV, self.posb, self.GH, self.HDT, self.qmode, self.ptb,
                int(self.sel), mb, memb, self.nsel, cntw, self._ptw()]
        for t in ins + [self.cnt[0] if cntw else pos]:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        return ins, r_ct, [t.buffer_address() for t in ins]

    def __call__(self, q, kc, vc, pos, pt, idx=None, p0=0):
        """idx (sel): uint32 row-major [T, nsel] selected blocks per query row (topk_large_indices).
        p0 (prefill): the chunk's first position as a Python int, only to balance the cores."""
        if self.prefill:
            return self._call_prefill(q, kc, vc, pos, pt, idx, p0)
        T, RT, CT, HDT, S, NKV = self.T, self.RT, self.CT, self.HDT, self.S, self.NKV
        ins, r_ct, addrs = self._reader_args(q, kc, vc, pos, pt, idx, S)
        w_ct = [RT, HDT, NKV, 0, self.GH, 1] + ttnn.TensorAccessorArgs(self.part).get_compile_time_args()
        pa = self.part.buffer_address()
        mc = _cores(self.m_coords)
        ca = [t.buffer_address() for t in self.cnt] if self.sel else []
        r_rt = [((x, y), addrs + [0, 1, g, s, 0] + ca) for (x, y), (u, g, s) in zip(self.m_coords, self.m_assign)]
        w_rt = [((x, y), [pa, 1, g, s, 0]) for (x, y), (u, g, s) in zip(self.m_coords, self.m_assign)]
        c_rt = [((x, y), [1]) for (x, y) in self.m_coords]
        prog = ttnn.ProgramDescriptor(kernels=[
            _K("qsa_attn_reader.cpp", r_ct, r_rt, ttnn.ReaderConfigDescriptor(), mc),
            _K("qsa_attn_writer.cpp", w_ct, w_rt, ttnn.WriterConfigDescriptor(), mc),
            _K("qsa_attn_compute.cpp", [RT, CT, HDT, 0, int(self.qmode == 1)], c_rt, self.m_ccfg, mc),
        ], cbs=self.m_cbs)
        ttnn.generic_op(ins[:7] + ([idx] + self.cnt if self.sel else []) + [self.part], prog)
        # combine (kernels/gqa_comb_*.cpp, as GQAAttention)
        cc = _cores(self.c_coords)
        # SEL: POS := the chunk count tensor of the kv head (nch - T), C = 1: reads min(S, nch) splits
        cpos = (lambda g: self.cnt[g]) if self.sel else (lambda g: pos)
        cr_ct = [RT, HDT, NKV, S, self.DT, T, 1 if self.sel else CT * 32, 32 if self.sel else self.posb] + \
            ttnn.TensorAccessorArgs(self.part).get_compile_time_args() + \
            ttnn.TensorAccessorArgs(cpos(0)).get_compile_time_args()
        cw_ct = [T, self.GH, HDT, self.DT] + ttnn.TensorAccessorArgs(self.out).get_compile_time_args()
        oa = self.out.buffer_address()
        cr_rt = [((x, y), [pa, cpos(g).buffer_address(), g, r, dg, 0]) for (x, y), (u, g, r, dg) in
                 zip(self.c_coords, self.c_assign)]
        cw_rt = [((x, y), [oa, g, r, dg, 0]) for (x, y), (u, g, r, dg) in zip(self.c_coords, self.c_assign)]
        cc_rt = [((x, y), []) for (x, y) in self.c_coords]
        prog = ttnn.ProgramDescriptor(kernels=[
            _K("gqa_comb_reader.cpp", cr_ct, cr_rt, ttnn.ReaderConfigDescriptor(), cc),
            _K("gqa_comb_writer.cpp", cw_ct, cw_rt, ttnn.WriterConfigDescriptor(), cc),
            _K("gqa_comb_compute.cpp", [self.DT, S], cc_rt, self.c_ccfg, cc),
        ], cbs=self.c_cbs)
        ttnn.generic_op([self.part, pos] + (self.cnt if self.sel else []) + [self.out], prog)
        return self.out

    def _call_prefill(self, q, kc, vc, pos, pt, idx, p0):
        self._plan(p0)
        T, RT, CT, HDT, NKV = self.T, self.RT, self.CT, self.HDT, self.NKV
        ins, r_ct, addrs = self._reader_args(q, kc, vc, pos, pt, idx, 1)
        w_ct = [RT, HDT, NKV, 2 if self.q4 else 1, self.GH, T // 32] + \
            ttnn.TensorAccessorArgs(self.out).get_compile_time_args()
        oa = self.out.buffer_address()
        flat = lambda us: [x for g, qt in us for x in (g, 0, qt)]
        mc = _cores(self.p_coords)
        r_rt = [(xy, addrs + [0, len(us)] + flat(us)) for xy, us in zip(self.p_coords, self.p_units)]
        w_rt = [(xy, [oa, len(us)] + flat(us)) for xy, us in zip(self.p_coords, self.p_units)]
        c_rt = [(xy, [len(us)]) for xy, us in zip(self.p_coords, self.p_units)]
        prog = ttnn.ProgramDescriptor(kernels=[
            _K("qsa_attn_reader.cpp", r_ct, r_rt, ttnn.ReaderConfigDescriptor(), mc),
            _K("qsa_attn_writer.cpp", w_ct, w_rt, ttnn.WriterConfigDescriptor(), mc),
            _K("qsa_attn_compute.cpp", [RT, CT, HDT, 1, 1], c_rt, self.m_ccfg, mc),
        ], cbs=self.p_cbs)
        ttnn.generic_op(ins[:7] + ([idx] if self.sel else []) + [self.out], prog)
        return self.out


# ---------------------------------------------------------------- the Qwen4 attention layer
from ..attn import AttnDecode  # noqa: E402

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG
_SHARED = {}  # (device id, kind, T) -> FP8KVWrite / QSAAttention, shared by every layer


def use_fp8_kv():
    """QWEN4_KV=fp8 (default): this file's cache and kernels; bf16tile: the shared AttnDecode (bfp8 tiles)."""
    return os.environ.get("QWEN4_KV", "fp8") == "fp8"


class Qwen4Attn(AttnDecode):
    """AttnDecode with the row-major FP8 KV cache: T-row modes (decode / verify / 32-row prefill) and the large-T
    prefill (tsugumi/qwen4/prefill.py calls fill_prefill / attn_prefill). The weights and norms are AttnDecode's."""

    def __init__(self, dev, sd, prefix, cfg, max_seq, wdtype=ttnn.bfloat8_b, cache_prefix=None):
        super().__init__(dev, sd, prefix, cfg, max_seq, wdtype=wdtype, cache_prefix=cache_prefix)
        from .indexer import Indexer, use_qsa

        self.idx = None
        if use_qsa():
            self.idx = Indexer(dev, sd, prefix, cfg["hidden_size"], max_seq, cache_prefix=cache_prefix)

    def _shared(self, kind, T, make):
        key = (id(self.dev), kind, T, self.nb)  # nb: kernels sized for the page table
        if key not in _SHARED:
            _SHARED[key] = make()
        return _SHARED[key]

    def init_spec(self, T, block_size=64, chunked=False):
        NKV, HD = self.NKV, self.HD
        self.nb = self.max_seq // block_size
        if not hasattr(self, "kvw_T"):
            self.kp = kv_cache(self.dev, self.nb, NKV, HD, block_size)
            self.vp = kv_cache(self.dev, self.nb, NKV, HD, block_size)
            self.kvw_T, self.qsa_T, self.qsa_sel_T = {}, {}, {}
        self.kvw_T[T] = self._shared("w", T, lambda: FP8KVWrite(self.dev, T, NKV, HD, self.nb, block_size))
        # T = 32 (8 row tiles): 32-key chunks, else the CBs (~1.2 MB at 64) reach the traced L1 activations
        ct = 1 if T * self.NH // self.NKV >= 128 else 2
        mk = lambda sel: lambda: QSAAttention(self.dev, T, NH=self.NH, NKV=NKV, HD=HD, block_size=block_size,
                                              nblocks=self.nb, chunk_tiles=ct, sel=sel)
        self.qsa_T[T] = self._shared("a", T, mk(False))
        if self.idx is not None:  # the selecting variant (sh.qsa_sel, see Qwen4Engine._set_positions)
            self.qsa_sel_T[T] = self._shared("as", T, mk(True))
            self.idx.init_spec(T)

    def init_batch(self, *a, **k):
        raise NotImplementedError("Qwen4 FP8 KV cache: no batched decode")

    def forward_spec(self, x, sh):
        NH, NKV, HD, T = self.NH, self.NKV, self.HD, sh.T
        use_sel = self.idx is not None and getattr(sh, "qsa_sel", True)
        sel = self.idx.forward_spec(x, sh, select=use_sel) if self.idx is not None else None
        y = self.wqkvg(x, out_mem=_L1)

        def part(lo, hi, nh):
            t = ttnn.slice(y, (0, 0, 0, lo), (1, 1, T, hi), memory_config=_L1)
            return ttnn.reshape(t, (1, T, nh, HD), memory_config=_L1)
        q = part(0, NH * HD, NH)
        k = part(NH * HD, (NH + NKV) * HD, NKV)
        v = part((NH + NKV) * HD, (NH + 2 * NKV) * HD, NKV)
        gate = ttnn.slice(y, (0, 0, 0, (NH + 2 * NKV) * HD), (1, 1, 32, (2 * NH + 2 * NKV) * HD), memory_config=_L1)
        ttnn.deallocate(y)
        q = ttnn.rms_norm(q, weight=self.q_norm_s, epsilon=1e-6, memory_config=_L1)
        k = ttnn.rms_norm(k, weight=self.k_norm, epsilon=1e-6, memory_config=_L1)
        q = self._rope(q, sh.cos, sh.sin)
        k = self._rope(k, sh.cos, sh.sin)
        self.kvw_T[T](k, v, self.kp, self.vp, sh.kv_pos, sh.kv_pt)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        if T == 32:
            q = ttnn.permute(q, (0, 2, 1, 3), memory_config=_DRAM)  # [1, NH, 32, HD]
        else:
            q = ttnn.to_memory_config(q, _DRAM)
        o = (self.qsa_sel_T if use_sel else self.qsa_T)[T](q, self.kp, self.vp, sh.kv_pos, sh.kv_pt, idx=sel)  # [1, 1, 32, NH*HD], rows >= T zero
        ttnn.deallocate(q)
        if sel is not None:
            ttnn.deallocate(sel)
        o = ttnn.multiply(o, ttnn.sigmoid(gate, memory_config=_L1), memory_config=_L1)
        ttnn.deallocate(gate)
        return self.wo(o, out_mem=_L1)

    def _rope(self, x, cos, sin, mem=_L1):
        return ttnn.add(ttnn.multiply(x, cos, memory_config=mem),
                        ttnn.multiply(ttnn.matmul(x, self.P, memory_config=mem), sin, memory_config=mem),
                        memory_config=mem)

    # ---- large-T prefill: q [1, NH, T, HD] (q_norm_s: pre-scaled), k / v [1, NKV, T, HD]; positions start.. ----
    def fill_prefill(self, k, v, start_t, pt):
        T = k.shape[2]
        w = self._shared("wp", T, lambda: FP8KVWrite(self.dev, T, self.NKV, self.HD, self.nb, layout=1))
        w(k, v, self.kp, self.vp, start_t, pt)

    def attn_prefill(self, q, start_t, pt, p0, idx=None):
        """idx: the top-512 ids of the chunk's rows (Indexer.prefill), None: dense."""
        T = q.shape[2]
        sel = idx is not None
        kind = ("aps4" if os.environ.get("QSA_PF_Q4", "1") == "1" else "aps") if sel else "ap"
        a = self._shared(kind, T, lambda: QSAAttention(
            self.dev, T, NH=self.NH, NKV=self.NKV, HD=self.HD, nblocks=self.nb, prefill=True, sel=sel))
        # [1, NH, T, HD], or with the 4-query units [1, 1, T, NH * HD] (the shared instance's buffer)
        return a(q, self.kp, self.vp, start_t, pt, idx=idx, p0=p0)
