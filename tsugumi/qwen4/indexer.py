"""Qwen4 QSA indexer on the device (doc/14, QSA step 4-2): caches and kernels. Qwen4 only.

Per attention layer (and the MTP layer):
  raw cache : the indexer key x @ W_k of every token, bf16 row-major, page = 4 tokens x 128 (1 KiB), paged like the
              KV cache (position p: page PT[p // 64] * 16 + (p % 64) // 4, row p % 4)
  kc cache  : the compressed key of every complete 4-token block b = rope(rms(bf16(mean raw[4b..4b+3])) (1+w), 4b),
              bf16 row-major, page = 16 blocks (one 64-token page, 4 KiB): page PT[b // 16], row b % 16
A block's compressed key is (re)computed whenever its last token is written (T-row steps: rows P0..P0+T-1 complete
exactly T/4 blocks, those of positions base..base+T-1, base = P0 rounded down to a multiple of 4; rejected draft
rows are a suffix, so a block holding one is recomputed when its last token is rewritten).

  RowGather  (kernels/q4row_gather.cpp): raw rows base..base+T-1 -> one bf16 tile row [1, 1, 32, 128]
  IndexScore (kernels/q4idx_score_*.cpp): score[t, b] = sum_h relu(q[t, h] . kc[b]) for the visible blocks
             (b < (pos(t) + 1) / 4), else -29952; row-major bf16 [T, NBPAD] for ttnn.experimental.topk_large_indices
"""
import os

import torch
import ttnn

from .qsa_attn import RowWrite, _K, _cb, _cores

NEG = -29952.0


class RowGather:
    def __init__(self, dev, T, nblocks, HD=128, block_size=64, rpp=4):
        assert T % 4 == 0 and T <= 32
        self.dev, self.T, self.HDT, self.BS, self.rpp = dev, T, HD // 32, block_size, rpp
        self.core = _cores([(0, 0)])
        self.posb = 32
        self.ptb = ((nblocks * 4 + 31) // 32) * 32
        self.cbs = [_cb(self.core, 0, 1, ttnn.uint32, self.posb), _cb(self.core, 1, 1, ttnn.uint32, self.ptb),
                    _cb(self.core, 2, 1, ttnn.uint32, T * HD * 2), _cb(self.core, 3, self.HDT, ttnn.bfloat16)]
        self.out = ttnn.from_torch(torch.zeros(1, 1, 32, HD), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def __call__(self, pos, pt, cache):
        ins = [pos, pt, cache, self.out]
        ct = [self.T, self.HDT, self.BS, self.rpp, self.posb, self.ptb]
        for t in ins:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        rt = [((0, 0), [t.buffer_address() for t in ins])]
        ttnn.generic_op(ins, ttnn.ProgramDescriptor(
            kernels=[_K("q4row_gather.cpp", ct, rt, ttnn.ReaderConfigDescriptor(), self.core)], cbs=self.cbs))
        return self.out


class IndexScore:
    """T query rows at positions POS[0].. (q [1, T, 4, 128] bf16 tiles, normed + roped + / sqrt(128)).
    Decode (T <= 32): one row group, the chunks split over every core; prefill: row groups of 8 row tiles (64 queries)
    x splits. nbpad: the output width (decode: max_seq // 4, fixed for the trace; prefill: >= the visible blocks)."""

    def __init__(self, dev, T, nbpad, nblocks, prefill=False):
        self.dev, self.T, self.nbpad = dev, T, nbpad
        assert nbpad % 32 == 0
        self.TPT = min(T, 8)
        self.NQT = (T + self.TPT - 1) // self.TPT
        self.RG = 8 if prefill else self.NQT
        grid = dev.compute_with_storage_grid_size()
        ncore = grid.x * grid.y
        ng = (self.NQT + self.RG - 1) // self.RG
        self.S = max(1, ncore // ng)
        units = [(g, s) for g in range(ng) for s in range(self.S)]
        n = min(len(units), ncore)
        self.coords = [(i % grid.x, i // grid.x) for i in range(n)]
        self.units = [units[i::n] for i in range(n)]
        self.cores = _cores(self.coords)
        self.posb = ((T * 4 + 31) // 32) * 32
        self.ptb = ((nblocks * 4 + 31) // 32) * 32
        c, bf, f32 = self.cores, ttnn.bfloat16, ttnn.float32
        self.cbs = [_cb(c, 0, self.RG * 4, bf), _cb(c, 1, 8, bf), _cb(c, 2, 4, bf), _cb(c, 3, 2, f32),
                    _cb(c, 4, 1, bf), _cb(c, 5, 2, bf), _cb(c, 6, 1, bf), _cb(c, 7, 4, bf, max(2048, self.posb // 4)),
                    _cb(c, 8, 1, ttnn.uint32, self.ptb), _cb(c, 16, 2, bf), _cb(c, 17, 1, ttnn.uint32, 2048),
                    _cb(c, 18, 1, ttnn.uint32, 2048), _cb(c, 19, 1, ttnn.uint32, self.posb)]
        H = torch.zeros(32, 32)
        for tl in range(self.TPT):
            for h in range(4):
                H[tl, h * self.TPT + tl] = 1.0
        self.H = ttnn.from_torch(H, dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev)
        self.cc = ttnn.ComputeConfigDescriptor()
        self.cc.math_fidelity = ttnn.MathFidelity.HiFi4
        self.cc.fp32_dest_acc_en = True
        self.cc.math_approx_mode = False
        self.out = None
        if not prefill:
            self.out = ttnn.allocate_tensor_on_device(ttnn.Shape([T, nbpad]), bf, ttnn.ROW_MAJOR_LAYOUT, dev,
                                                      ttnn.DRAM_MEMORY_CONFIG)

    def __call__(self, q, kc, pos, pt, out=None):
        out = out or self.out
        nbpad = out.shape[-1]
        T = self.T
        flat = lambda us: [x for g, s in us for x in (g, s)]
        rins = [q, kc, pos, pt, self.H]
        r_ct = [T, self.TPT, self.RG, self.NQT, self.S, self.posb, self.ptb]
        for t in rins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        ra = [t.buffer_address() for t in rins]
        w_ct = [T, self.TPT, self.RG, self.NQT, self.S, self.posb] + \
            ttnn.TensorAccessorArgs(out).get_compile_time_args() + ttnn.TensorAccessorArgs(pos).get_compile_time_args()
        wa = [out.buffer_address(), pos.buffer_address(), nbpad]
        r_rt = [(xy, ra + [len(us)] + flat(us)) for xy, us in zip(self.coords, self.units)]
        w_rt = [(xy, wa + [len(us)] + flat(us)) for xy, us in zip(self.coords, self.units)]
        c_rt = [(xy, [len(us)]) for xy, us in zip(self.coords, self.units)]
        prog = ttnn.ProgramDescriptor(kernels=[
            _K("q4idx_score_reader.cpp", r_ct, r_rt, ttnn.ReaderConfigDescriptor(), self.cores),
            _K("q4idx_score_writer.cpp", w_ct, w_rt, ttnn.WriterConfigDescriptor(), self.cores),
            _K("q4idx_score_compute.cpp", [self.TPT], c_rt, self.cc, self.cores)], cbs=self.cbs)
        ttnn.generic_op(rins + [out], prog)
        return out


# ---------------------------------------------------------------- the indexer of one attention layer
from ..attn import rope_rot_matrix  # noqa: E402
from ..ops import DecodeLinear, compute_cfg, has_cache  # noqa: E402

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG
NSEL, CR, IHD, NIH = 512, 4, 128, 4  # selected blocks, tokens per block, indexer head dim, query heads
QSCALE = 1.0 / 16  # q scale (ranking only: any positive constant; a power of two keeps the norm weight exact)
_SHARED = {}  # (device id, kind, T) -> kernels / matrices shared by every layer


DENSE_LAST = 2050  # rows up to this position see at most 512 blocks: dense attention is exact


def needs_select(pos, T):
    """Does a T-row step at positions pos.. need the selection (a row past DENSE_LAST)?"""
    return pos + T - 1 > DENSE_LAST


def use_qsa():
    """QWEN4_QSA=1 (default): the indexer selects the blocks; 0: dense attention over the whole context."""
    return os.environ.get("QWEN4_QSA", "1") == "1"


def mean_matrix(T):
    """[1,1,32,32]: row j = the mean of rows 4j..4j+3 (j < T / 4)."""
    M = torch.zeros(1, 1, 32, 32)
    for j in range(T // CR):
        M[0, 0, j, CR * j:CR * j + CR] = 1.0 / CR
    return M


def mean_matrix_large(T):
    M = torch.zeros(1, 1, T // CR, T)
    j = torch.arange(T // CR)
    for i in range(CR):
        M[0, 0, j, CR * j + i] = 1.0 / CR
    return M


class Indexer:
    """The QSA indexer of one attention layer: index_qk_proj (bf16), its caches and the per-step graph.
    T-row step (forward_spec): raw keys of rows P0.. -> raw cache; gather the rows of the blocks completed by the step
    -> mean -> k_layernorm -> RoPE at 4b -> kc cache; q -> q_layernorm -> RoPE -> scores -> top-512 block ids.
    The step inputs sh.icos / isin ([1,T,1,128], the rows' positions) and sh.kcos / ksin ([1,1,32,128], row j:
    position 4 (P0 // 4 + j)) come from Qwen4Engine._set_positions."""

    def __init__(self, dev, sd, prefix, H, max_seq, cache_prefix=None, block_size=64):
        self.dev, self.max_seq, self.BS = dev, max_seq, block_size
        self.nb = max_seq // block_size
        g = lambda n: sd[prefix + "indexer." + n]
        cp = f"{cache_prefix}.idxqk" if cache_prefix else None
        w = None if has_cache(cp, ttnn.bfloat16) else g("index_qk_proj.weight").T.contiguous().to(torch.bfloat16)
        self.wqk = DecodeLinear(dev, w, ttnn.bfloat16, cache_file=cp, name="idx_qk", shape=(H, NIH * IHD + IHD),
                                fidelity=ttnn.MathFidelity.HiFi4)

        def tt(t):
            return ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.q_norm_s = tt((1.0 + g("q_layernorm.weight").float()).reshape(1, IHD) * QSCALE)
        self.k_norm = tt((1.0 + g("k_layernorm.weight").float()).reshape(1, IHD))
        self.P = tt(rope_rot_matrix(IHD, 64))
        self.raw = ttnn.zeros([self.nb * (block_size // CR), CR * IHD], dtype=ttnn.bfloat16,
                              layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.kc = ttnn.zeros([self.nb, (block_size // CR) * IHD], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=dev)
        self.ck = compute_cfg(ttnn.MathFidelity.HiFi4, fp32_acc=True)
        self.k = {}

    def _shared(self, kind, T, make):
        key = (id(self.dev), kind, T, self.nb)  # nb: kernels sized for the page table
        if key not in _SHARED:
            _SHARED[key] = make()
        return _SHARED[key]

    def init_spec(self, T):
        dev, nb, BS = self.dev, self.nb, self.BS
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.k[T] = dict(
            wraw=self._shared("iw", T, lambda: RowWrite(dev, T, 1, IHD, nb, BS, layout=1, posmode=1, rpp=CR, elb=2,
                                                        kinds=1)),
            gather=self._shared("ig", T, lambda: RowGather(dev, T, nb, IHD, BS, CR)),
            mean=self._shared("im", T, lambda: up(mean_matrix(T))),
            wkc=self._shared("ik", T, lambda: RowWrite(dev, T // CR, 1, IHD, nb, BS // CR, layout=1, posmode=2,
                                                       rpp=BS // CR, elb=2, kinds=1)),
            score=self._shared("is", T, lambda: IndexScore(dev, T, self.max_seq // CR, nb)))

    def _rope(self, x, cos, sin, mem):
        dt = x.dtype
        return ttnn.add(ttnn.multiply(x, cos, memory_config=mem, dtype=dt),
                        ttnn.multiply(ttnn.matmul(x, self.P, memory_config=mem, dtype=dt,
                                                  compute_kernel_config=self.ck), sin, memory_config=mem, dtype=dt),
                        memory_config=mem, dtype=dt)

    def _norm(self, x, w, mem):
        return ttnn.rms_norm(x, weight=w, epsilon=1e-6, memory_config=mem, compute_kernel_config=self.ck)

    def forward_spec(self, x, sh, select=True):
        """x: the attention input [1,1,32,H] (rows < T). Returns the top-512 block ids, uint32 [T, 512]; select=False:
        only the caches (no row sees more than 512 blocks: dense attention is exact), returns None.
        q and the block keys stay fp32 up to the final rounding to bf16 (as the reference: bf16 tensors only for
        the cached raw keys, their mean and the scores)."""
        T, k = sh.T, self.k[sh.T]
        f32, bf = ttnn.float32, ttnn.bfloat16
        y = self.wqk(x, out_mem=_L1, dtype=f32)  # [1,1,32,Np]: q (4 x 128) | raw key (128)
        raw = ttnn.typecast(ttnn.slice(y, (0, 0, 0, NIH * IHD), (1, 1, 32, NIH * IHD + IHD), memory_config=_L1), bf)
        k["wraw"](raw, None, self.raw, None, sh.kv_pos, sh.kv_pt)
        ttnn.deallocate(raw)
        gk = k["gather"](sh.kv_pos, sh.kv_pt, self.raw)
        m = ttnn.matmul(k["mean"], gk, memory_config=_L1, compute_kernel_config=self.ck)  # bf16 (reference)
        mf = ttnn.typecast(m, f32)
        ttnn.deallocate(m)
        kb = self._norm(mf, self.k_norm, _L1)
        ttnn.deallocate(mf)
        kr = self._rope(kb, sh.kcos, sh.ksin, _L1)
        ttnn.deallocate(kb)
        krb = ttnn.typecast(kr, bf)
        ttnn.deallocate(kr)
        k["wkc"](krb, None, self.kc, None, sh.kv_pos, sh.kv_pt)
        ttnn.deallocate(krb)
        if not select:
            ttnn.deallocate(y)
            return None
        q = ttnn.slice(y, (0, 0, 0, 0), (1, 1, T, NIH * IHD), memory_config=_L1)
        ttnn.deallocate(y)
        q = ttnn.reshape(q, (1, T, NIH, IHD), memory_config=_L1)
        qn = self._norm(q, self.q_norm_s, _L1)
        ttnn.deallocate(q)
        qr = self._rope(qn, sh.icos, sh.isin, _L1)
        ttnn.deallocate(qn)
        qb = ttnn.typecast(qr, bf)
        ttnn.deallocate(qr)
        s = k["score"](qb, self.kc, sh.kv_pos, sh.kv_pt)
        ttnn.deallocate(qb)
        return ttnn.experimental.topk_large_indices(s, k=NSEL)

    # ---- large-T prefill: x [1,1,T,H] (DRAM), positions start.. (start % 64 == 0) ----
    def prefill(self, x, T, pos, start_t, pt, rope_rows, mm, select=True):
        """Writes the raw and compressed keys of the chunk; returns the top-512 ids [T, 512] (select) or None."""
        dev, nb, BS = self.dev, self.nb, self.BS
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        # the prefill matmul (fp32 accumulation, bf16 out: an fp32 output's CBs reach the L1 buffers kept by the traces)
        y = mm(x, self.wqk)  # [1,1,T,Np]
        raw = ttnn.slice(y, (0, 0, 0, NIH * IHD), (1, 1, T, NIH * IHD + IHD), memory_config=_DRAM)
        w = self._shared("pw", T, lambda: RowWrite(dev, T, 1, IHD, nb, BS, layout=1, posmode=1, rpp=CR, elb=2,
                                                   kinds=1))
        w(raw, None, self.raw, None, start_t, pt)
        M = self._shared("pm", T, lambda: up(mean_matrix_large(T)))
        m = ttnn.matmul(M, raw, memory_config=_DRAM, compute_kernel_config=self.ck)  # [1,1,T/4,128] bf16
        ttnn.deallocate(raw)
        mf = ttnn.typecast(m, ttnn.float32)
        ttnn.deallocate(m)
        kb = self._norm(mf, self.k_norm, _DRAM)
        ttnn.deallocate(mf)
        kcos, ksin, qcos, qsin = self._prefill_rope(T, pos, rope_rows)
        kf = self._rope(kb, kcos, ksin, _DRAM)
        ttnn.deallocate(kb)
        kr = ttnn.typecast(kf, ttnn.bfloat16)
        ttnn.deallocate(kf)
        wk = self._shared("pk", T, lambda: RowWrite(dev, T // CR, 1, IHD, nb, BS // CR, layout=1, posmode=2,
                                                    rpp=BS // CR, elb=2, kinds=1))
        wk(kr, None, self.kc, None, start_t, pt)
        ttnn.deallocate(kr)
        if not select:
            ttnn.deallocate(y)
            return None
        # q as [T*4, 128] rows (head h of token t: row 4t + h) for the norm and RoPE: [1, T, 4, 128] tiles pad every
        # token's 4 heads to 32 rows (8x the work: ~5.7 ms a layer at T=2048, doc/14); the score kernel's layout once
        # at the end
        qs = ttnn.slice(y, (0, 0, 0, 0), (1, 1, T, NIH * IHD), memory_config=_DRAM)
        ttnn.deallocate(y)
        if os.environ.get("QWEN4_IDX_Q_PAD") == "1":  # the old layout (A/B checks)
            q = ttnn.reshape(ttnn.typecast(qs, ttnn.float32), (1, T, NIH, IHD), memory_config=_DRAM)
            qn = self._norm(q, self.q_norm_s, _DRAM)
            c4, s4 = (ttnn.reshape(t, (1, T, NIH, IHD), memory_config=_DRAM) for t in (qcos, qsin))
            qf = self._rope(qn, c4, s4, _DRAM)
            qr = ttnn.typecast(qf, ttnn.bfloat16)
            for t in (qs, q, qn, c4, s4, qf):
                ttnn.deallocate(t)
            return self._prefill_score(qr, T, pos, start_t, pt)
        q4 = ttnn.reshape(qs, (1, 1, T * NIH, IHD), memory_config=_DRAM)
        q = ttnn.typecast(q4, ttnn.float32)
        ttnn.deallocate(q4)
        qn = self._norm(q, self.q_norm_s, _DRAM)
        ttnn.deallocate(q)
        qf = self._rope(qn, qcos, qsin, _DRAM)
        ttnn.deallocate(qn)
        qb = ttnn.typecast(qf, ttnn.bfloat16)
        ttnn.deallocate(qf)
        qr = ttnn.reshape(qb, (1, T, NIH, IHD), memory_config=_DRAM)
        if qr is not qb:
            ttnn.deallocate(qb)
        return self._prefill_score(qr, T, pos, start_t, pt)

    def _prefill_score(self, qr, T, pos, start_t, pt):
        dev, nb = self.dev, self.nb
        width = max(1024, ((pos + T) // CR + 31) // 32 * 32)
        sc = self._shared("ps", T, lambda: IndexScore(dev, T, width, nb, prefill=True))
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([T, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, _DRAM)
        sc(qr, self.kc, start_t, pt, out=out)
        ttnn.deallocate(qr)
        idx = ttnn.experimental.topk_large_indices(out, k=NSEL)
        ttnn.deallocate(out)
        return idx

    _rope_cache = {}

    def _prefill_rope(self, T, pos, rope_rows):
        """cos / sin of the chunk's blocks [1,1,T/4,128] (positions pos + 4j) and of the q rows [1,1,T*4,128] (row
        4t + h: position pos + t), shared by the layers of one chunk."""
        key = (id(self.dev), T, pos)
        c = Indexer._rope_cache
        if c.get("key") != key:
            for t in c.get("t", ()):
                ttnn.deallocate(t)
            up = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                           device=self.dev)
            rows = [rope_rows(pos + i) for i in range(T)]
            cos = torch.cat([a for a, _ in rows], dim=2)[..., :IHD]  # [1,1,T,128]
            sin = torch.cat([b for _, b in rows], dim=2)[..., :IHD]
            c["key"] = key
            rep = lambda t: t.repeat_interleave(NIH, dim=2)  # [1,1,T*4,128]
            c["t"] = (up(cos[:, :, 0::CR]), up(sin[:, :, 0::CR]), up(rep(cos)), up(rep(sin)))
        return c["t"]
