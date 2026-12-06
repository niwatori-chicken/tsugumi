"""Qwen4 hyper-connection (4 residual streams) and PLE as ttnn ops, for T-row modes (rows <= 32).

Layout: the residual h is [1,1,HC*32,H]: stream s, token t in row s*32 + t (the streams stacked along the rows).
The group RMSNorm of the reference is then a plain RMSNorm over rows, the per-stream projections are batched
matmuls over [1,HC,32,H], and the sums over streams are small matmuls with constant [32, HC*32] matrices.
(The first version kept h as [32, HC*H]: 4 rms_norm on slices and K=8192 matmuls on a few cores, ~270 us per
gated residual; doc/14.)

Gated residual (transformers qwen4_exp Qwen4ExpTextGatedResidual):
  hn = groupRMS(h) (1 + w);  m = sigmoid(up(silu(down(hn) / HC)));  a = mean_s(m_s hn_s)
  inj = 2 sigmoid(inject(hn) / HC);   after the block:  h_s += o inj_s
"""
import math
import os

import torch
import ttnn

from ..ops import DecodeLinear, has_cache, load_or_convert

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels")
_TB = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


class HCKernels:
    """kernels/hc_down_*.cpp (split-K down projection into G partial sums) and kernels/hc_mid_*.cpp (sum of the
    partials, then silu / sigmoid): the K = HC*H, N <= 9 tiles matmul of the gated residual on ~100 cores (ttnn's
    matmuls ran it on 9 cores, ~90 us)."""

    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.gx, self.nc = g.x, g.x * g.y
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.ck = {}
        for dt, fid in ((ttnn.bfloat16, ttnn.MathFidelity.HiFi4), (ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2)):
            c = ttnn.ComputeConfigDescriptor()
            c.math_fidelity, c.fp32_dest_acc_en, c.math_approx_mode = fid, True, False
            self.ck[dt] = c
        self.mck = ttnn.ComputeConfigDescriptor()
        self.mck.math_fidelity, self.mck.fp32_dest_acc_en, self.mck.math_approx_mode = \
            ttnn.MathFidelity.HiFi4, True, False

    def plan(self, Kt_all, Nt):
        """(NN, G): output tiles per core and K groups, the most cores (then the fewest K tiles per core)."""
        best = None
        for NN in (d for d in range(1, min(Nt, 4) + 1) if Nt % d == 0):
            NB = Nt // NN
            G = 1
            while Kt_all % (2 * G) == 0 and NB * 2 * G <= self.nc:
                G *= 2
            key = (NB * G, -Kt_all // G)
            if best is None or key > best[0]:
                best = (key, NN, G)
        return best[1], best[2]

    def _cb(self, i, n, dt, ps):
        return ttnn.CBDescriptor(total_size=n * ps, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])

    def _k(self, src, ct, rt, cfg):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, src),
                                     source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
                                     compile_time_args=ct, common_runtime_args=rt,
                                     defines=[("GRID_X", str(self.gx))], config=cfg)

    def down_mid(self, A, W, NA, inj=True):
        """A [1,1,R,H] bf16 (K tile k = page k), W [1,1,K,Nt*32] -> (ACT [1,1,32,NA*32] = silu(d[:, :NA tiles]),
        INJ [1,1,32,32] = sigmoid(d[:, NA tile]) or None), d = A_flat @ W (A_flat: the K tiles in page order)."""
        Kt_all, Nt = W.shape[-2] // 32, W.shape[-1] // 32
        assert Nt == NA + (1 if inj else 0)
        NN, G = self.plan(Kt_all, Nt)
        Kt = Kt_all // G
        wdt = W.dtype
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        # partial sums in fp32: they nearly cancel (bf16 partials: ~4% error in d)
        P = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, G * 32, Nt * 32]), ttnn.float32, ttnn.TILE_LAYOUT,
                                           self.dev, _L1)
        cbs = [self._cb(0, Kt, ttnn.bfloat16, 2048), self._cb(1, Kt * NN, wdt, _TB[wdt]),
               self._cb(2, NN, ttnn.float32, 4096)]
        prog = ttnn.ProgramDescriptor(kernels=[
            self._k("hc_down_reader.cpp", [Kt, Nt, NN, G, _TB[wdt]] + acc(A) + acc(W),
                    [A.buffer_address(), W.buffer_address()], ttnn.ReaderConfigDescriptor()),
            self._k("hc_down_writer.cpp", [Nt, NN, G, 4096] + acc(P), [P.buffer_address()], ttnn.WriterConfigDescriptor()),
            self._k("hc_down_compute.cpp", [Kt, Nt, NN, G], [], self.ck[wdt])], cbs=cbs)
        ttnn.generic_op([A, W, P], prog)
        ACT = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, NA * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             self.dev, _L1)
        INJ = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             self.dev, _L1) if inj else ACT
        cbs = [self._cb(0, G, ttnn.float32, 4096), self._cb(1, 1, ttnn.bfloat16, 2048)]
        prog = ttnn.ProgramDescriptor(kernels=[
            self._k("hc_mid_reader.cpp", [Nt, G, 4096] + acc(P), [P.buffer_address()], ttnn.ReaderConfigDescriptor()),
            self._k("hc_mid_writer.cpp", [Nt, NA] + acc(ACT) + acc(INJ), [ACT.buffer_address(), INJ.buffer_address()],
                    ttnn.WriterConfigDescriptor()),
            self._k("hc_mid_compute.cpp", [Nt, G, NA], [], self.mck)], cbs=cbs)
        ttnn.generic_op([P, ACT, INJ], prog)
        ttnn.deallocate(P)
        return ACT, (INJ if inj else None)

    def up_mix(self, ACT, WU, HN, NW, HC):
        """a [1,1,32,H] = sum_s sigmoid(ACT @ WU[:, stream s]) * HN_s * NW_s (kernels/hc_up_*.cpp): the up projection,
        sigmoid, the product with the normalized streams and the mean over the streams in one op. WU [Kt*32, HC*H]
        (column tile s*Ht + j), HN / NW stacked [HC*32, H] (NW = (1 + w) / HC)."""
        Kt, Ht = ACT.shape[-1] // 32, HN.shape[-1] // 32
        assert Ht <= self.nc and WU.shape[-1] == HC * Ht * 32
        wdt = WU.dtype
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        A = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, Ht * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                           self.dev, _L1)
        cbs = [self._cb(0, Kt, ttnn.bfloat16, 2048), self._cb(1, Kt * HC, wdt, _TB[wdt]),
               self._cb(2, HC, ttnn.bfloat16, 2048), self._cb(3, HC, ttnn.bfloat16, 2048),
               self._cb(4, 1, ttnn.bfloat16, 2048)]
        ins = [ACT, WU, HN, NW]
        prog = ttnn.ProgramDescriptor(kernels=[
            self._k("hc_up_reader.cpp", [Kt, Ht, HC, _TB[wdt]] + sum((acc(t) for t in ins), []),
                    [t.buffer_address() for t in ins], ttnn.ReaderConfigDescriptor()),
            self._k("hc_up_writer.cpp", [Ht] + acc(A), [A.buffer_address()], ttnn.WriterConfigDescriptor()),
            self._k("hc_up_compute.cpp", [Kt, Ht, HC], [], self.mck)], cbs=cbs)
        ttnn.generic_op(ins + [A], prog)
        return A


def to_streams_host(x, HC):
    """[T<=32, HC*H] (torch) -> [1,1,HC*32,H] rows (padded with zero rows)."""
    T, W = x.shape
    H = W // HC
    out = torch.zeros(HC, 32, H, dtype=x.dtype)
    out[:, :T] = x.view(T, HC, H).transpose(0, 1)
    return out.reshape(1, 1, HC * 32, H)


def from_streams_host(x, HC, T=32):
    """[.., HC*32, H] (torch) -> [T, HC*H]."""
    H = x.shape[-1]
    return x.reshape(HC, 32, H)[:, :T].transpose(0, 1).reshape(T, HC * H)


class HCCtx:
    def __init__(self, dev, H, HC, eps, wdt):
        self.dev, self.H, self.HC, self.eps, self.wdt = dev, H, HC, eps, wdt
        self.R = HC * 32  # rows of the stacked layout
        self.kern = HCKernels(dev)
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                   fp32_dest_acc_en=True, packer_l1_acc=False)
        bf = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        S = torch.zeros(1, 1, 32, self.R)  # S[t, s*32+t] = 1: sum over the streams
        for s in range(HC):
            S[0, 0, torch.arange(32), s * 32 + torch.arange(32)] = 1.0
        self.S_sum = bf(S)
        self.S_mean = bf(S / HC)  # 1/4: exact in bf16
        M = torch.zeros(1, 1, self.R, 32)  # keeps column s in row block s
        for s in range(HC):
            M[0, 0, s * 32:(s + 1) * 32, s] = 1.0
        self.mask = bf(M)
        self.mask2 = bf(2 * M)  # the injection weights are 2 sigmoid(.)
        self.ones = bf(torch.ones(1, 1, 32, H))  # [R,32] @ ones: the row's sum of its 32 columns, over H columns
        r0 = torch.zeros(1, 1, 32, H)
        r0[0, 0, 0] = 1.0
        self.row0 = bf(r0)  # [R,32] @ row0: column 0 over H columns
        self.onesH = bf(torch.ones(1, 1, H, 32))  # row sums of [R,H] (in every column)

    def mm(self, a, b, mem=_L1):
        return ttnn.matmul(a, b, memory_config=mem, compute_kernel_config=self.ck)

    def norm_w(self, w, scale=1.0):
        """(1 + w) * scale of a grouped norm weight [HC*H] as [1,1,R,H] (row block s = stream s's weight)."""
        H, HC = self.H, self.HC
        t = ((1.0 + w.float()) * scale).view(HC, 1, H).expand(HC, 32, H).reshape(1, 1, self.R, H).contiguous()
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=_DRAM)

    def gnorm(self, x, w):
        """RMSNorm of every row of x [1,1,R,H] (= every stream of every token) times w (norm_w)."""
        n = ttnn.rms_norm(x, epsilon=self.eps, memory_config=_L1, compute_kernel_config=self.ck)
        out = ttnn.multiply(n, w, memory_config=_L1)
        ttnn.deallocate(n)
        return out

    def weight(self, w, cache):
        """Host weight [..., K, N] -> device DRAM interleaved (cached)."""
        w = w.contiguous().to(torch.bfloat16)
        w = w.view(*([1] * (4 - w.dim())), *w.shape)
        return load_or_convert(self.dev, None if has_cache(cache, self.wdt) else w, self.wdt, _DRAM, cache)

    def per_stream(self, w):
        """[HC*H, N] (rows = input features of the 4 streams) -> [1, HC, H, N]."""
        return w.reshape(1, self.HC, self.H, -1)

    def rep(self, x, dim):
        """HC copies of x [1,1,32,W] along dim (1: [1,HC,32,W] batch; 2: [1,1,R,W] rows)."""
        return ttnn.concat([x] * self.HC, dim=dim, memory_config=_L1)

    def expand(self, v, mask=None):
        """v [1,1,32,32] (column s = a per-token value of stream s) -> [1,1,R,H] (row block s = column s, times
        mask's value)."""
        v4 = self.rep(v, 2)
        vm = ttnn.multiply(v4, self.mask if mask is None else mask, memory_config=_L1)
        ttnn.deallocate(v4)
        out = self.mm(vm, self.ones)
        ttnn.deallocate(vm)
        return out


class GatedResidual:
    """hn = RMSNorm of every stream row (no weight); the norm weight (1 + w) is folded into the down projection's
    rows and, with the 1/HC of the mean, into NW of the up / mixing kernel."""

    def __init__(self, cx: HCCtx, sd, prefix, cache, combine=True):
        self.cx, self.combine = cx, combine
        HC = cx.HC
        w1 = 1.0 + sd[prefix + "hc_norm.weight"].float()
        self.nw = cx.norm_w(sd[prefix + "hc_norm.weight"], 1.0 / HC)  # 1/HC: exact
        wd = sd[prefix + "input_mix_weight_down.weight"].float().T / HC  # [HC*H, Rk], the /HC folded in (exact)
        self.Rk = wd.shape[1]
        if combine:
            wi = sd[prefix + "block_inject_weight.weight"].float().T / HC  # [HC*H, HC]
            wd = torch.cat([wd, torch.nn.functional.pad(wi, (0, 32 - HC))], 1)
        self.wd = cx.weight(wd * w1[:, None], cache + ".downw")  # [1,1,HC*H,Rk(+32)]: K tile s*Ht+j = page s*Ht+j
        self.wu = cx.weight(sd[prefix + "input_mix_weight_up.weight"].float().T, cache + ".upf")  # [Rk, HC*H]

    def __call__(self, h):
        """h [1,1,R,H] -> (a [1,1,32,H] L1, injection weights [1,1,R,H] L1 or None)."""
        cx, Rk, HC = self.cx, self.Rk, self.cx.HC
        hn = ttnn.rms_norm(h, epsilon=cx.eps, memory_config=_L1, compute_kernel_config=cx.ck)
        act, inj_s = cx.kern.down_mid(hn, self.wd, Rk // 32, inj=self.combine)
        a = cx.kern.up_mix(act, self.wu, hn, self.nw, HC)
        ttnn.deallocate(act)
        ttnn.deallocate(hn)
        inj = None
        if self.combine:
            inj = cx.expand(inj_s, cx.mask2)
            ttnn.deallocate(inj_s)
        return a, inj

    @staticmethod
    def inject(cx, h, o, inj):
        """h + o inj_s for every stream s: o [1,1,32,H] L1, inj [1,1,R,H] from __call__."""
        o4 = cx.rep(o, 2)
        t = ttnn.multiply(o4, inj, memory_config=_L1)
        ttnn.deallocate(o4)
        out = ttnn.add(h, t, memory_config=_L1)
        ttnn.deallocate(t)
        return out


class PLE:
    """n-gram embedding injection (before layer ple_layer). Per row: e [2048] from the host table;
    k = groupRMS(key_proj e), v = value_proj e, q = groupRMS(h); g_s = ssqrt(k_s . q_s / sqrt(H));
    gv_s = sigmoid(g_s) v; out = gv + silu(dilated causal conv(groupRMS(gv))) (kernel 4, dilation 3: rows t, t-3,
    t-6, t-9, with a 9-row history across steps); h += out."""

    HIST = 9  # (kernel - 1) * dilation

    def __init__(self, cx: HCCtx, sd, prefix, cache, dil=3, K=4):
        self.cx = cx
        self.dil, self.K = dil, K
        assert (K - 1) * dil == self.HIST
        HC, H = cx.HC, cx.H
        wk = sd[prefix + "key_proj.weight"].float().T  # [E, HC*H]
        self.wk = cx.weight(wk.reshape(-1, HC, H).transpose(0, 1).unsqueeze(0), cache + ".key4")  # [1,HC,E,H]
        self.wv = cx.weight(sd[prefix + "value_proj.weight"].float().T, cache + ".value")  # [E, H]
        self.nk = cx.norm_w(sd[prefix + "norm_key.weight"])
        self.nq = cx.norm_w(sd[prefix + "norm_query.weight"])
        self.nc = cx.norm_w(sd[prefix + "norm_conv.weight"])
        taps = sd[prefix + "conv1d.weight"].float()[:, 0]  # [HC*H, K]
        bf = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=cx.dev)
        self.taps = [bf(to_streams_host(taps[:, j].view(1, -1).expand(32, -1).contiguous(), HC)) for j in range(K)]
        z = lambda: bf(torch.zeros(1, 1, cx.R, H))
        self.Hc, self.Bp = z(), z()  # per stream block: history rows 0..8 (oldest first) / the previous step's rows
        self.modes = {}

    @classmethod
    def _sel(cls, HC, f):
        """[1,1,HC*32,HC*64] selection over [hist (HC*32 rows); new (HC*32 rows)], the same per stream block:
        f() -> {(row, index)} with index into [hist_0..hist_8, new_0..]."""
        M = torch.zeros(1, 1, HC * 32, HC * 64)
        for r, i in f():
            for s in range(HC):
                col = s * 32 + i if i < cls.HIST else HC * 32 + s * 32 + i - cls.HIST
                M[0, 0, s * 32 + r, col] = 1.0
        return M

    def init_mode(self, T):
        if T in self.modes:
            return
        bf = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.cx.dev)
        shifts = []
        for j in range(self.K):
            d = (self.K - 1 - j) * self.dil  # tap j reads the row d tokens back
            shifts.append(bf(self._sel(self.cx.HC, lambda: [(t, self.HIST + t - d) for t in range(T)])))
        self.modes[T] = dict(shift=shifts, hist=bf(self.hist_matrix(0, self.cx.HC)))

    @classmethod
    def hist_matrix(cls, a, HC):
        """New history after a committed rows of the previous step: [hist_0..8, Bp_0..Bp_{a-1}][a + k]."""
        return cls._sel(HC, lambda: [(k, a + k) for k in range(cls.HIST)])

    def set_hist(self, T, a_prev):
        t = self.modes[T]["hist"]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self.hist_matrix(a_prev, self.cx.HC), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), t)

    def reset(self):
        for t in (self.Hc, self.Bp):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.zeros(tuple(t.shape)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), t)

    def __call__(self, h, e, T, sel_ck):
        cx = self.cx
        md = self.modes[T]
        e4 = cx.rep(e, 1)
        kp = cx.mm(e4, self.wk)  # [1,HC,32,H]
        ttnn.deallocate(e4)
        k = cx.gnorm(ttnn.reshape(kp, (1, 1, cx.R, cx.H)), self.nk)
        ttnn.deallocate(kp)
        q = cx.gnorm(h, self.nq)
        kq = ttnn.multiply(k, q, memory_config=_L1)
        ttnn.deallocate(k)
        ttnn.deallocate(q)
        g = cx.mm(kq, cx.onesH)  # [1,1,R,32]: k_s . q_s in every column
        ttnn.deallocate(kq)
        g1 = ttnn.multiply(g, 1.0 / math.sqrt(cx.H), memory_config=_L1)
        ttnn.deallocate(g)
        sgn = ttnn.sign(g1, memory_config=_L1)
        ab = ttnn.clamp(ttnn.abs(g1, memory_config=_L1), min=1e-6, memory_config=_L1)
        ttnn.deallocate(g1)
        sq = ttnn.sqrt(ab, memory_config=_L1)
        ttnn.deallocate(ab)
        g2 = ttnn.multiply(sq, sgn, memory_config=_L1)
        ttnn.deallocate(sq)
        ttnn.deallocate(sgn)
        s = ttnn.sigmoid(g2, memory_config=_L1)
        ttnn.deallocate(g2)
        sx = cx.mm(s, cx.row0)  # [1,1,R,H]
        ttnn.deallocate(s)
        v = cx.mm(e, self.wv)  # [1,1,32,H]
        v4 = cx.rep(v, 2)
        ttnn.deallocate(v)
        gv = ttnn.multiply(sx, v4, memory_config=_L1)
        ttnn.deallocate(sx)
        ttnn.deallocate(v4)
        gn = cx.gnorm(gv, self.nc)
        # dilated causal conv over [history; this step's rows], per stream block
        cat = ttnn.concat([self.Hc, self.Bp], dim=2, memory_config=_L1)
        hn = ttnn.matmul(md["hist"], cat, memory_config=_L1, compute_kernel_config=sel_ck)
        ttnn.deallocate(cat)
        ttnn.copy(hn, self.Hc)
        ttnn.deallocate(hn)
        cat = ttnn.concat([self.Hc, gn], dim=2, memory_config=_L1)
        conv = None
        for j in range(self.K):
            sj = ttnn.matmul(md["shift"][j], cat, memory_config=_L1, compute_kernel_config=sel_ck)
            if conv is None:
                conv = ttnn.multiply(sj, self.taps[j], memory_config=_L1)
            else:
                c2 = ttnn.mac(sj, self.taps[j], conv)
                ttnn.deallocate(conv)
                conv = c2
            ttnn.deallocate(sj)
        ttnn.deallocate(cat)
        ttnn.copy(gn, self.Bp)
        ttnn.deallocate(gn)
        c = ttnn.silu(conv, memory_config=_L1)
        ttnn.deallocate(conv)
        o = ttnn.add(gv, c, memory_config=_L1)
        ttnn.deallocate(gv)
        ttnn.deallocate(c)
        out = ttnn.add(h, o, memory_config=_L1)
        ttnn.deallocate(o)
        return out
