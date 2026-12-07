"""Python launcher for the fused multi-token GDN recurrence kernel (kernels/gdn_rec_*.cpp).

Tensors (fp32, TILE, DRAM interleaved), H heads, T tokens (rows padded to 32):
  Q, K, V : [1, H, 32, 128]   rows = tokens (q pre-normalized and scaled, k normalized)
  KT      : [1, H, 128, 32]   K transposed (cols = tokens)
  B       : [1, H, 32, 32]    row t = beta_t (all columns)
  G       : [1, H, T*32, 32]  tile t = exp(g_t) everywhere
  E       : [1, 1, T*32, 32]  tile t = row t ones (constant)
  S       : [1, H, 128, 128]  state, updated in place
Returns O [1, H, 32, 128] (row t = o_t).
"""
import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
TILE_BYTES = 4096  # fp32


def _cb(index, ntiles, cores, dtype=ttnn.float32):
    return ttnn.CBDescriptor(
        total_size=ntiles * TILE_BYTES,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=TILE_BYTES)],
    )


class GDNRecKernel:
    def __init__(self, dev, n_heads, T, heads_per_core=1, fp32_unpack=True):
        self.dev = dev
        self.H = n_heads
        self.T = T
        self.hpc = heads_per_core
        n_cores = n_heads // heads_per_core
        grid = dev.compute_with_storage_grid_size()
        coords = [(i % grid.x, i // grid.x) for i in range(n_cores)]
        self.coords = coords
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coords])
        c = self.cores
        self.cbs = [
            _cb(0, 16, c), _cb(1, 16, c),  # S ping-pong
            _cb(2, 4, c), _cb(3, 4, c), _cb(4, 4, c), _cb(5, 4, c),  # Q K KT V
            _cb(6, 1, c), _cb(7, T, c), _cb(8, T, c),  # B G E
            _cb(9, 4, c), _cb(10, 4, c), _cb(11, 4, c),  # D, O ping-pong
            _cb(16, 4, c), _cb(17, 4, c),  # S out, O out
        ]
        utd = [ttnn.UnpackToDestMode.Default] * 64
        if fp32_unpack:
            for i in (0, 1, 7):  # copy_tile sources that must keep full fp32
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        self.ccfg = ttnn.ComputeConfigDescriptor()
        self.ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
        self.ccfg.fp32_dest_acc_en = True
        self.ccfg.math_approx_mode = False
        self.ccfg.unpack_to_dest_mode = utd

    def __call__(self, Q, K, KT, V, B, G, E, S, O=None):
        if O is None:
            O = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.H, 32, 128]), ttnn.float32, ttnn.TILE_LAYOUT,
                                               self.dev, ttnn.DRAM_MEMORY_CONFIG)
        ins = [Q, K, KT, V, B, G, E, S]
        r_ct = [self.T, self.hpc]
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = [self.hpc]
        for t in (S, O):
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        addrs = [t.buffer_address() for t in ins]
        r_rt, w_rt, c_rt = [], [], []
        for n, (x, y) in enumerate(self.coords):
            h0 = n * self.hpc
            r_rt.append(((x, y), addrs + [h0]))
            w_rt.append(((x, y), [S.buffer_address(), O.buffer_address(), h0]))
            c_rt.append(((x, y), []))
        kd = [
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "gdn_rec_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.cores, compile_time_args=r_ct, runtime_args=r_rt,
                config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "gdn_rec_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.cores, compile_time_args=w_ct, runtime_args=w_rt,
                config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "gdn_rec_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.cores, compile_time_args=[self.T, self.hpc], runtime_args=c_rt,
                config=self.ccfg),
        ]
        prog = ttnn.ProgramDescriptor(kernels=kd, cbs=self.cbs)
        ttnn.generic_op(ins + [O], prog)
        return O


class GDNFusedKernel:
    """Post-conv fused GDN: l2norm(k), multi-token recurrence, gated RMSNorm. See kernels/gdn_fused_*.cpp.

    X  [1,1,32,qkv_dim] bf16 (conv+silu output, rows = tokens), Y [1,1,32,Np] bf16 (in-proj output, z part),
    GB [1,1,32,>=2*NV] fp32 (cols 0..NV-1 exp(g), NV..2NV-1 beta), C consts (make_consts), S state fp32.
    Returns OUT [1,1,32,NV*128] bf16 ready for the out projection.
    """

    def __init__(self, dev, NV, NK, T, qkv_dim, kd, heads_per_core=1, dbg=0, snap_all=True, seg=None, groups=1,
                 gate="silu", vsplit=1):
        """gate: the output gate's activation, silu (Qwen3.5/3.6) or sigmoid (Qwen4).
        seg: rows per lane (batched decode: T/seg independent sequences, lane u in rows u*seg.., starting from
        state slot IDX[u] and writing slots u*seg..u*seg+seg-1). None: one sequence of T rows.
        groups: the lanes are split into this many groups, each on its own NV cores (NV * groups cores; the
        recurrence walks only the group's rows), every core writing only its rows of the output.
        vsplit: cores per head (1 or 2): the state's v columns split between them (the recurrence is independent per
        column; the output norm's row sums are exchanged between the pair). One head per core, one lane group."""
        self.seg = seg or T
        assert T % self.seg == 0 and T // self.seg <= 16
        self.groups = groups
        assert groups == 1 or (heads_per_core == 1 and snap_all and (T // self.seg) % groups == 0)
        self.TG = T // groups
        assert vsplit in (1, 2) and (vsplit == 1 or (heads_per_core == 1 and groups == 1))
        self.vs = vsplit
        self.dbg = dbg
        self.snap_all = snap_all
        assert gate in ("silu", "sigmoid"), gate
        self.gate = gate
        self.dev, self.NV, self.NK, self.T, self.hpc = dev, NV, NK, T, heads_per_core
        self.rep = NV // NK
        self.koff = kd // 32
        self.voff = 2 * kd // 32
        self.zoff = qkv_dim // 32
        n_cores = NV // heads_per_core * groups * vsplit
        grid = dev.compute_with_storage_grid_size()
        assert n_cores <= grid.x * grid.y, f"{n_cores} cores for the GDN kernel, the grid has {grid.x * grid.y}"
        self.coords = [(i % grid.x, i // grid.x) for i in range(n_cores)]
        c = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.coords])
        self.cores = c
        bf = lambda i, n: ttnn.CBDescriptor(total_size=n * 2048, core_ranges=c, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
        self.nc = 9 + T
        self.cbs = [
            _cb(0, 16, c), _cb(1, 16, c), bf(2, 4), bf(3, 4), _cb(4, 4, c), bf(5, 4), _cb(6, 1, c), _cb(7, T, c),
            _cb(8, self.nc, c), _cb(9, 4, c), _cb(10, 4, c), _cb(11, 4, c), bf(12, 4), _cb(13, 4, c), _cb(14, 8, c),
            _cb(15, 2, c), _cb(16, 2 * 16 // vsplit, c), bf(17, 4), _cb(18, 4, c), _cb(19, 16, c), _cb(20, 2, c),
        ]
        if vsplit > 1:  # partial norm sums: to the partner, from the partner, kept
            self.cbs += [_cb(21, 1, c), _cb(22, 1, c), _cb(23, 1, c)]
        W = lambda x, y: dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        self.noc = [W(x, y) for x, y in self.coords]
        self.ccfg = ttnn.ComputeConfigDescriptor()
        self.ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
        self.ccfg.fp32_dest_acc_en = True
        self.ccfg.math_approx_mode = False

    @staticmethod
    def make_idx(dev, value=0):
        import torch

        return ttnn.from_torch(torch.full((1, 16), value, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)

    _idx_host = {}  # set_idx's host tensors by value

    @staticmethod
    def set_idx(idx_tensor, value):
        """value: one slot for every lane, or a list (slot of lane u)."""
        import torch

        key = value if isinstance(value, int) else tuple(value)
        h = GDNFusedKernel._idx_host.get(key)
        if h is None:
            t = torch.full((1, 16), value if isinstance(value, int) else 0, dtype=torch.int32)
            if not isinstance(value, int):
                t[0, :len(value)] = torch.tensor(value, dtype=torch.int32)
            h = GDNFusedKernel._idx_host[key] = ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h, idx_tensor)

    @staticmethod
    def make_consts(dev, norm_w, T):
        import torch

        C = torch.zeros(1, 1, (9 + T) * 32, 32)
        C[0, 0, 0:32] = 1.0
        C[0, 0, 32:64] = 1.0 / 128
        C[0, 0, 64:96] = 1e-6
        for j in range(4):
            C[0, 0, (3 + j) * 32:(4 + j) * 32] = norm_w.float()[j * 32:(j + 1) * 32][None, :]
        C[0, 0, 7 * 32:8 * 32] = 128.0
        C[0, 0, 8 * 32:9 * 32] = 128e-6
        for t in range(T):
            C[0, 0, (9 + t) * 32 + t] = 1.0
        return ttnn.from_torch(C, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

    def __call__(self, X, Y, GE, BE, C, S, IDX, OUT=None):
        if OUT is None:
            OUT = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, self.NV * 128]), ttnn.bfloat16,
                                                 ttnn.TILE_LAYOUT, self.dev, ttnn.L1_MEMORY_CONFIG)
        ins = [X, Y, GE, BE, C, S, IDX]
        r_ct = [self.T, self.hpc, self.rep, self.koff, self.voff, self.zoff, self.NV, self.nc, self.seg, self.TG, self.vs]
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = [self.hpc, self.TG if self.snap_all else 1, self.NV, int(self.groups > 1), self.vs]
        for t in (S, OUT):
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        addrs = [t.buffer_address() for t in ins]
        r_rt, w_rt, c_rt = [], [], []
        nh = self.NV // self.hpc * self.vs  # cores per group (vsplit: core n = head n // vs, columns (n % vs) * NJ..)
        nj = 4 // self.vs
        for n, (x, y) in enumerate(self.coords):
            g, h0 = n // nh, (n % nh) // self.vs * self.hpc
            j0 = (n % self.vs) * nj
            r0 = g * self.TG
            r1 = 32 if g == self.groups - 1 else r0 + self.TG  # the last group also writes the padding rows (zero)
            p = self.noc[n ^ 1] if self.vs > 1 else self.noc[n]
            r_rt.append(((x, y), addrs + [h0, r0, j0]))
            w_rt.append(((x, y), [S.buffer_address(), OUT.buffer_address(), h0, r0, r1, j0, p.x, p.y]))
            c_rt.append(((x, y), [r0, j0]))
        kd = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "gdn_fused_reader.cpp"),
                                  source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
                                  compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "gdn_spec_writer.cpp"),
                                  source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
                                  compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "gdn_fused_compute.cpp"),
                                  source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
                                  compile_time_args=[self.T, self.hpc, self.seg, self.TG, self.vs], runtime_args=c_rt,
                                  config=self.ccfg, defines=[("DBG", str(self.dbg)), ("SNAP_ALL", "1" if self.snap_all else "0"),
                                           ("GATE_SIGMOID", "1" if self.gate == "sigmoid" else "0")]),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.cores, initial_value=0)] if self.vs > 1 else []
        ttnn.generic_op(ins + [OUT], ttnn.ProgramDescriptor(kernels=kd, cbs=self.cbs, semaphores=sems))
        return OUT


class GDNConvKernel:
    """Short conv of a T-row step in one op (kernels/gdn_conv_*.cpp): conv history update, the Kc=4 taps and SiLU,
    and Bp <- B. Replaces the concat / selection-matmul / mac chain (15 small ops). With abt (the column tile of the
    a/b logits in Y) and nab (their tiles), one more core computes the gates too: GE = exp(softplus(a + dt_bias) *
    -exp(A_log)) and BE = sigmoid(b) (7 more ops).

    HM [1,1,32,64] m_hist, SH [1,1,32,256] the 4 shift matrices side by side, HC / BP [1,1,32,C] history and previous
    block (updated in place), Y [1,1,32,>=C] in-projection output (columns 0..C-1 = this block), TAPS [1,1,128,C]
    (rows j*32.. = tap j in every row), BIAS / COEF [1,1,32,nab*32] fp32 (every row the same). Returns OUT [1,1,32,C]
    bf16 L1 interleaved (and GE, BE [1,1,32,nab*32] fp32 L1)."""

    def __init__(self, dev, C, abt=0, nab=0):
        self.dev, self.C, self.Ct, self.abt, self.nab = dev, C, C // 32, abt, nab
        g = dev.compute_with_storage_grid_size()
        self.gx = g.x
        self.nc = g.x * g.y - (1 if nab else 0)  # conv cores; the gate core is the next one
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        bf = lambda i, n: ttnn.CBDescriptor(total_size=n * 2048, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
        self.cbs = [bf(0, 10), bf(1, 2), bf(2, 2), bf(3, 2), bf(4, 8), bf(5, 1), bf(6, 2), bf(7, 2)]
        if nab:
            self.cbs += [bf(8, nab)] + [_cb(i, nab, self.cores) for i in (9, 10, 11, 12)]
        self.ccfg = ttnn.ComputeConfigDescriptor()
        self.ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
        self.ccfg.fp32_dest_acc_en = True
        self.ccfg.math_approx_mode = False
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[9] = utd[10] = ttnn.UnpackToDestMode.UnpackToDestFp32  # bias / coef keep full fp32
        self.ccfg.unpack_to_dest_mode = utd

    @staticmethod
    def make_taps(dev, taps):
        """taps [C, 4] -> [1,1,128,C] bf16 (tap j in rows j*32 .. j*32+31)."""
        import torch

        t = taps.float().T.contiguous()  # [4, C]
        return ttnn.from_torch(t[:, None, :].expand(4, 32, t.shape[1]).reshape(1, 1, 128, -1).to(torch.bfloat16),
                               dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    @staticmethod
    def make_rows(dev, v, width):
        """v [n] -> [1,1,32,width] fp32, every row = v (zero-padded)."""
        import torch

        t = torch.zeros(1, 1, 32, width)
        t[..., :v.numel()] = v.float()[None, None, None]
        return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

    def __call__(self, HM, SH, HC, BP, Y, TAPS, BIAS=None, COEF=None):
        L1 = ttnn.L1_MEMORY_CONFIG
        OUT = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, self.C]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             self.dev, L1)
        GE = BE = None
        if self.nab:
            sh = ttnn.Shape([1, 1, 32, self.nab * 32])
            GE = ttnn.allocate_tensor_on_device(sh, ttnn.float32, ttnn.TILE_LAYOUT, self.dev, L1)
            BE = ttnn.allocate_tensor_on_device(sh, ttnn.float32, ttnn.TILE_LAYOUT, self.dev, L1)
        if BIAS is None:  # placeholders without the gates (never read)
            BIAS = COEF = HM
        GE_, BE_ = (GE, BE) if self.nab else (OUT, OUT)
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        ins = [HM, SH, HC, BP, Y, TAPS, BIAS, COEF]
        r_ct = [self.Ct, self.nc, self.abt, self.nab]
        for t in ins:
            r_ct += acc(t)
        w_ct = [self.Ct, self.nc, self.nab] + acc(HC) + acc(OUT) + acc(GE_) + acc(BE_)
        dfs = [("GRID_X", str(self.gx))]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.cores, compile_time_args=ct, common_runtime_args=rt, defines=dfs, config=cfg)
        prog = ttnn.ProgramDescriptor(kernels=[
            kd("gdn_conv_reader.cpp", r_ct, [t.buffer_address() for t in ins], ttnn.ReaderConfigDescriptor()),
            kd("gdn_conv_writer.cpp", w_ct, [t.buffer_address() for t in (HC, OUT, GE_, BE_)],
               ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(  # INP_FLOAT32: the SFPU softplus / exp take their fp32 (not bf16-accurate) paths
                kernel_source=os.path.join(KDIR, "gdn_conv_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
                compile_time_args=[self.Ct, self.nc, self.nab], common_runtime_args=[],
                defines=dfs + [("INP_FLOAT32", "1")], config=self.ccfg),
        ], cbs=self.cbs)
        outs = [OUT] + ([GE, BE] if self.nab else [])
        io = []
        for t in ins + outs:  # without the duplicate placeholders
            if all(t is not u for u in io):
                io.append(t)
        ttnn.generic_op(io, prog)
        return (OUT, GE, BE) if self.nab else OUT
