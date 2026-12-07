"""Launcher for kernels/moe_gemm_*.cpp: grouped GEMM over rows sorted by expert (MoE prefill, method C, doc/12).

Y[rows of e] = X[rows of e] @ W[e], X [1,1,R,K] bf16, W [1,1,E*K,N] bfp4 (experts stacked along K), Y [1,1,R,N].
The schedule is a list of units (e, r0, nr, n0): row tiles r0..r0+nr-1 belong to expert e, output column tiles
n0..n0+NN-1. Each core reads a unit's [K, NN] weight slice once and streams the unit's row tiles through it.
Units are spread over all cores by a greedy balance; the schedule goes in runtime arguments (no recompile)."""
import os

import numpy as np

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")


class MoEGemm:
    def __init__(self, dev, K, N, NN=8, U=16, nr_max=8, CT=2, RT=2, wbuf=None, xbuf=2, layout=0, fuse=False):
        """layout: 0 W interleaved [E*K, N]; 1 / 2 the bank-local gate/up / down tensors of tsugumi/moe_bl.py.
        fuse (layout 1, RT 1, CT 4): Y = silu(gate) * up [R, N/2] (kernels/moe_gemm_*.cpp FUSE); a unit's NN columns
        are NN/2 gate columns and the same up columns."""
        self.dev, self.Kt, self.Nt, self.NN, self.U, self.nr_max = dev, K // 32, N // 32, NN, U, nr_max
        self.layout, self.fuse = layout, fuse
        assert not fuse or (layout == 1 and RT == 1 and CT == 4)
        self.CT, self.RT = CT, RT
        assert NN % CT == 0
        assert self.Nt % NN == 0
        g = dev.compute_with_storage_grid_size()
        self.coords = [(x, y) for y in range(g.y) for x in range(g.x)]
        # one rectangle (not one range per core): binaries and CB configs go out as one multicast
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.wtb = 576  # bfp4_b tile
        cb = lambda i, n, dt, ps: ttnn.CBDescriptor(total_size=n * ps, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
        if wbuf is None:  # double-buffer the weight slice when it fits next to the X rows (1.5 MB of L1)
            wbuf = 2 if 2 * self.Kt * NN * self.wtb + xbuf * RT * self.Kt * 2048 < 1300 * 1024 else 1
        self.cbs = [cb(0, xbuf * RT * self.Kt, ttnn.bfloat16, 2048),
                    cb(1, wbuf * self.Kt * NN, ttnn.bfloat4_b, self.wtb), cb(2, 2 * RT * CT, ttnn.bfloat16, 2048)]
        self.ck = ttnn.ComputeConfigDescriptor()
        self.ck.math_fidelity = ttnn.MathFidelity.LoFi
        self.ck.fp32_dest_acc_en = True
        self.ck.math_approx_mode = False

    def units(self, tiles_per_expert, offsets):
        """tiles_per_expert[e] row tiles of expert e starting at row tile offsets[e] -> int32 array [n, 4] of
        (e, r0, nr, n0)."""
        t = np.asarray(tiles_per_expert, dtype=np.int64)
        o = np.asarray(offsets, dtype=np.int64)
        nch = (t + self.nr_max - 1) // self.nr_max  # row chunks per expert
        e = np.repeat(np.arange(len(t)), nch)
        first = np.repeat(np.cumsum(nch) - nch, nch)
        a = (np.arange(len(e)) - first) * self.nr_max  # chunk start within the expert
        nr = np.minimum(self.nr_max, t[e] - a)
        r0 = o[e] + a
        ns = self.Nt // self.NN
        out = np.empty((len(e) * ns, 4), dtype=np.int64)
        out[:, 0] = np.repeat(e, ns)
        out[:, 1] = np.repeat(r0, ns)
        out[:, 2] = np.repeat(nr, ns)
        out[:, 3] = np.tile(np.arange(ns) * (self.NN // 2 if self.fuse else self.NN), len(e))
        return out

    def __call__(self, X, W, Y, units, Y2=None, gather=None):
        """Y2: when given, output columns >= N/2 go there (Y and Y2 [1,1,R,N/2]). Y in ROW_MAJOR layout (RT = 1): the
        compute packs untilized and the writer writes rows (MoE prefill combine, tsugumi/moe.py)."""
        rm = Y.layout == ttnn.ROW_MAJOR_LAYOUT
        assert not rm or (self.RT == 1 and Y2 is None)
        nc = len(self.coords)
        units = np.asarray(units, dtype=np.int64).reshape(-1, 4)
        n = len(units)
        # balance: biggest first, dealt to the cores in a snake order (close to greedy, all in numpy)
        order = np.argsort(-units[:, 2], kind="stable")
        i = np.arange(n)
        rnd, p = i // nc, i % nc
        core = np.where(rnd % 2 == 0, p, nc - 1 - p)
        if rnd[-1] + 1 > self.U if n else False:  # too many units per core for one launch: split the schedule
            half = n // 2
            self(X, W, Y, units[:half], Y2, gather)
            return self(X, W, Y, units[half:], Y2, gather)
        A = np.zeros((nc, self.U, 4), dtype=np.int64)
        A[core, rnd] = units[order]
        cnt = np.bincount(core, minlength=nc)
        if os.environ.get("MOEGEMM_SCHED", "1") == "1":
            return self._launch_sched(X, W, Y, Y2, A, cnt, rm, gather)
        A = A.reshape(nc, -1)
        ax, aw, ay = X.buffer_address(), W.buffer_address(), Y.buffer_address()
        Rt = X.shape[-2] // 32
        rows = A.tolist()
        cl = cnt.tolist()
        rd = [(c, [ax, aw, cl[j]] + rows[j] + [Rt]) for j, c in enumerate(self.coords)]
        ay2 = (Y2 if Y2 is not None else Y).buffer_address()
        wr = [(c, [ay, cl[j]] + rows[j] + [ay2]) for j, c in enumerate(self.coords)]
        cp = [(c, [cl[j]] + rows[j]) for j, c in enumerate(self.coords)]
        r_ct = [self.Kt, self.Nt, self.NN, self.U, self.wtb, self.RT, int(W.layout == ttnn.ROW_MAJOR_LAYOUT),
                int(os.environ.get("MOEGEMM_DBG_R", "0")), self.layout, self.dev.dram_grid_size().x]
        r_ct += ttnn.TensorAccessorArgs(X).get_compile_time_args() + ttnn.TensorAccessorArgs(W).get_compile_time_args()
        w_ct = [self.Nt, self.NN, self.CT, self.RT, int(os.environ.get("MOEGEMM_DBG_W", "0")), int(Y2 is not None),
                self.U] + ttnn.TensorAccessorArgs(Y).get_compile_time_args() + \
            ttnn.TensorAccessorArgs(Y2 if Y2 is not None else Y).get_compile_time_args()
        K = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.cores, compile_time_args=cta, runtime_args=rt, config=cfg,
            defines=[("ROWMAJ", "1" if rm else "0"), ("FUSE", "1" if self.fuse else "0")])
        prog = ttnn.ProgramDescriptor(kernels=[
            K("moe_gemm_reader.cpp", r_ct, rd, ttnn.ReaderConfigDescriptor()),
            K("moe_gemm_writer.cpp", w_ct, wr, ttnn.WriterConfigDescriptor()),
            K("moe_gemm_compute.cpp", [self.Kt, self.NN, self.CT, self.RT, int(os.environ.get("MOEGEMM_SKIP", "0"))],
              cp, self.ck),
        ], cbs=self.cbs)
        ttnn.generic_op([X, W, Y] + ([Y2] if Y2 is not None else []), prog)
        return Y

    def _launch_sched(self, X, W, Y, Y2, A, cnt, rm, gather=None):
        """The schedule in a DRAM tensor (one page per core) and the addresses in common args: the per-core runtime
        args took ~0.8 ms of host time a launch (doc/14). gather = (HR, SRC, T): X is rows SRC of the row-major HR
        [T, K] (kernels/moe_gemm_reader.cpp GATH; X is then only a placeholder: pass HR)."""
        import torch
        nc, SW = len(self.coords), self.SW
        S = np.zeros((nc, SW), dtype=np.int32)
        S[:, 0] = cnt
        S[:, 1:1 + 4 * self.U] = A.reshape(nc, -1)
        St = ttnn.from_torch(torch.from_numpy(S), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        self.launch(X, W, Y, St, Y2, gather)
        ttnn.deallocate(St)  # (the commands run in order: a later write to its pages comes after this program)
        return Y

    @property
    def SW(self):
        """Words of a core's schedule page: n units, then (e, r0, nr, n0) per unit (64 B multiple)."""
        return -(-(1 + 4 * self.U) // 16) * 16

    def max_units(self, Rm, E):
        """Worst-case units for Rm sorted rows over E experts (every expert's rows chunked by nr_max)."""
        return (E + -(-(Rm // 32) // self.nr_max)) * (self.Nt // self.NN)

    def launch(self, X, W, Y, St, Y2=None, gather=None, wscale=False):
        """Run with the schedule St (uint32 [n cores, SW], one page per core; made by the host or on the device by
        kernels/moe_route.cpp). wscale (fuse + gather): scale each row by the routing weight in its SRC word's high
        half (kernels/moe_gemm_*.cpp WSCALE)."""
        assert not wscale or (self.fuse and gather is not None)
        SW = self.SW
        rm = Y.layout == ttnn.ROW_MAJOR_LAYOUT
        if not hasattr(self, "_sched_cb"):
            g = self.dev.compute_with_storage_grid_size()
            self._gx = g.x
            self._sched_cb = ttnn.CBDescriptor(total_size=SW * 4, core_ranges=self.cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=SW * 4)])
        Rt = (gather[1].shape[-2] if gather is not None else X.shape[-2] // 32)
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct = [self.Kt, self.Nt, self.NN, self.U, self.wtb, self.RT, int(W.layout == ttnn.ROW_MAJOR_LAYOUT),
                int(os.environ.get("MOEGEMM_DBG_R", "0")), self.layout, self.dev.dram_grid_size().x]
        r_ct += acc(X) + acc(W) + acc(St)
        if gather is not None:
            r_ct += acc(gather[0]) + acc(gather[1])
        w_ct = [self.Nt, self.NN, self.CT, self.RT, int(os.environ.get("MOEGEMM_DBG_W", "0")), int(Y2 is not None),
                self.U] + acc(Y) + acc(Y2 if Y2 is not None else Y)
        defs = [("ROWMAJ", "1" if rm else "0"), ("SCHED", "1"), ("SW", str(SW)), ("GRID_X", str(self._gx)),
                ("FUSE", "1" if self.fuse else "0"), ("GATH", "1" if gather is not None else "0"),
                ("GATH_T", str(gather[2] if gather is not None else 0)), ("WSCALE", "1" if wscale else "0")]
        K = lambda src, cta, crt, cfg: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.cores, compile_time_args=cta, common_runtime_args=crt, config=cfg, defines=defs)
        ay2 = (Y2 if Y2 is not None else Y).buffer_address()
        prog = ttnn.ProgramDescriptor(kernels=[
            K("moe_gemm_reader.cpp", r_ct, [X.buffer_address(), W.buffer_address(), St.buffer_address(), Rt] +
              ([gather[0].buffer_address(), gather[1].buffer_address()] if gather is not None else []),
              ttnn.ReaderConfigDescriptor()),
            K("moe_gemm_writer.cpp", w_ct, [Y.buffer_address(), ay2], ttnn.WriterConfigDescriptor()),
            K("moe_gemm_compute.cpp", [self.Kt, self.NN, self.CT, self.RT, int(os.environ.get("MOEGEMM_SKIP", "0"))],
              [], self.ck),
        ], cbs=self.cbs + [self._sched_cb] + (self._gath_cbs(wscale) if gather is not None else []))
        ins = [X, W, St] + ([gather[1]] if gather is not None else [])
        ttnn.generic_op(ins + [Y] + ([Y2] if Y2 is not None else []), prog)
        return Y

    def _gath_cbs(self, wscale=False):
        """GATH: CB 4 a row tile's sources (32 words), CB 6 its rows ([32, Kt*32] row-major, Kt pages); WSCALE: CB 7
        the row weights (one bf16 tile per row tile)."""
        mk = lambda i, n, dt, ps: ttnn.CBDescriptor(total_size=n * ps, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
        return [mk(4, 1, ttnn.uint32, 128), mk(6, self.Kt, ttnn.bfloat16, 2048)] + \
            ([mk(7, 2, ttnn.bfloat16, 2048)] if wscale else [])
