"""Launcher for kernels/moe_dec_*.cpp: the routed experts of a T-row decode step inside a trace (doc/12, H3).

The top-k tile (expert ids, from ttnn.topk on device) and the routing weight tile go straight to the kernels, which
list the distinct experts of the T rows themselves (same list on every core), so nothing depends on the host:
  gate/up: A[s] = silu(x @ Wg[u_s]) * (x @ Wu[u_s]) * w[:, u_s]   (units (slot, NN columns) over all cores)
  down:    out  = sum_s A[s] @ Wd[u_s]   (core = (NN output columns, slot group g); partial sums in dst, the G group
           sums added afterwards)
Weights are method C's stacks: w_gu [1,1,E*H,2I] (gate columns, then up), w_dn [1,1,E*I,H], bfp4 DRAM interleaved.
Runtime arguments are only buffer addresses and the core index: the program is the same for every routing."""
import os

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG


class MoEDecodeExperts:
    def __init__(self, dev, H, I, E, k, T, nn_gu=1, nn_dn=2):
        self.dev, self.H, self.I, self.E, self.k, self.T = dev, H, I, E, k, T
        self.nn_gu, self.nn_dn = nn_gu, nn_dn
        self.Umax = min(T * k, E)
        g = dev.compute_with_storage_grid_size()
        self.gx = g.x
        self.coords = [(x, y) for y in range(g.y) for x in range(g.x)]
        # one rectangle (not 110 single-core ranges): binaries, CB configs and common args go out as one multicast
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.nc = len(self.coords)
        assert (I // 32) % nn_gu == 0 and (H // 32) % nn_dn == 0 and nn_dn <= 4
        assert (H // 32) // nn_dn <= self.nc
        self.G = self.nc // ((H // 32) // nn_dn)  # slot groups of the down kernel (partial sums, added afterwards)
        # A [Umax*32, I] bf16: in L1 when small (every down core reads all of it)
        self.a_mem = _L1 if self.Umax * 32 * I * 2 <= 2 << 20 else _DRAM
        self.ck = ttnn.ComputeConfigDescriptor()
        self.ck.math_fidelity = ttnn.MathFidelity.LoFi
        self.ck.fp32_dest_acc_en = True
        self.ck.math_approx_mode = False
        self.wtb = 576  # bfp4_b tile

    def _cb(self, i, n, dt, ps):
        return ttnn.CBDescriptor(total_size=n * ps, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])

    def _kernel(self, src, cta, crt, cfg, defines=()):
        # only common runtime args (one copy for all cores: cheap to dispatch); the core index comes from the core's
        # logical coordinates
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, src),
                                     source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
                                     compile_time_args=cta, common_runtime_args=crt,
                                     defines=[("GRID_X", str(self.gx))] + list(defines),
                                     config=cfg)

    def gate_up(self, x, idx, wts, w_gu, A):
        Kt, Nt, NN = self.H // 32, 2 * self.I // 32, self.nn_gu
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct = [Kt, Nt, NN, self.T, self.k, self.E, self.nc, self.wtb, int(os.environ.get("MOEDEC_DBG_R", "0"))] + acc(x) + acc(w_gu) + acc(idx) + acc(wts)
        w_ct = [Nt // 2, NN, self.T, self.k, self.E, self.nc] + acc(idx) + acc(A)
        ax, aw, ai, ar, aa = (t.buffer_address() for t in (x, w_gu, idx, wts, A))
        rd, wr, cp = [ax, aw, ai, ar], [ai, aa], []
        cbs = [self._cb(0, Kt, ttnn.bfloat16, 2048), self._cb(1, 2 * 2 * NN * Kt, ttnn.bfloat4_b, self.wtb),
               self._cb(2, 2, ttnn.bfloat16, 2048), self._cb(3, 2, ttnn.bfloat16, 2048),
               self._cb(4, 1, ttnn.uint32, 64), self._cb(5, 2, ttnn.bfloat16, 2048),
               self._cb(6, 1, ttnn.bfloat16, 2048)]
        dfs = ()
        prog = ttnn.ProgramDescriptor(kernels=[
            self._kernel("moe_dec_gu_reader.cpp", r_ct, rd, ttnn.ReaderConfigDescriptor(), dfs),
            self._kernel("moe_dec_gu_writer.cpp", w_ct, wr, ttnn.WriterConfigDescriptor(), dfs),
            self._kernel("moe_dec_gu_compute.cpp", [Kt, NN, int(os.environ.get("MOEDEC_SKIP", "0"))], cp, self.ck)], cbs=cbs)
        ttnn.generic_op([x, w_gu, idx, wts, A], prog)
        return A

    def down(self, A, idx, w_dn, out):
        Kt, Nt, NN = self.I // 32, self.H // 32, self.nn_dn
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct = [Kt, Nt, NN, self.T, self.k, self.E, self.wtb, int(os.environ.get("MOEDEC_DBG_DN", "0")), self.G] + acc(A) + acc(w_dn) + acc(idx)
        w_ct = [NN, Nt, self.G] + acc(out)
        aa, aw, ai, ao = (t.buffer_address() for t in (A, w_dn, idx, out))
        rd, wr, cp = [aa, aw, ai], [ao], []
        cbs = [self._cb(0, 2 * Kt, ttnn.bfloat16, 2048), self._cb(1, 2 * Kt * NN, ttnn.bfloat4_b, self.wtb),
               self._cb(2, NN, ttnn.bfloat16, 2048), self._cb(4, 1, ttnn.uint32, 64),
               self._cb(5, 1, ttnn.bfloat16, 2048)]
        prog = ttnn.ProgramDescriptor(kernels=[
            self._kernel("moe_dec_dn_reader.cpp", r_ct, rd, ttnn.ReaderConfigDescriptor()),
            self._kernel("moe_dec_dn_writer.cpp", w_ct, wr, ttnn.WriterConfigDescriptor()),
            self._kernel("moe_dec_dn_compute.cpp", [Kt, NN], cp, self.ck)], cbs=cbs)
        ttnn.generic_op([A, w_dn, idx, out], prog)
        return out

    def __call__(self, x, idx, wts, w_gu, w_dn, out_mem=_L1):
        """x [1,1,32,H] bf16 TILE interleaved (rows >= T ignored), idx [1,1,32,k] uint16 TILE (ttnn.topk), wts
        [1,1,32,k] bf16 TILE (routing weights) -> routed experts' output [1,1,32,H] bf16 TILE (rows >= T zero)."""
        A = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.Umax * 32, self.I]), ttnn.bfloat16,
                                           ttnn.TILE_LAYOUT, self.dev, self.a_mem)
        self.gate_up(x, idx, wts, w_gu, A)
        P = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.G * 32, self.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                           self.dev, out_mem)
        self.down(A, idx, w_dn, P)
        ttnn.deallocate(A)
        out = ttnn.slice(P, (0, 0, 0, 0), (1, 1, 32, self.H), memory_config=out_mem)
        for g in range(1, self.G):
            p = ttnn.slice(P, (0, 0, g * 32, 0), (1, 1, (g + 1) * 32, self.H), memory_config=out_mem)
            o2 = ttnn.add(out, p, memory_config=out_mem)
            ttnn.deallocate(out)
            ttnn.deallocate(p)
            out = o2
        ttnn.deallocate(P)
        return out
