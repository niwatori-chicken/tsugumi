"""Routed experts of a T-row decode step on bank-local expert weights (kernels/moe_bl*.{h,cpp}, doc/12
"experts-dram"): each working core streams from one DRAM bank only (M cores per bank), in long contiguous reads.

    gu, dn = to_bank_layout(dev, w_gu, w_dn, H, I, E)    # interleaved method-C stacks -> bank-local (on the device)
    me = MoEDecodeBL(dev, H, I, E, k, T)
    out = me(x, lg, gu, dn, shared=S)                     # as MoEDecodeExperts.__call__
    me = MoEDecodeBL(dev, H, I, E, k, T, shared_in=True)  # gu, dn with the shared expert as expert E
    out = me(x, lg, gu, dn)                               # routed + shared * sigmoid(lg[:, E]), no combine op

gate/up: unit (e, j) = gate and up column tile j of expert e (2 Kt tiles), dealt round robin to the banks; the M cores
of a bank share its units. down: bank b owns a fixed chunk of output columns for every expert; its M cores split the
chunk and keep their sums in dst over all slots, so the output needs no partial sums (combine adds the shared expert).
"""
import os

import torch
import ttnn

from .moe_dec import KDIR, MoEDecodeExperts

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG
WB = 576  # bfp4_b tile


def _cols(NB, Nt):
    base, rem = Nt // NB, Nt % NB
    c0 = [b * base + min(b, rem) for b in range(NB)]
    w = [base + (1 if b < rem else 0) for b in range(NB)]
    return c0, w, base + (1 if rem else 0)


def _bl_tensor(dev, tiles_per_bank):
    NB = dev.dram_grid_size().x
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NB - 1, 0))})
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                            ttnn.ShardSpec(grid, (32, 32 * tiles_per_bank), ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32 * tiles_per_bank * NB]), ttnn.bfloat4_b,
                                          ttnn.TILE_LAYOUT, dev, mem)


def _reorder(dev, src, dst, kind, Kt, N, items, it0=0, e0=0):
    NB = dev.dram_grid_size().x
    g = dev.compute_with_storage_grid_size()
    coords = [(x, y) for y in range(g.y) for x in range(g.x)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    ntile = 2 * Kt if kind == 0 else _cols(NB, N)[2] * Kt
    rt = [(xy, [src.buffer_address(), dst.buffer_address(), it0 + i, len(coords), items, e0])
          for i, xy in enumerate(coords)]
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "moe_bl_reorder.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[kind, Kt, N, NB, WB] + ttnn.TensorAccessorArgs(src).get_compile_time_args(),
                              runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
    cb = ttnn.CBDescriptor(total_size=ntile * WB, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat4_b, page_size=WB)])
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))


def to_bank_layout(dev, w_gu, w_dn, H, I, E, shared=None):
    """w_gu [1,1,E*H,2I], w_dn [1,1,E*I,H] bfp4 DRAM interleaved -> bank-local tensors (the sources are left alone).
    shared = (s_gu [1,1,H,2I], s_dn [1,1,I,H]): the shared expert (same I), appended as expert E (MoEDecodeBL
    shared_in: it runs as one more slot of every step, weighted by sigmoid of the shared gate logit)."""
    NB = dev.dram_grid_size().x
    Kg, NJ = H // 32, I // 32
    Et = E + (shared is not None)
    gu = _bl_tensor(dev, -(-Et * NJ // NB) * 2 * Kg)
    _reorder(dev, w_gu, gu, 0, Kg, NJ, E * NJ)
    Kd, Nd = I // 32, H // 32
    dn = _bl_tensor(dev, Et * _cols(NB, Nd)[2] * Kd)
    _reorder(dev, w_dn, dn, 1, Kd, Nd, E * NB)
    if shared is not None:
        _reorder(dev, shared[0], gu, 0, Kg, NJ, Et * NJ, it0=E * NJ, e0=E)
        _reorder(dev, shared[1], dn, 1, Kd, Nd, Et * NB, it0=E * NB, e0=E)
    return gu, dn


def bank_cores(dev, M):
    """M worker cores per DRAM bank: the cores of the bank's x band of the grid nearest its optimal worker (spreads the
    readers over the grid; scripts/bench_bank_read.py: ~434 GB/s with 2 per bank on P100A)."""
    NB = dev.dram_grid_size().x
    g = dev.compute_with_storage_grid_size()
    opt = [(c.x, c.y) for c in dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    out = []
    for b, (ox, oy) in enumerate(opt):
        band = [(x, y) for y in range(g.y) for x in range(g.x) if (x * NB) // g.x == b]
        band.sort(key=lambda c: (abs(c[0] - ox) + abs(c[1] - oy), c))
        assert len(band) >= M
        out.append(band[:M])
    return out


class MoEDecodeBL(MoEDecodeExperts):
    def __init__(self, dev, H, I, E, k, T, M=int(os.environ.get("MOEBL_M", "2")), blk=32, maxf=2, shared_in=False):
        super().__init__(dev, H, I, E, k, T)
        # shared_in: the shared expert is expert E of the weights and one more slot of every step (gate/up reader:
        # weight sigmoid(logit column E) per row); needs the top k in the kernel
        self.shared_in = shared_in
        assert not shared_in or self.route_in
        if shared_in:
            self.Umax += 1
            self.a_mem = _L1 if self.Umax * 32 * I * 2 <= 2 << 20 else _DRAM
        self.NB = dev.dram_grid_size().x
        self.M, self.blk, self.maxf = M, blk, maxf
        self.G = 1  # down: no partial sums
        roles = [0] * self.nc
        for b, cs in enumerate(bank_cores(dev, M)):
            for m, (x, y) in enumerate(cs):
                roles[y * self.gx + x] = 1 + b * M + m
        self.roles = ",".join(map(str, roles))
        nocxy = []  # NoC coordinates of the working cores, by role
        for cs in bank_cores(dev, M):
            for (x, y) in cs:
                c = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                nocxy += [c.x, c.y]
        self.role_noc = ",".join(map(str, nocxy))
        c0, w, self.wmax = _cols(self.NB, H // 32)
        self.nn_max = max(-(-wb // M) for wb in w)
        assert self.nn_max <= 8
        self.dck = ttnn.ComputeConfigDescriptor()
        self.dck.math_fidelity = ttnn.MathFidelity.LoFi
        self.dck.fp32_dest_acc_en = True
        self.dck.math_approx_mode = False
        self.dck.dst_full_sync_en = self.nn_max > 4
        # T <= 8: x and A as [TT, 32] tiles, tiny-tile matmuls (custom_mm_block)
        self.TT = next((t for t in (1, 2, 4, 8) if t >= T), 0) if os.environ.get("MOEBL_TINY", "1") == "1" else 0

    def _tcb(self, i, n):
        """bf16 CB of n [TT, 32] tiles (32x32 when TT = 0)"""
        if not self.TT:
            return self._cb(i, n, ttnn.bfloat16, 2048)
        ps = self.TT * 64
        return ttnn.CBDescriptor(total_size=n * ps, core_ranges=self.cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=ps,
                                    tile=ttnn.TileDescriptor(self.TT, 32, False))])

    def _dfs(self, extra=()):
        return (("ROLES_INIT", self.roles),) + tuple(extra)

    def gate_up(self, x, lg, w_gu, A, wts=None):
        Kt, NJ = self.H // 32, self.I // 32
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        nbuf = 2 * (2 * Kt) // self.blk
        r_ct = [Kt, NJ, self.T, self.k, self.E, self.NB, self.M, WB, self.blk, nbuf, self.maxf, self.TT] + acc(x) + acc(lg) + acc(self.route)
        w_ct = [NJ, self.NB, self.M, self.TT * 64 if self.TT else 2048] + acc(A)
        rd = [x.buffer_address(), w_gu.buffer_address(), lg.buffer_address(), self.route.buffer_address()]
        ins = [x, w_gu, lg, self.route, A]
        if wts is not None:
            r_ct += acc(wts)
            rd.append(wts.buffer_address())
            ins.insert(3, wts)
        cbs = [self._tcb(0, Kt), self._cb(1, nbuf * self.blk, ttnn.bfloat4_b, WB),
               self._tcb(2, 2), self._cb(3, 2, ttnn.bfloat16, 2048),
               self._cb(4, 1, ttnn.uint32, 64), self._cb(5, self.E // 32 + self.shared_in, ttnn.bfloat16, 2048),
               self._cb(6, 1, ttnn.bfloat16, 2048), self._cb(7, 1, ttnn.bfloat16, 2048)]
        dfs = self._dfs((("ROUTE_IN", "1" if wts is None else "0"), ("ROLE_NOC", self.role_noc),
                         ("SHARED_IN", "1" if self.shared_in else "0"),
                         ("MOEBL_NOREAD", os.environ.get("MOEBL_NOREAD", "0"))))
        prog = ttnn.ProgramDescriptor(kernels=[
            self._kernel("moe_bl_gu_reader.cpp", r_ct, rd, ttnn.ReaderConfigDescriptor(), dfs),
            self._kernel("moe_bl_gu_writer.cpp", w_ct, [A.buffer_address()], ttnn.WriterConfigDescriptor(), dfs),
            self._kernel("moe_bl_gu_compute.cpp", [Kt, self.TT, int(os.environ.get("MOEBL_DBG_C", "0"))], [], self.ck)],
            cbs=cbs, semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=self.cores, initial_value=0)])
        ttnn.generic_op(ins, prog)
        return A

    def down(self, A, w_dn, out):
        Kt, Nt = self.I // 32, self.H // 32
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        nbuf = 2 * self.nn_max
        r_ct = [Kt, Nt, self.T, self.NB, self.M, WB, nbuf, min(self.maxf + 1, nbuf - 1), self.TT] + acc(A) + acc(self.route)
        cbs = [self._tcb(0, 2 * Kt), self._cb(1, nbuf * Kt, ttnn.bfloat4_b, WB),
               self._tcb(2, self.nn_max), self._cb(4, 1, ttnn.uint32, 64),
               self._cb(5, 1, ttnn.bfloat16, 2048)]
        dfs = self._dfs()
        prog = ttnn.ProgramDescriptor(kernels=[
            self._kernel("moe_bl_dn_reader.cpp", r_ct, [A.buffer_address(), w_dn.buffer_address(),
                                                        self.route.buffer_address()], ttnn.ReaderConfigDescriptor(), dfs),
            self._kernel("moe_bl_dn_writer.cpp", [Nt, self.NB, self.M, self.TT] + acc(out), [out.buffer_address()],
                         ttnn.WriterConfigDescriptor(), dfs),
            self._kernel("moe_bl_dn_compute.cpp", [Kt, self.TT], [], self.dck, dfs)], cbs=cbs)
        ttnn.generic_op([A, w_dn, self.route, out], prog)
        return out
