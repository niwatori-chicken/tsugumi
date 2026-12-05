"""Unit test: GDNConvKernel (kernels/gdn_conv_*.cpp, the short conv of a T-row step in one op) vs torch, over several
steps with random accepted counts (conv history carried on device), and its time in a trace.
  python scripts/test_gdn_conv.py [T=4] [C=8192] [steps=6]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import sys
import time

import torch
import torch.nn.functional as F
import ttnn

from tsugumi.gdn_kernel import GDNConvKernel
from tsugumi.model import SpecShared

T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
C = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6
torch.manual_seed(0)
bf = lambda t: t.bfloat16().float()
dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
try:
    up = lambda t, mem=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                              device=dev, memory_config=mem)
    taps = torch.randn(C, 4) * 0.5
    TP = GDNConvKernel.make_taps(dev, taps)
    SH = up(torch.cat([SpecShared.shift_matrix(T, j) for j in range(4)], dim=-1), ttnn.DRAM_MEMORY_CONFIG)
    HM = up(torch.zeros(1, 1, 32, 64), ttnn.DRAM_MEMORY_CONFIG)
    NV, VD = 32, 4096  # gates: a/b logits at columns C+VD .. C+VD+2NV of y
    k = GDNConvKernel(dev, C, abt=(C + VD) // 32, nab=2 * NV // 32)
    dtb, Alog = torch.randn(NV) * 0.5, torch.rand(NV) * 2 - 1
    BI = GDNConvKernel.make_rows(dev, torch.cat([dtb, torch.zeros(NV)]), 2 * NV)
    CO = GDNConvKernel.make_rows(dev, torch.cat([-Alog.exp(), torch.zeros(NV)]), 2 * NV)
    Hc_h = torch.zeros(32, C)
    Hc_h[:3] = bf(torch.randn(3, C))
    Bp_h = torch.zeros(32, C)
    Bp_h[:T] = bf(torch.randn(T, C))
    HC, BP = up(Hc_h[None, None]), up(Bp_h[None, None])
    W = C + 4576  # y is wider (z, a, b columns follow)
    for step in range(steps):
        a = int(torch.randint(1, T + 1, (1,)))  # accepted rows of the previous step
        Mh = SpecShared.hist_matrix(a)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(Mh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), HM)
        y = torch.zeros(32, W)
        y[:T] = bf(torch.randn(T, W))
        Y = up(y[None, None])
        out, GE, BE = k(HM, SH, HC, BP, Y, TP, BI, CO)
        ab = y[:, C + VD:C + VD + 2 * NV]
        ge_r = torch.exp(F.softplus(ab[:T, :NV] + dtb) * -Alog.exp())
        be_r = torch.sigmoid(ab[:T, NV:])
        ge, be = ttnn.to_torch(GE).float()[0, 0, :T, :NV], ttnn.to_torch(BE).float()[0, 0, :T, NV:]
        gate_err = max((ge - ge_r).abs().max().item(), (be - be_r).abs().max().item())
        # reference
        Hn = Mh[0, 0] @ torch.cat([Hc_h, Bp_h])
        cat = torch.cat([Hn, y[:, :C]])
        conv = sum((SpecShared.shift_matrix(T, j)[0, 0] @ cat) * bf(taps[:, j])[None] for j in range(4))
        ref = F.silu(conv)
        Hc_h, Bp_h = Hn, y[:, :C].clone()
        got = ttnn.to_torch(out).float()[0, 0]
        hc, bp = ttnn.to_torch(HC).float()[0, 0], ttnn.to_torch(BP).float()[0, 0]
        pcc = torch.corrcoef(torch.stack([got[:T].flatten(), ref[:T].flatten()]))[0, 1].item()
        print(f"step {step} (a_prev {a}): conv pcc {pcc:.6f} maxerr {(got[:T] - ref[:T]).abs().max():.3e}  "
              f"Hc exact {bool((hc[:3] == Hc_h[:3]).all())}  Bp exact {bool((bp[:T] == Bp_h[:T]).all())}  "
              f"gates maxerr {gate_err:.2e}", flush=True)
        for t in (out, GE, BE):
            ttnn.deallocate(t)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(20):
        for t in k(HM, SH, HC, BP, Y, TP, BI, CO):
            ttnn.deallocate(t)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    print(f"conv kernel T={T} C={C}: {(time.perf_counter() - t0) / 20 * 1e6:.1f} us")
    ttnn.release_trace(dev, tid)
finally:
    ttnn.close_device(dev)
