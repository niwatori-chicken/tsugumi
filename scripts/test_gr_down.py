"""HCKernels.down (kernels/gr_down_*.cpp, the large-T gated residual down projection) vs ttnn's batched matmul and
torch: D [1,HC,T,N] fp32 = A_s @ W_s. W bfp8 like the model's wd4. python scripts/test_gr_down.py [T ...]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import torch
import ttnn
from tsugumi.qwen4.hc import HCKernels

HC, H, N = 4, 2048, 288


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()


def timed(dev, f, reps=20):
    """Device time: 10 calls captured in a trace, replayed."""
    f()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(10):
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    ttnn.release_trace(dev, tid)
    return (time.perf_counter() - t0) / reps / 10 * 1e3


dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
try:
    k = HCKernels(dev)
    ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                fp32_dest_acc_en=True, packer_l1_acc=False)
    for T in [int(a) for a in sys.argv[1:]] or [2048, 256, 64]:
        torch.manual_seed(0)
        a = torch.randn(1, HC, T, H).bfloat16()
        w = (torch.randn(1, HC, H, N) / 45)
        ad = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        wd = ttnn.from_torch(w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        wq = ttnn.to_torch(wd).float()
        ref = a.float() @ wq
        got = ttnn.to_torch(k.down(ad, wd)).float()
        tt = ttnn.to_torch(ttnn.matmul(ad, wd, dtype=ttnn.float32, compute_kernel_config=ck)).float()
        t_k = timed(dev, lambda: k.down(ad, wd))
        t_m = timed(dev, lambda: ttnn.matmul(ad, wd, dtype=ttnn.float32, compute_kernel_config=ck))
        print(f"T={T}: kernel pcc {pcc(got, ref):.6f} maxerr {(got - ref).abs().max():.4f} | ttnn pcc "
              f"{pcc(tt, ref):.6f} maxerr {(tt - ref).abs().max():.4f} | kernel vs ttnn maxdiff "
              f"{(got - tt).abs().max():.4f} | {t_k:.3f} ms vs ttnn {t_m:.3f} ms", flush=True)
finally:
    ttnn.close_device(dev)
