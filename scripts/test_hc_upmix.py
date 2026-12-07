"""kernels/hc_upmix_*.cpp (HCKernels.upmix: up projection fused into the mixing) against up matmul + hc_mix in the
fused gated residual (Qwen4LargePrefill._gr_f, TSUGUMI_QWEN4_PF_UPMIX 0 / 1) on real weights: PCC of a, time.
  python scripts/test_hc_upmix.py [T=2048] [JB ...]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import time

import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
JBS = sys.argv[2:] or ["4"]
dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
try:
    over = dict(gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8")
    eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b", Precision("bfp4", **over),
                      "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=T + 512, log=lambda *x: None, n_layers=2)
    eng.init_spec(4, mtp=True)
    eng.init_large_prefill(T)
    lp, HC, H = eng.large, 4, 2048
    g = torch.Generator().manual_seed(0)
    h4 = ttnn.from_torch(torch.randn(1, HC, T, H, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    o = ttnn.from_torch(torch.randn(1, 1, T, H, generator=g) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=dev)
    g1, g2 = eng.layers[0]["gr_attn"], eng.layers[0]["gr_mlp"]

    def run():
        a1, j1, hf = lp._gr_f(g1, h4, T, None)
        a2, j2, hf2 = lp._gr_f(g2, hf, T, (o, j1))
        for t in ((hf,) if hf is not h4 else ()) + (hf2, j1) + ((j2,) if j2 is not None else ()):
            ttnn.deallocate(t)
        return a1, a2

    res = {}
    for v in ["0"] + [f"1:{jb}" for jb in JBS]:
        os.environ["TSUGUMI_QWEN4_PF_UPMIX"] = v[0]
        if v != "0":
            os.environ["HC_UPMIX_JB"] = v[2:]
        for t in run():
            ttnn.deallocate(t)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            for t in run():
                ttnn.deallocate(t)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / 20
        res[v] = [ttnn.to_torch(t).float() for t in run()]
        msg = ""
        if v != "0":
            pc = [float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]) for a, b in zip(res["0"], res[v])]
            msg = f"  pcc vs old: gr_attn {pc[0]:.6f}, gr_mlp {pc[1]:.6f}"
        print(f"UPMIX={v}: GR {dt * 1e3:.3f} ms{msg}")
finally:
    ttnn.close_device(dev)
