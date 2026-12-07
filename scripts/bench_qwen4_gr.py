"""One Qwen4 gated residual + inject (tsugumi/qwen4/hc.py) on real weights (layer L's mlp_hyper_connection), against
the CPU fp32 function of tsugumi/qwen4/ref.py, and its traced device time.

  python scripts/bench_qwen4_gr.py [L=5] [T=4] [--hc bfp8]
  TT_METAL_DEVICE_PROFILER=1 python -m tracy -r -p --no-capture-tool scripts/bench_qwen4_gr.py 5 4 --ops
      (one eager call; per-op device times in generated/profiler/.logs/cpp_device_perf_report.csv)
  --fused: the fused path (GatedResidual.fused: kernels/hc_pd, hc_mid2, hc_up): one call without and one with a
           pending injection, against the reference; timed: 81 calls with the injection.
Input h: the reference's residual after layer L-1 (/mnt/HDD/eval/qwen4_ref_384.pt, first T tokens of "code py")."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import torch
import ttnn

from tsugumi.model import LazySD
from tsugumi.qwen4.hc import GatedResidual, HCCtx, from_streams_host, to_streams_host
from tsugumi.qwen4.ref import Ref, Weights, sub

MODEL = "/mnt/HDD/qwen4-35b-a3b"
args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] != "--hc"]
L = int(args[0]) if args else 5
T = int(args[1]) if len(args) > 1 else 4
HCDT = sys.argv[sys.argv.index("--hc") + 1] if "--hc" in sys.argv else "bf16"


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    W = Weights(MODEL)
    R = Ref(W)
    ref = torch.load("/mnt/HDD/eval/qwen4_ref_384.pt")["code py"]
    h = ref["h"][L - 1][:T].float()
    p = f"model.language_model.layers.{L}.mlp_hyper_connection."
    w = sub(W(p), "")
    a_ref, inj_ref = R.gated_residual(h, w)
    o = torch.randn(T, 2048) * 0.05
    h2_ref = R.inject(h, o, inj_ref)
    a2_ref, _ = R.gated_residual(h2_ref, w)

    dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
    try:
        dt = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[HCDT]
        cx = HCCtx(dev, 2048, 4, W.cfg["rms_norm_eps"], dt)
        gr = GatedResidual(cx, LazySD(MODEL), p, f"/tmp/qwen4_gr_bench.L{L}.{HCDT}")
        bf = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                       memory_config=ttnn.L1_MEMORY_CONFIG)
        h_d = bf(to_streams_host(h.to(torch.bfloat16), 4))
        o_pad = torch.zeros(1, 1, 32, 2048)
        o_pad[0, 0, :T] = o
        o_d = bf(o_pad)

        if "--fused" in sys.argv:
            a1, inj4, h1 = gr.fused(h_d)
            a1_t = ttnn.to_torch(a1).reshape(32, -1)[:T]
            inj_t = ttnn.to_torch(inj4).float().reshape(4, 32, 32)[:, :T].transpose(0, 1)  # [T, HC, 32]
            print(f"fused, no pending injection: a rel err {rel(a1_t, a_ref):.5f}; injection weights rel err "
                  f"{rel(inj_t[..., 0], inj_ref):.5f}, columns equal: {bool((inj_t == inj_t[..., :1]).all())}")
            a2, _, h2 = gr.fused(h_d, (o_d, inj4))
            a2_t = ttnn.to_torch(a2).reshape(32, -1)[:T]
            h2_t = from_streams_host(ttnn.to_torch(h2), 4, T)
            print(f"fused, with the injection: h' rel err {rel(h2_t, h2_ref):.5f}, a rel err {rel(a2_t, a2_ref):.5f}")
            for t in (a1, a2, h2):
                ttnn.deallocate(t)

            def run():
                a, i4, h2 = gr.fused(h_d, (o_d, inj4))
                ttnn.deallocate(i4)
                return a, h2
        else:
          def run():
            a, inj = gr(h_d)
            h2 = GatedResidual.inject(cx, h_d, o_d, inj)
            ttnn.deallocate(inj)
            return a, h2

        if "--fused" not in sys.argv:
          a, h2 = run()
          a_t = ttnn.to_torch(a).reshape(32, -1)[:T]
          h2_t = from_streams_host(ttnn.to_torch(h2), 4, T)
          print(f"L{L} T={T} hc {HCDT}: a rel err {rel(a_t, a_ref):.5f}, h after inject rel err {rel(h2_t, h2_ref):.5f} "
                f"(h itself bf16-rounded: {rel(h.to(torch.bfloat16), h):.5f})")
          ttnn.deallocate(a)
          ttnn.deallocate(h2)
        if "--ops" in sys.argv:  # one eager call under the device profiler (no trace)
            ttnn.synchronize_device(dev)
            ttnn.ReadDeviceProfiler(dev)
            a, h2 = run()
            ttnn.synchronize_device(dev)
            ttnn.ReadDeviceProfiler(dev)
            return
        n = 81
        run()  # compile done; capture n
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        outs = []
        for _ in range(n):
            a, h2 = run()
            ttnn.deallocate(a)
            ttnn.deallocate(h2)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        for _ in range(2):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        dt_ = (time.perf_counter() - t0) / reps
        print(f"traced: {dt_ * 1e3:.2f} ms for {n} gated residuals + inject = {dt_ / n * 1e6:.1f} us each")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
