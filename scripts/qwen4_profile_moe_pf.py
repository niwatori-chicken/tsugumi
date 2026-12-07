"""One MoE layer of the Qwen4 large-T prefill (MoEDecode.prefill, layer 0, random h) alone: wall time per call, and
under the device profiler the device kernel time of every op of one call, the span of the call on the device and
the idle gaps in it (host work on the critical path: the top-k readback, the schedule, the launches).
  python scripts/qwen4_profile_moe_pf.py [T=2048]                         (wall time)
  TT_METAL_DEVICE_PROFILER=1 python -m tracy -r -p --no-capture-tool scripts/qwen4_profile_moe_pf.py [T] --prof
  python scripts/qwen4_profile_moe_pf.py --summary                        (after the profiled run)"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import csv
import os
import sys
import time

CSV = "generated/profiler/.logs/cpp_device_perf_report.csv"


def summary():
    rows = []
    with open(CSV) as f:
        for r in csv.DictReader(f):
            try:
                rows.append(dict(name=r["OP NAME"], dur=int(r["DEVICE KERNEL DURATION [ns]"]),
                                 start=int(r["DEVICE KERNEL START CYCLE"]), end=int(r["DEVICE KERNEL END CYCLE"])))
            except (ValueError, KeyError):
                pass
    rows.sort(key=lambda r: r["start"])
    clk = 1.35
    segs, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if (b["start"] - a["end"]) / clk > 4.5e6:
            segs.append(cur)
            cur = []
        cur.append(b)
    segs.append(cur)
    seg = segs[-1]  # the last call
    span = (seg[-1]["end"] - seg[0]["start"]) / clk / 1e3
    busy = sum(r["dur"] for r in seg) / 1e3
    print(f"{len(segs)} segments; last call: {len(seg)} ops, span {span:.0f} us, kernels {busy:.0f} us, "
          f"idle {span - busy:.0f} us")
    for a, b in zip([None] + seg[:-1], seg):
        gap = (b["start"] - a["end"]) / clk / 1e3 if a else 0.0
        print(f"  {'gap %6.0f us  ' % gap if gap > 20 else ' ' * 15}{b['name'][:40]:40s} {b['dur'] / 1e3:8.0f} us")


def main():
    if "--summary" in sys.argv:
        return summary()
    import torch
    import ttnn
    from tsugumi.model import Precision
    from tsugumi.qwen4.engine import Qwen4Engine
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    T = int(args[0]) if args else 2048
    prof = "--prof" in sys.argv
    dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
    try:
        over = dict(gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8")
        eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b", Precision("bfp4", **over),
                          "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=4096, log=lambda *x: None, n_layers=2)
        eng.init_spec(4, mtp=True)
        eng.init_large_prefill(2048)
        m = eng.layers[0]["mlp"]
        h = ttnn.from_torch(torch.randn(1, 1, T, m.H) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        for _ in range(3):
            ttnn.deallocate(m.prefill(h, eng.large))
        ttnn.synchronize_device(dev)
        n, t = 10, 0.0
        for _ in range(n):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            o = m.prefill(h, eng.large)
            ttnn.synchronize_device(dev)
            t += time.perf_counter() - t0
            ttnn.deallocate(o)
        print(f"T={T}: MoE layer wall {t / n * 1e3:.3f} ms (idle device to done)", flush=True)
        if os.environ.get("TSUGUMI_MOE_PF_PROF") == "2":  # host time per stage (no synchronization)
            m.pf_prof = {}
            for _ in range(n):
                ttnn.synchronize_device(dev)
                ttnn.deallocate(m.prefill(h, eng.large))
            ttnn.synchronize_device(dev)
            print("host per stage (ms):", {k: round(v / n * 1e3, 3) for k, v in m.pf_prof.items()})
        if prof:
            ttnn.ReadDeviceProfiler(dev)
            for _ in range(2):
                time.sleep(0.01)
                ttnn.deallocate(m.prefill(h, eng.large))
                ttnn.synchronize_device(dev)
            ttnn.ReadDeviceProfiler(dev)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
