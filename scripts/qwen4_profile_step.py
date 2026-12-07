"""Device time of one Qwen4 T-row step by part (gated residual, GDN, attention, MoE, inject, PLE, lm_head).

  TT_METAL_DEVICE_PROFILER=1 python -m tracy -r -p --no-capture-tool scripts/qwen4_profile_step.py [T=4] [P0=300]
      [--layers 8] [--prec gdn_in=bfp8,...]
  python scripts/qwen4_profile_step.py --summary [CSV=generated/profiler/.logs/cpp_device_perf_report.csv] [--part moe]
--layers: only the first N layers (default 8: the device profiler's buffers overflow on a full step of ~2,500 ops).
The profiled step runs eagerly with a device synchronization and a 5 ms pause after each part
(Qwen4Engine.forward_spec(mark=...)); the summary splits the ops at those gaps and adds the device kernel time per
part (the gaps between ops inside a part are not counted; the traced step adds them)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import collections
import csv
import json
import os
import sys
import time

LABELS = "/tmp/qwen4_profile_labels.json"


def summary():
    args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] != "--part"]
    path = args[0] if args else "generated/profiler/.logs/cpp_device_perf_report.csv"
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                if not r["OP NAME"]:  # trace replays (the timed runs after the profiled step)
                    continue
                rows.append(dict(name=r["OP NAME"], dur=int(r["DEVICE KERNEL DURATION [ns]"]),
                                 start=int(r["DEVICE KERNEL START CYCLE"]), end=int(r["DEVICE KERNEL END CYCLE"])))
            except (ValueError, KeyError):
                pass
    rows.sort(key=lambda r: r["start"])
    clk = 1.35  # cycles per ns (AICLK 1350 MHz)
    segs, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if (b["start"] - a["end"]) / clk > 4.5e6:  # the marks pause 5 ms; host work inside a part (MoE schedule) < 4.5
            segs.append(cur)
            cur = []
        cur.append(b)
    segs.append(cur)
    labels = json.load(open(LABELS))
    segs = segs[-len(labels):]
    assert len(segs) == len(labels), (len(segs), len(labels))
    tot, ops, names = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for lab, sg in zip(labels, segs):
        for r in sg:
            tot[lab] += r["dur"] / 1e3
            ops[lab] += 1
            names[lab][r["name"]] += r["dur"] / 1e3
    allt = sum(tot.values())
    print(f"{'part':8s} {'us':>8s} {'share':>6s} {'ops':>5s}  top ops (us)")
    for lab, t in tot.most_common():
        top = ", ".join(f"{n} {v:.0f}" for n, v in names[lab].most_common(4))
        print(f"{lab:8s} {t:8.0f} {t / allt:6.1%} {ops[lab]:5d}  {top}")
    print(f"total device kernel time {allt / 1e3:.2f} ms, {sum(ops.values())} ops")
    if "--part" in sys.argv:  # the ops of every occurrence of one part, in order (e.g. --part moe)
        want = sys.argv[sys.argv.index("--part") + 1]
        for i, (lab, sg) in enumerate(zip(labels, segs)):
            if lab == want:
                print(f"-- {lab} #{i}: " + ", ".join(f"{r['name']} {r['dur'] / 1e3:.1f}" for r in sg))


def main():
    import ttnn
    from tsugumi.model import Precision
    from tsugumi.qwen4.engine import Qwen4Engine
    args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] not in ("--prec", "--layers")]
    NL = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else 8
    T = int(args[0]) if args else 4
    P0 = int(args[1]) if len(args) > 1 else 300
    over = dict(kv.split("=") for kv in sys.argv[sys.argv.index("--prec") + 1].split(",")) \
        if "--prec" in sys.argv else {}
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b", Precision("bfp4", **over),
                          "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=4096, log=lambda *a: None, n_layers=NL)
        eng.init_spec(T)
        eng.reset_spec()
        toks = list(range(1000, 1000 + P0 + T))
        eng.toks = toks[:P0]
        for _ in range(2):  # compile
            eng.set_inputs_spec(toks[P0:], P0, 1)
            eng.forward_spec()
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        labels = []

        def mark(lab):
            ttnn.synchronize_device(dev)
            time.sleep(0.005)
            labels.append(lab)

        eng.set_inputs_spec(toks[P0:], P0, 1)
        ttnn.synchronize_device(dev)
        time.sleep(0.005)
        eng.forward_spec(mark=mark)
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        json.dump(labels, open(LABELS, "w"))
        # traced time of the same step
        eng.capture_spec()
        for _ in range(3):
            eng.run_spec(toks[P0:], P0, 1)
        n = 20
        t0 = time.perf_counter()
        for _ in range(n):
            eng.set_inputs_spec(toks[P0:], P0, 1)
            ttnn.execute_trace(dev, eng.spec_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        print(f"traced step (with host inputs, no readback): {(time.perf_counter() - t0) / n * 1e3:.2f} ms")
        t0 = time.perf_counter()
        for _ in range(n):
            eng.set_inputs_spec(toks[P0:], P0, 1)
        print(f"host inputs only: {(time.perf_counter() - t0) / n * 1e3:.2f} ms")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else main()
