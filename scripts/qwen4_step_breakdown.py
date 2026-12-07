"""Wall time of the parts of one Qwen4 generation step (traced, as bench_decode / the Generator run them):
the T=4 verify (run_spec: host inputs + trace + top-k readback), the MTP pass (mtp.run, 1 row and 3 rows), and the
host input preparation alone (set_inputs_spec without the trace).

  python scripts/qwen4_step_breakdown.py [P0=300] [--reps 30] [--prof] [--calls]
--calls: host time per upload call site.
--prof: cProfile of set_inputs_spec + mtp.run (host time by function)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys
import time

import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] != "--reps"]
P0 = int(args[0]) if args else 300
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 30
dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
try:
    eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b",
                      Precision("bfp4", gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8"),
                      "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=4096, log=lambda *a: None)
    eng.init_spec(4, mtp=True)
    eng.init_prefill(32)
    eng.capture_all()
    ids = list(range(1000, 1000 + P0))
    eng.reset_spec()
    eng.prefill(ids, with_mtp=True)
    p = P0

    def timeit(label, fn):
        fn()
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn()
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / REPS * 1e3
        print(f"{label:40s} {dt:6.2f} ms")
        return dt

    def trace_only():
        ttnn.execute_trace(dev, eng.spec_trace, cq_id=0, blocking=False)

    def trace_sync():
        ttnn.execute_trace(dev, eng.spec_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)

    v = timeit("verify: trace only (back to back)", trace_only)
    timeit("verify: trace + sync", trace_sync)
    timeit("verify: set_inputs_spec only", lambda: eng.set_inputs_spec([5, 6, 7, 8], p, 1))
    timeit("verify: run_spec (inputs + trace + top-k)", lambda: eng.run_spec([5, 6, 7, 8], p, 1))
    timeit("verify: topk_to_host only", lambda: eng.topk_to_host(eng.spec_out[1], eng.T))
    m1 = timeit("MTP: run, 1 row", lambda: eng.mtp.run([5], p + 1, [0]))
    m3 = timeit("MTP: run, 3 rows", lambda: eng.mtp.run([5, 6, 7], p + 1, [0, 1, 2]))
    tr = eng.mtp.traces.get(eng.key)

    def mtp_trace_only():
        ttnn.execute_trace(dev, tr[0], cq_id=0, blocking=False)

    timeit("MTP: trace only (back to back)", mtp_trace_only)
    if "--prof" in sys.argv:  # host time of the input preparation, by function
        import cProfile
        import pstats
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(REPS):
            eng.set_inputs_spec([5, 6, 7, 8], p, 1)
            eng.mtp.run([5], p + 1, [0])
        ttnn.synchronize_device(dev)
        pr.disable()
        pstats.Stats(pr).sort_stats(os.environ.get("PROF_SORT", "tottime")).print_stats(int(os.environ.get("PROF_N", "25")))
    if "--calls" in sys.argv:  # host time per ttnn upload call site (from_torch + copy_host_to_device_tensor)
        import collections
        import traceback
        acc = collections.defaultdict(lambda: [0, 0.0, 0])
        ft, cp = ttnn.from_torch, ttnn.copy_host_to_device_tensor

        def site():
            for fr in reversed(traceback.extract_stack()[:-2]):
                if "tsugumi/tsugumi" in fr.filename:
                    return f"{fr.filename.split('tsugumi/tsugumi/')[1]}:{fr.lineno}"
            return "?"

        def wrap(fn, kind):
            def w(*a, **k):
                t0 = time.perf_counter()
                r = fn(*a, **k)
                e = acc[(kind, site())]
                e[0] += 1
                e[1] += time.perf_counter() - t0
                if kind == "from_torch":
                    e[2] += a[0].numel() * a[0].element_size()
                return r
            return w

        ttnn.from_torch, ttnn.copy_host_to_device_tensor = wrap(ft, "from_torch"), wrap(cp, "copy")
        for _ in range(REPS):
            t0 = time.perf_counter()
            eng.set_inputs_spec([5, 6, 7, 8], p, 1)
            acc[("total", "set_inputs_spec")][1] += time.perf_counter() - t0
            acc[("total", "set_inputs_spec")][0] += 1
            t0 = time.perf_counter()
            eng.mtp.run([5], p + 1, [0])
            acc[("total", "mtp.run")][1] += time.perf_counter() - t0
            acc[("total", "mtp.run")][0] += 1
        ttnn.from_torch, ttnn.copy_host_to_device_tensor = ft, cp
        for (kind, where), (n, t, b) in sorted(acc.items(), key=lambda kv: -kv[1][1]):
            print(f"{kind:10s} {where:28s} {n / REPS:4.1f}/step {t / REPS * 1e3:6.3f} ms  {b / max(n, 1) / 1024:7.1f} KB")
    print(f"estimated step (verify + 3 MTP passes): {timeit('verify: run_spec', lambda: eng.run_spec([5, 6, 7, 8], p, 1)) + 3 * m1:.1f} ms")
finally:
    ttnn.close_device(dev)
