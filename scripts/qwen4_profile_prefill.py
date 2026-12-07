"""Device time of one Qwen4 large-T prefill chunk by part (gated residual, GDN, attention, MoE, inject, PLE, MTP KV,
the tail after the last chunk), for picking what to fuse.

  TT_METAL_DEVICE_PROFILER=1 python -m tracy -r -p --no-capture-tool scripts/qwen4_profile_prefill.py [T=2048] [P0=0]
      [--layers 8]
  python scripts/qwen4_profile_step.py --summary [--part gr]     (same labels file and summary)
  python scripts/qwen4_profile_prefill.py [T] [P0] --wall [--layers N]   (wall time of the chunk, no profiler)
--layers: only the first N layers (default 8: the profiler's buffers overflow on ~40 layers). The profiled chunk runs
with a device synchronization and a 5 ms pause after each part (Qwen4LargePrefill.mark); P0 > 0: the context before
it is prefilled first (QSA selects past 2,051 tokens)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import json
import sys
import time

import ttnn
from tokenizers import Tokenizer

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
LABELS = "/tmp/qwen4_profile_labels.json"


def main():
    args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] != "--layers"]
    T = int(args[0]) if args else 2048
    P0 = int(args[1]) if len(args) > 1 else 0
    wall = "--wall" in sys.argv
    NL = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else (None if wall else 8)
    tok = Tokenizer.from_file(f"{MODEL}/tokenizer-compat/tokenizer.json")
    ids = tok.encode(open("/mnt/HDD/eval/ja_eval.txt").read() + open("/mnt/HDD/eval/en_eval.txt").read()).ids
    while len(ids) < P0 + T:
        ids = ids + ids
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        over = dict(gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8")
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=P0 + T + 512,
                          log=lambda m: None, n_layers=NL)
        eng.init_spec(4, mtp=True)
        eng.init_large_prefill(2048)
        lp = eng.large

        def chunk(mark=None):
            eng.reset_spec()
            if P0:
                lp.run(ids[:P0], start=0, with_mtp=True)
            ttnn.synchronize_device(dev)
            if mark is not None:
                ttnn.ReadDeviceProfiler(dev)
                time.sleep(0.005)
            lp.mark = mark
            t0 = time.perf_counter()
            lp.run(ids[P0:P0 + T], start=P0, with_mtp=True)
            ttnn.synchronize_device(dev)
            lp.mark = None
            if mark is not None:
                mark("tail")
            return time.perf_counter() - t0

        for _ in range(2):
            w = chunk()
        print(f"T={T} P0={P0} layers={NL or len(eng.layers)}: wall {w * 1e3:.1f} ms ({T / w:.0f} tok/s)", flush=True)
        if wall:
            return
        labels = []

        def mark(lab):
            ttnn.synchronize_device(dev)
            time.sleep(0.005)
            labels.append(lab)

        chunk(mark)
        ttnn.ReadDeviceProfiler(dev)
        json.dump(labels, open(LABELS, "w"))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
