"""Qwen4 large-T prefill (tsugumi/qwen4/prefill.py) against the CPU reference (scripts/qwen4_ref.py), teacher-forced:
prefill the first P tokens of each reference text with the large-T path, then run the rest in the T=4 verify mode
(traced) and compare its argmax with the CPU's. This checks the prefill and its hand-off (GDN / PLE / KV / MTP KV /
n-gram history). Also: the MTP draft of every T=4 row (hidden of row t, token t+1) against the CPU MTP's.

  python scripts/qwen4_prefill_check.py [--tmax 128] [--P 320] [--start 64]
--tmax: chunk size of the large prefill (small: several chunks); --start: the first START tokens go through the
32-row mode first (the large prefill then starts after a T-row step)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import argparse
import time

import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
REF = "/mnt/HDD/eval/qwen4_ref_384.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=int, default=128)
    ap.add_argument("--P", type=int, default=320)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--prec", default="gdn_in=bfp8,gdn_out=bfp8,attn_qkvg=bfp8,attn_o=bfp8")
    a = ap.parse_args()
    ref = torch.load(REF)
    mref = torch.load(REF.replace("qwen4_ref_", "qwen4_mtp_ref_"))
    over = dict(kv.split("=") for kv in a.prec.split(",")) if a.prec else {}
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        t0 = time.time()
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=4096, log=lambda m: None)
        eng.init_spec(4, mtp=True)
        eng.init_prefill(32)
        eng.init_large_prefill(a.tmax)
        eng.capture_all()
        print(f"engine up + warmup + traces in {time.time() - t0:.0f}s", flush=True)
        for name, r in ref.items():
            ids = r["ids"].tolist()
            N = len(ids)
            eng.reset_spec()
            if a.start:
                eng.prefill_spec(ids[:a.start], start=0)
            t1 = time.perf_counter()
            nxt, pos, draft = eng.large.run(ids[a.start:a.P], start=a.start, with_mtp=True)
            dt = time.perf_counter() - t1
            ok0 = nxt == int(r["argmax"][a.P - 1])
            d0 = draft == int(mref[name][0][a.P - 1]) if a.P - 1 < len(mref[name][0]) else None
            got, mtp, pos, a_prev = [], [], a.P, 0
            while pos < N:
                toks = ids[pos:pos + 4]
                out = eng.run_spec(toks, pos, a_prev)
                got += out[:len(toks)]
                nx = ids[pos + 1:pos + len(toks) + 1]
                mtp += eng.mtp.run(nx, pos + 1, list(range(len(nx))))[:len(nx)]
                pos += len(toks)
                a_prev = len(toks)
            g = torch.tensor(got)
            mt = torch.tensor(mtp)
            cm = mref[name][0][a.P:a.P + len(mt)]
            print(f"{name}: large prefill of {a.P - a.start} tokens (start {a.start}, chunks <= {a.tmax}) {dt:.2f}s "
                  f"({eng.large.timing.get('ngram', 0):.2f}s n-gram rows); next token == CPU: {ok0}, MTP draft == CPU "
                  f"MTP: {d0}; then T=4 rows {len(g)}: argmax == CPU {(g == r['argmax'][a.P:]).float().mean():.1%}, "
                  f"MTP draft == CPU MTP {(mt == cm).float().mean():.1%}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
