"""Qwen4 large-T prefill speed: prompts of N tokens (Japanese eval text, repeated) through eng.prefill (the large-T
path, chunks of 2048), tok/s and the host time spent on the n-gram rows.

  python scripts/qwen4_prefill_bench.py [N ...]   (default 512 2048 4096 8192)
QSA: the indexer selects the blocks past 2,051 tokens (QWEN4_QSA=0: dense attention, doc/14)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import ttnn
from tokenizers import Tokenizer

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"


def main():
    Ns = [int(a) for a in sys.argv[1:]] or [512, 2048, 4096, 8192]
    tok = Tokenizer.from_file(f"{MODEL}/tokenizer-compat/tokenizer.json")
    text = open("/mnt/HDD/eval/ja_eval.txt").read() + open("/mnt/HDD/eval/en_eval.txt").read()
    ids = tok.encode(text).ids
    while len(ids) < max(Ns):
        ids = ids + ids
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        over = dict(gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8")
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=max(Ns) + 512,
                          log=lambda m: None)
        eng.init_spec(4, mtp=True)
        eng.init_prefill(32)
        eng.init_large_prefill(2048)
        eng.capture_all()
        for N in Ns:
            for rep in range(2):
                eng.reset_spec()
                t0 = time.perf_counter()
                eng.prefill(ids[:N], start=0, with_mtp=True)
                ttnn.synchronize_device(dev)
                dt = time.perf_counter() - t0
            print(f"N={N}: {dt:.2f}s = {N / dt:.0f} tok/s (n-gram rows {eng.large.timing.get('ngram', 0):.2f}s)",
                  flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
