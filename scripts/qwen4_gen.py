"""Qwen4-35B-A3B greedy generation with MTP drafts (tsugumi Generator, T=4: 1 + 3 drafts, traced) on a few prompts:
the text, decode tok/s and drafts accepted per step.

  TSUGUMI_NGRAM=0 python scripts/qwen4_gen.py [--max-new 256] [--T 4] [--prec gdn_in=bfp8,...]
(TSUGUMI_NGRAM=0: MTP drafts only, no prompt-lookup steps.)"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import argparse
import time

import ttnn

from tsugumi.generator import Generator
from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
PROMPTS = [
    "日本の四季について、それぞれの季節の特徴を説明してください。",
    "Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring.",
    "Explain how a hash table handles collisions.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--prec", default="gdn_in=bfp8,gdn_out=bfp8,attn_qkvg=bfp8,attn_o=bfp8")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL + "/tokenizer-compat")  # plain files (no custom code)
    over = dict(kv.split("=") for kv in a.prec.split(",")) if a.prec else {}
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        t0 = time.time()
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=4096,
                          log=lambda m: None)
        eng.init_spec(a.T, mtp=True)
        eng.init_prefill(32)
        eng.capture_all()
        print(f"engine up + traces in {time.time() - t0:.0f}s", flush=True)
        gen = Generator(eng)
        tot_t = tot_n = tot_s = tot_a = 0
        for p in PROMPTS:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            gen.reset()
            st = {}
            out, t1, tf = [], time.perf_counter(), None
            for t in gen.generate(list(ids), max_new=a.max_new, stats=st):
                if tf is None:
                    tf = time.perf_counter()
                out.append(t)
            dt = time.perf_counter() - tf
            n = len(out) - 1
            print(f"--- {p}\n{tok.decode(out)}\n[prompt {len(ids)} tok, prefill {st['t_prefill']:.2f}s, "
                  f"{n} tok after the first in {dt:.2f}s = {n / dt:.1f} tok/s, steps {st['steps']}, "
                  f"drafts accepted/step {st['accepted'] / max(st['steps'], 1):.2f}]", flush=True)
            tot_t += dt
            tot_n += n
            tot_s += st["steps"]
            tot_a += st["accepted"]
        print(f"all: {tot_n / tot_t:.1f} tok/s, drafts accepted/step {tot_a / tot_s:.2f}")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
