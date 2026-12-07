"""Ops that compile a program for the first time after the trace capture (a buffer such an op allocates can be
overwritten by a later trace replay: hangs). Builds the engine as test_reuse.py --qwen4 / the server, then runs
prompts and prints each new program's op and the tsugumi frame that issued it.

  python scripts/find_post_capture_ops.py [t_max] [prompt tokens ...]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import traceback

import ttnn
import ttnn.decorators as D
from transformers import AutoTokenizer

from tsugumi.generator import Generator
from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

Q4 = "/mnt/HDD/qwen4-35b-a3b"
t_max = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
lens = [int(x) for x in sys.argv[2:]] or [3358]
tok = AutoTokenizer.from_pretrained(Q4 + "/tokenizer-compat")
doc = open("/mnt/HDD/eval/ja_wiki.txt").read()
dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
try:
    eng = Qwen4Engine(dev, Q4, Precision("bfp4", gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8"),
                      "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=max(lens) + 1024, log=lambda *a: None)
    eng.init_spec(4, mtp=True); eng.init_prefill(32); eng.init_large_prefill(t_max); eng.capture_all()
    gen = Generator(eng)
    orig = D.FastOperation.__call__
    seen = {}

    def call(self, *a, **k):
        n0 = dev.num_program_cache_entries()
        r = orig(self, *a, **k)
        n1 = dev.num_program_cache_entries()
        if n1 > n0:
            fr = [f for f in traceback.extract_stack()[:-1] if "/tsugumi/tsugumi/" in f.filename]
            where = " <- ".join(f"{f.filename.split('/tsugumi/tsugumi/')[1]}:{f.lineno}" for f in fr[::-1][:3])
            key = (self.python_fully_qualified_name, where)
            seen[key] = seen.get(key, 0) + n1 - n0
        return r
    D.FastOperation.__call__ = call
    all_ids = tok(doc)["input_ids"]
    for n in lens:
        ids = all_ids[:n]
        gen.reset()
        for _ in gen.generate(ids, max_new=8):
            pass
        print(f"prompt {n}: {sum(seen.values())} new programs so far", flush=True)
    for (op, where), c in sorted(seen.items(), key=lambda x: -x[1]):
        print(f"  {c:3d}  {op:45s} {where}")
finally:
    ttnn.close_device(dev)
