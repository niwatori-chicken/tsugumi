"""A/B of the Qwen4 large-T prefill under two settings of one environment variable: prefill the same N tokens (ja
eval text) with VAR=A and VAR=B in one process and compare the next-token top-64 (values PCC, id overlap) and the
next token. For changes that should keep the numbers (layout / fusion).
  python scripts/qwen4_prefill_ab.py VAR A B [N=6144 ...]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys

import torch
import ttnn
from tokenizers import Tokenizer

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"


def main():
    var, A, B = sys.argv[1:4]
    Ns = [int(a) for a in sys.argv[4:]] or [6144]
    tok = Tokenizer.from_file(f"{MODEL}/tokenizer-compat/tokenizer.json")
    ids = tok.encode(open("/mnt/HDD/eval/ja_eval.txt").read() + open("/mnt/HDD/eval/en_eval.txt").read()).ids
    while len(ids) < max(Ns):
        ids = ids + ids
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        over = dict(gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8")
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=max(Ns) + 512,
                          log=lambda m: None)
        eng.init_spec(4, mtp=True)
        eng.init_large_prefill(2048)
        for N in Ns:
            res = {}
            for v in (A, B):
                os.environ[var] = v
                eng.reset_spec()
                nxt, _, draft = eng.large.run(ids[:N], start=0, with_mtp=True)
                val, idx = eng.last_topk
                res[v] = (nxt, draft, val[0].float(), idx[0].long())
            (n0, d0, v0, i0), (n1, d1, v1, i1) = res[A], res[B]
            ov = len(set(i0.tolist()) & set(i1.tolist())) / len(i0)
            pc = float(torch.corrcoef(torch.stack([v0, v1]))[0, 1])
            print(f"N={N}: next {n0} / {n1} ({'same' if n0 == n1 else 'DIFF'}), draft {d0} / {d1}, top-64 overlap "
                  f"{ov:.3f}, value PCC {pc:.5f}, max |dv| {float((v0 - v1).abs().max()):.3f}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
