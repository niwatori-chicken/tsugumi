"""Qwen4-35B-A3B 干し草山テスト (needle in a haystack) with QSA (doc/14, step 4-4).

The haystack is tt-metal C++ headers (shuffled, as scripts/longctx.py); one needle line (a vault password, a different
one per run) goes in at a line boundary at the given depth of the text; the question asks for the password. Greedy
generation through the server's path (Generator: large-T prefill, MTP drafts, traced decode).

  python scripts/qwen4_haystack.py [--lens 32768,131072,245760] [--depths 0.1,0.5,0.9] [--max-new 24]
                                   [--max-seq auto] [--large 2048]
QWEN4_QSA=0: dense attention (comparison). Prints per run: prompt tokens, prefill time, the answer and whether it holds
the password, decode tok/s."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import argparse
import glob
import os
import random
import time

os.environ.setdefault("SNAPSHOT", "0")  # no state snapshot at the last <|im_start|> (one-shot prompts)
import ttnn
from transformers import AutoTokenizer

from tsugumi.generator import Generator
from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
TT = os.environ.get("TT_METAL_HOME") or os.path.expanduser("~/tt-metal")
QUESTION = ("\n\nAbove is a large code dump. Somewhere in it is a comment with the secret password for the vault. "
            "What is the password? Answer with the password only.")
COLORS = ["blue", "amber", "crimson", "jade", "violet", "silver", "olive", "coral", "indigo"]
BIRDS = ["heron", "finch", "osprey", "plover", "wren", "kestrel", "egret", "magpie", "swift"]


def haystack(tok, n_max):
    """Shuffled headers and their token counts, up to n_max tokens."""
    files = sorted(glob.glob(f"{TT}/ttnn/cpp/ttnn/operations/**/*.hpp", recursive=True))
    random.Random(0).shuffle(files)
    texts, counts, n = [], [], 0
    for f in files:
        s = open(f, errors="ignore").read()
        c = len(tok.encode(s, add_special_tokens=False))
        texts.append(s)
        counts.append(c)
        n += c
        if n > n_max:
            break
    assert n > n_max, f"not enough headers under {TT}: {n} tokens"
    return texts, counts


def prompt(tok, texts, counts, L, depth, rng):
    """Chat prompt ids of about L tokens with the needle at the given depth; returns (ids, password)."""
    budget = L - 120  # question + template + needle
    buf, n = [], 0
    for s, c in zip(texts, counts):
        if n + c > budget:
            break
        buf.append(s)
        n += c
    text = "".join(buf)
    pw = f"{rng.choice(COLORS)}-{rng.choice(BIRDS)}-{rng.randrange(1000, 10000)}"
    cut = text.rfind("\n", 0, int(len(text) * depth)) + 1
    text = text[:cut] + f"// NOTE: the secret password for the vault is '{pw}'.\n" + text[cut:]
    ids = tok.apply_chat_template([{"role": "user", "content": text + QUESTION}], add_generation_prompt=True,
                                  enable_thinking=False, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids), pw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="32768,131072,245760")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--max-seq", type=int, default=0)
    ap.add_argument("--large", type=int, default=2048)
    a = ap.parse_args()
    lens = [int(x) for x in a.lens.split(",")]
    depths = [float(x) for x in a.depths.split(",")]
    tok = AutoTokenizer.from_pretrained(MODEL + "/tokenizer-compat")
    texts, counts = haystack(tok, max(lens))
    max_seq = a.max_seq or (max(lens) + a.max_new + 2048 + 4095) // 4096 * 4096
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        t0 = time.time()
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8",
                                                attn_o="bfp8"), f"{CACHE}/bfp4", max_seq=max_seq, log=lambda m: None)
        eng.init_spec(4, mtp=True)
        eng.init_prefill(32)
        eng.init_large_prefill(a.large)
        eng.capture_all()
        print(f"engine up in {time.time() - t0:.0f}s (max_seq {max_seq}, QWEN4_QSA={os.environ.get('QWEN4_QSA', '1')})",
              flush=True)
        gen = Generator(eng)
        ok_all = []
        for L in lens:
            for d in depths:
                ids, pw = prompt(tok, texts, counts, L, d, random.Random(L * 100 + int(d * 100)))
                st, out, tf = {}, [], None
                t1 = time.perf_counter()
                for t in gen.generate(ids, max_new=a.max_new, stats=st):
                    if tf is None:
                        tf = time.perf_counter()
                    out.append(t)
                t2 = time.perf_counter()
                ans = tok.decode(out, skip_special_tokens=True).strip()
                ok = pw in ans
                ok_all.append(ok)
                n = len(out) - 1
                print(f"[{len(ids):6d} tok, depth {d:.2f}] {'OK ' if ok else 'NG '} want {pw!r} got {ans!r}  "
                      f"prefill {st['prefilled']} tok (reused {st['reused']}) {tf - t1:.1f}s = "
                      f"{st['prefilled'] / (tf - t1):.0f} tok/s, decode {n} tok {n / max(t2 - tf, 1e-9):.1f} tok/s, "
                      f"steps {st['steps']}", flush=True)
        print(f"all: {sum(ok_all)}/{len(ok_all)} correct", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
