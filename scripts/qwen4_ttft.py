"""Qwen4 time to first token through the server's path (Generator: snapshot before the last <|im_start|>, large-T
prefill for 64+ tokens, T-row modes below): per prompt the prefill time split into the engine calls.

  python scripts/qwen4_ttft.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import time

import ttnn
from transformers import AutoTokenizer

from tsugumi.generator import Generator
from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
PROMPTS = ["日本の首都はどこですか？一文で答えてください。",
           "次の文章を要約してください。" + "東京は日本の首都で、政治・経済・文化の中心地です。" * 6,
           "Write a Python function that parses an ISO 8601 date string and returns a datetime. " * 8]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL + "/tokenizer-compat")
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8"),
                          f"{CACHE}/bfp4", max_seq=16384, log=lambda m: None)
        eng.init_spec(4, mtp=True, verify_T=8)
        eng.init_prefill(32)
        eng.init_verify(8)
        eng.init_large_prefill(2048)
        eng.capture_all()
        gen = Generator(eng)
        calls = []

        def wrap(obj, name, label):
            f = getattr(obj, name)

            def g(*a, **k):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                r = f(*a, **k)
                ttnn.synchronize_device(dev)
                n = len(a[0]) if a and isinstance(a[0], list) else 0
                calls.append((label, n, time.perf_counter() - t0))
                return r
            setattr(obj, name, g)
        wrap(eng, "run_spec", "T-row step")
        wrap(eng.mtp, "run", "  MTP")
        wrap(eng.large, "run", "large")
        wrap(eng.large, "save_state", "snapshot")
        for rep in range(2):
            for p in PROMPTS:
                ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                              enable_thinking=False, tokenize=True)
                ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
                gen.reset()
                calls.clear()
                st = {}
                t0 = time.perf_counter()
                for _ in gen.generate(ids, max_new=1, stats=st):
                    break
                tt = time.perf_counter() - t0
                if rep == 0:
                    continue
                if os.environ.get("TTFT_PROF") and p is PROMPTS[int(os.environ["TTFT_PROF"])]:
                    import cProfile, pstats
                    gen.reset()
                    pr = cProfile.Profile()
                    pr.enable()
                    for _ in gen.generate(ids, max_new=1, stats={}):
                        break
                    pr.disable()
                    pstats.Stats(pr).sort_stats("cumulative").print_stats(int(os.environ.get("TTFT_N", "35")))
                agg = {}
                for lab, n, dt in calls:
                    a = agg.setdefault(lab, [0, 0, 0.0])
                    a[0] += 1
                    a[1] += n
                    a[2] += dt
                print(f"prompt {len(ids)} tok: first token {tt * 1e3:.0f} ms (t_prefill {st['t_prefill'] * 1e3:.0f})  " +
                      ", ".join(f"{lab.strip()} {c}x/{n}tok {dt * 1e3:.0f} ms" for lab, (c, n, dt) in agg.items()),
                      flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
