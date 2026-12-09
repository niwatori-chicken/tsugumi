"""Long-context prefill speed (and the 干し草山テスト answer) through a running server's /v1/chat/completions.
The prompt is qwen4_haystack.py's (shuffled tt-metal headers, a password at a depth); greedy, thinking off.

  python scripts/qwen4_longctx_api.py [--url http://127.0.0.1:8010] [--lens 32768,131072,245760,261000]
                                      [--depths 0.1,0.9]
Prints per run: prompt tokens, prefill seconds (the server's t_prefill), tok/s, and whether the answer is right.
Each length's first run includes JIT compiles of the shapes that grow with the context."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import argparse
import json
import random
import time
import urllib.request

from transformers import AutoTokenizer

from scripts.qwen4_haystack import QUESTION, MODEL, haystack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--lens", default="32768,131072,245760,261000")
    ap.add_argument("--depths", default="0.1,0.9")
    a = ap.parse_args()
    lens = [int(x) for x in a.lens.split(",")]
    tok = AutoTokenizer.from_pretrained(MODEL + "/tokenizer-compat")
    texts, counts = haystack(tok, max(lens))
    rng = random.Random(1)
    from scripts.qwen4_haystack import COLORS, BIRDS
    for L in lens:
        for d in (float(x) for x in a.depths.split(",")):
            budget, buf, n = L - 120, [], 0
            for s, c in zip(texts, counts):
                if n + c > budget:
                    break
                buf.append(s)
                n += c
            text = "".join(buf)
            pw = f"{rng.choice(COLORS)}-{rng.choice(BIRDS)}-{rng.randrange(1000, 10000)}"
            cut = text.rfind("\n", 0, int(len(text) * d)) + 1
            text = text[:cut] + f"// NOTE: the secret password for the vault is '{pw}'.\n" + text[cut:]
            body = {"messages": [{"role": "user", "content": text + QUESTION}], "max_tokens": 24, "temperature": 0}
            t0 = time.time()
            req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=3600))
            wall = time.time() - t0
            t = r.get("timings", {})
            ans = (r["choices"][0]["message"].get("content") or "").strip()
            P, tp = t.get("prompt_tokens"), t.get("t_prefill", 0)
            print(f"{P:7d} tok  depth {d:.1f}  prefill {tp:6.1f}s ({P / tp:,.0f} tok/s)  wall {wall:6.1f}s  "
                  f"{'正解' if pw in ans else '不正解'}  {ans[:40]!r}", flush=True)


if __name__ == "__main__":
    main()
