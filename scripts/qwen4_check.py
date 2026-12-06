"""Qwen4-35B-A3B engine (tsugumi/qwen4/engine.py, doc/14 step 2) against the CPU fp32 reference
(scripts/qwen4_ref.py -> /mnt/HDD/eval/qwen4_ref_<T>.pt), teacher-forced:
  1. 32-row chunks over each whole text: per-layer h (relative error and PCC vs the reference, all 4 streams),
     next-token argmax vs the reference's argmax and vs the text
  2. the T=4 verify mode: the first half of the text in 32-row chunks, then 4 rows per step
  --mtp: also the MTP head after each 32-row chunk of part 1 (row t: hidden of row t, token t+1), its draft
     against the CPU MTP's first-pass draft (scripts/qwen4_mtp_accept_cpu.py -> qwen4_mtp_ref_<T>.pt)

  python scripts/qwen4_check.py [T=384] [--layers] [--bf16-ngram] [--trace] [--prec gdn_in=bfp8,gdn_out=bfp8,...]
--prec: overrides of the "bfp4" Precision preset (the routed experts are bfp4 either way).
--layers: print every layer's error (else every 4th). --bf16-ngram: exact BF16 n-gram rows from the checkpoint
(HDD) instead of the int8 table. --trace: capture the traces first and run the T=4 part from them."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys
import time

import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import NGRAM_DIR, Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] != "--prec"]
T = int(args[0]) if args else 384
REF = f"/mnt/HDD/eval/qwen4_ref_{T}.pt"


def err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    rel = ((a - b).norm() / b.norm()).item()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    return rel, pcc


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        t0 = time.time()
        quiet = lambda m: print(m, flush=True) if ("/40" in m and m.split()[2].split("/")[0] in
                                                    ("1", "10", "20", "30", "40")) or "model loaded" in m else None
        over = dict(kv.split("=") for kv in sys.argv[sys.argv.index("--prec") + 1].split(",")) \
            if "--prec" in sys.argv else {}
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=4096,
                          ngram_dir="bf16" if "--bf16-ngram" in sys.argv else NGRAM_DIR, log=quiet)
        print(f"engine up in {time.time() - t0:.0f}s", flush=True)
        while not os.path.exists(REF):  # the CPU reference may still be running (first run: weight conversion)
            time.sleep(10)
        time.sleep(5)
        ref = torch.load(REF)
        mtp = "--mtp" in sys.argv
        mref = torch.load(REF.replace("qwen4_ref_", "qwen4_mtp_ref_")) if mtp else None
        eng.init_spec(4, mtp=mtp)
        eng.init_prefill(32)
        if "--trace" in sys.argv:
            eng.capture_all()
        every = 1 if "--layers" in sys.argv else 4
        for name, r in ref.items():
            ids = r["ids"].tolist()
            N = len(ids)
            # 1. 32-row chunks, eager, per-layer h
            eng.reset_spec()
            eng.use_T(32)
            am, a_prev, errs, dr = [], 0, None, []
            t1 = time.perf_counter()
            for pos in range(0, N, 32):
                chunk = ids[pos:pos + 32]
                eng.set_inputs_spec(chunk, pos, a_prev)
                dbg = []
                out = eng.forward_spec(dbg)
                n = len(chunk)
                v, i = eng.topk_to_host(out[1], n)
                am += [eng._greedy(v[k], i[k]) for k in range(n)]
                for t in out:
                    for x in (t if isinstance(t, tuple) else (t,)):
                        if x is not None:
                            ttnn.deallocate(x)
                if errs is None:
                    errs = [[] for _ in dbg]
                for li, hd in enumerate(dbg):
                    errs[li].append((hd[:n], r["h"][li][pos:pos + n]))
                if mtp:
                    nx = ids[pos + 1:pos + n + 1]
                    dr += eng.mtp.run(nx, pos + 1, list(range(len(nx))))[:len(nx)]
                eng._last_snap_all = False
                a_prev = n
            dt = time.perf_counter() - t1
            for li in range(len(errs)):
                if li % every == every - 1 or li == len(errs) - 1:
                    d = torch.cat([a for a, _ in errs[li]])
                    g = torch.cat([b for _, b in errs[li]])
                    rel, pcc = err(d, g)
                    print(f"  {name} layer {li:2d}: rel err {rel:.4f}  PCC {pcc:.5f}", flush=True)
            am = torch.tensor(am)
            print(f"{name}: {N} tokens in 32-row chunks ({dt:.1f}s, eager + per-layer reads): argmax == CPU "
                  f"{(am == r['argmax']).float().mean():.1%}, next token == text "
                  f"{(am[:-1] == r['ids'][1:]).float().mean():.1%} (CPU {(r['argmax'][:-1] == r['ids'][1:]).float().mean():.1%})",
                  flush=True)
            if mtp:
                c1 = mref[name][0][:len(dr)]
                dr = torch.tensor(dr)
                ok = (dr == r["argmax"][1:len(dr) + 1])
                print(f"  MTP pass 1: draft == CPU MTP {(dr == c1).float().mean():.1%}, == main argmax at t+1 "
                      f"{ok.float().mean():.1%} (CPU MTP {(c1 == r['argmax'][1:len(c1) + 1]).float().mean():.1%})",
                      flush=True)
            # 2. T=4 verify mode after a 32-row prefill of the first half
            eng.reset_spec()
            half = N // 2 // 32 * 32
            eng.prefill_spec(ids[:half], start=0)
            got, pos, a_prev = [], half, eng._a_prev
            t1 = time.perf_counter()
            while pos < N:
                toks = ids[pos:pos + 4]
                out = eng.run_spec(toks, pos, a_prev)
                got += out[:len(toks)]
                pos += len(toks)
                a_prev = len(toks)
            dt = time.perf_counter() - t1
            g = torch.tensor(got)
            print(f"  T=4 mode, {len(g)} rows ({len(g) / 4 / dt:.1f} steps/s): argmax == CPU "
                  f"{(g == r['argmax'][half:]).float().mean():.1%}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
