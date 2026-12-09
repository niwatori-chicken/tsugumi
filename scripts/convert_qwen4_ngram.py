"""Qwen4-35B-A3B n-gram embedding table (layer 1 PLE, 160M rows x 128, BF16 41GB) -> int8 with one fp16 scale per
row (absmax / 127), for host-side row lookups from the SSD (doc/14). Relative error per row ~0.6% (FP8 e4m3 with a
row scale: ~2.6%).

  TSUGUMI_MODEL_DIR=<Qwen4-35B-A3B> python scripts/convert_qwen4_ngram.py [OUT_DIR=/home/ni/models/qwen4-35b-a3b-ngram]

Writes OUT_DIR/ngram_int8.bin ([N, 128] int8) and OUT_DIR/ngram_scale.f16 ([N] fp16), shard by shard."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

from tsugumi.env import env  # noqa: E402

MODEL = env("MODEL_DIR", "/mnt/HDD/qwen4-35b-a3b")  # TSUGUMI_MODEL_DIR
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/ni/models/qwen4-35b-a3b-ngram"
PRE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"


def main():
    wm = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    n_sh = sum(1 for k in wm if k.startswith(PRE))
    shapes = []
    for s in range(n_sh):
        with safe_open(f"{MODEL}/{wm[f'{PRE}{s}.weight']}", "pt") as h:
            shapes.append(h.get_slice(f"{PRE}{s}.weight").get_shape())
    N, D = sum(r for r, _ in shapes), shapes[0][1]
    need = N * (D + 2)
    os.makedirs(OUT, exist_ok=True)
    free = shutil.disk_usage(OUT).free
    print(f"{n_sh} shards, {N} rows x {D}: {need / 1e9:.1f} GB to write, {free / 1e9:.0f} GB free", flush=True)
    assert free > need + (20 << 30), "not enough room (keep 20 GB free)"
    qf = np.memmap(f"{OUT}/ngram_int8.bin.part", dtype=np.int8, mode="w+", shape=(N, D))
    sf = np.memmap(f"{OUT}/ngram_scale.f16.part", dtype=np.float16, mode="w+", shape=(N,))
    t0, r0 = time.time(), 0
    for s in range(n_sh):
        k = f"{PRE}{s}.weight"
        with safe_open(f"{MODEL}/{wm[k]}", "pt") as h:
            x = h.get_tensor(k).float()
        sc = (x.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half()
        qv = (x / sc.float()).round().clamp(-127, 127).to(torch.int8)
        qf[r0:r0 + len(x)] = qv.numpy()
        sf[r0:r0 + len(x)] = sc.view(-1).numpy()
        r0 += len(x)
        if s % 8 == 7:
            qf.flush()
            sf.flush()
            print(f"  shard {s + 1}/{n_sh}  {time.time() - t0:.0f}s", flush=True)
    assert r0 == N
    qf.flush()
    sf.flush()
    del qf, sf
    os.rename(f"{OUT}/ngram_int8.bin.part", f"{OUT}/ngram_int8.bin")
    os.rename(f"{OUT}/ngram_scale.f16.part", f"{OUT}/ngram_scale.f16")
    json.dump({"rows": N, "dim": D, "source": MODEL}, open(f"{OUT}/ngram.json", "w"))
    print(f"done in {time.time() - t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
