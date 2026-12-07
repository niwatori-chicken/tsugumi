"""Time the QSA prefill attention kernel alone (doc/14, kernel breakdown): one 2,048-query chunk at P0 with a synthetic
block selection, FP8 cache of random finite bytes. QSA_DBG=<bits> (kernels/qsa_attn_*.cpp) switches parts off:
  1 mask building, 2 K/V reads (reader); 4 tilize, 8 Q K^T, 16 P V, 32 rowmax/exp (compute).
Selection: per 4-query unit a base set of 512 blocks; each query keeps KEEP of it and draws the rest at random (the
real union is ~3.7K keys, doc/14). python scripts/bench_qsa_pf.py [P0=8192] [keep=0.8] [reps=5]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys
import time

import torch
import ttnn
from tsugumi.qwen4.qsa_attn import QSAAttention, kv_cache

NH, NKV, HD, BS, T, NSEL = 16, 2, 256, 64, 2048, 512

P0 = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
KEEP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
CT = int(os.environ.get("QSA_CT", "2"))
maxseq = ((P0 + T + 2047) // 2048) * 2048
nb = maxseq // BS

g = torch.Generator().manual_seed(0)
idx = torch.full((T, NSEL), 1 << 30, dtype=torch.int64)  # out of range filler (ignored)
ukeys = []
for u in range(T // 4):
    nvis = (P0 + 4 * u + 1) // 4
    k = min(NSEL, nvis)
    base = torch.randperm(nvis, generator=g)[:k]
    sets = []
    for t in range(4):
        nv = (P0 + 4 * u + t + 1) // 4
        keep = base[torch.randperm(k, generator=g)[:int(k * KEEP)]]
        keep = keep[keep < nv]
        rest = torch.randperm(nv, generator=g)[:k - len(keep)]
        s = torch.unique(torch.cat([keep, rest]))[:k]
        idx[4 * u + t, :len(s)] = s
        sets.append(s)
    ukeys.append(len(torch.unique(torch.cat(sets))) * 4)
print(f"P0={P0} keep={KEEP}: union keys per unit mean {sum(ukeys) / len(ukeys):.0f} max {max(ukeys)}  "
      f"QSA_DBG={os.environ.get("QSA_DBG", "0")} CT={CT}", flush=True)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    perm = torch.randperm(nb, generator=g)
    ptd = ttnn.from_torch(perm.to(torch.int32).view(1, nb), dtype=ttnn.int32, device=dev)
    kc, vc = kv_cache(dev, nb, NKV, HD), kv_cache(dev, nb, NKV, HD)
    rows = nb * NKV * (BS // 4)
    for c in (kc, vc):  # random finite e4m3 bytes (|x| <= ~2: exponent field <= 8)
        b = torch.randint(0, 256, (rows, 4 * HD), dtype=torch.int32, generator=g)
        b = (b & 0xC7) | (torch.randint(0, 9, b.shape, generator=g) << 3).clamp(max=0x38)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(b.to(torch.uint8), dtype=ttnn.uint8), c)
    q = (torch.randn(1, NH, T, HD, generator=g) / 16)
    qd = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    posd = ttnn.from_torch(torch.tensor([P0], dtype=torch.int32), dtype=ttnn.int32, device=dev)
    idxd = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, device=dev)
    A = QSAAttention(dev, T, NH=NH, NKV=NKV, HD=HD, nblocks=nb, prefill=True, sel=True, chunk_tiles=CT)
    for _ in range(2):
        o = A(qd, kc, vc, posd, ptd, idx=idxd, p0=P0)
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        A(qd, kc, vc, posd, ptd, idx=idxd, p0=P0)
        ttnn.synchronize_device(dev)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    out = ttnn.to_torch(o).float()
    print(f"qsa prefill: median {ts[len(ts) // 2] * 1e3:.2f} ms  min {ts[0] * 1e3:.2f}  "
          f"(out nan {torch.isnan(out).sum().item()}, mean|o| {out.abs().mean():.4f})", flush=True)
finally:
    ttnn.close_device(dev)
