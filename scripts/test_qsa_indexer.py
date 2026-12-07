"""Qwen4 QSA indexer kernels (tsugumi/qwen4/indexer.py, doc/14) vs torch, shuffled page table:
  - RowWrite of bf16 rows (raw keys per token, compressed keys per block) and RowGather (bytes)
  - IndexScore (decode T = 4 / 32, prefill T = 2048): scores of the visible blocks, the rest negative; and the
    top-512 sets from ttnn.experimental.topk_large_indices vs torch's top-512 on the device scores
  python scripts/test_qsa_indexer.py [max_seq=16384]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import torch
import ttnn
from tsugumi.qwen4.indexer import IndexScore, RowGather
from tsugumi.qwen4.qsa_attn import RowWrite

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    maxseq = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
    nb, NB = maxseq // 64, maxseq // 4
    torch.manual_seed(0)
    perm = torch.randperm(nb)
    ptd = ttnn.from_torch(perm.to(torch.int32).view(1, nb), dtype=ttnn.int32, device=dev)
    u16 = lambda X: X.bfloat16().view(torch.int16)
    # ---- raw cache: all positions by prefill chunks (posmode 1), gather check
    raw = torch.randn(maxseq, 128).bfloat16().float()
    rc = ttnn.zeros([nb * 16, 4 * 128], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    w = RowWrite(dev, 2048, 1, 128, nb, layout=1, posmode=1, rpp=4, elb=2, kinds=1)
    p1 = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    for p in range(0, maxseq, 2048):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32), p1)
        w(ttnn.from_torch(raw[p:p + 2048].view(1, 1, 2048, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          device=dev), None, rc, None, p1, ptd)
    got = ttnn.to_torch(rc).float().view(nb, 16, 4, 128)
    exp = torch.empty_like(got)
    exp[perm] = raw.view(nb, 16, 4, 128)
    print(f"raw cache: {(got != exp).sum().item()} values differ", flush=True)
    for T in (4, 32):
        g = RowGather(dev, T, nb)
        pT = ttnn.from_torch(torch.zeros(T, dtype=torch.int32), dtype=ttnn.int32, device=dev)
        for P0 in (5, 4099, maxseq - T):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.arange(P0, P0 + T, dtype=torch.int32),
                                                            dtype=ttnn.int32), pT)
            o = ttnn.to_torch(g(pT, ptd, rc)).float()[0, 0]
            b = P0 & ~3
            ok = torch.equal(o[:T], raw[b:b + T]) and not o[T:].any()
            print(f"gather T={T} P0={P0}: {'ok' if ok else 'MISMATCH'}", flush=True)
    # ---- compressed cache (posmode 2: rows = blocks POS[0]//4 + t), scores
    kcomp = torch.randn(NB, 128).bfloat16().float()
    kc = ttnn.zeros([nb, 16 * 128], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    wk = RowWrite(dev, 512, 1, 128, nb, block_size=16, layout=1, posmode=2, rpp=16, elb=2, kinds=1)
    for b in range(0, NB, 512):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([4 * b], dtype=torch.int32), dtype=ttnn.int32), p1)
        wk(ttnn.from_torch(kcomp[b:b + 512].view(1, 1, 512, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev), None, kc, None, p1, ptd)
    got = ttnn.to_torch(kc).float().view(nb, 16, 128)
    exp = torch.empty_like(got)
    exp[perm] = kcomp.view(nb, 16, 128)
    print(f"kc cache: {(got != exp).sum().item()} values differ", flush=True)

    def ref_scores(q, P0, width):  # q [T, 4, 128]
        T = q.shape[0]
        s = torch.relu(torch.einsum("thd,bd->tbh", q, kcomp[:width])).sum(-1)
        nvis = (P0 + torch.arange(T) + 1) // 4
        return s.masked_fill(torch.arange(width)[None, :] >= nvis[:, None], -29952.0)

    def check(name, T, P0, A, out=None, nbpad=None):
        q = (torch.randn(T, 4, 128) / 128 ** 0.5).bfloat16().float()
        qd = ttnn.from_torch(q.view(1, T, 4, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        pT = ttnn.from_torch(torch.arange(P0, P0 + T, dtype=torch.int32), dtype=ttnn.int32, device=dev)
        t0 = time.time()
        o = A(qd, kc, pT, ptd, out=out)
        ttnn.synchronize_device(dev)
        dt = time.time() - t0
        width = nbpad or A.nbpad
        got = ttnn.to_torch(o).float()
        r = ref_scores(q, P0, width)
        vis = r > -1000
        err = ((got - r).abs() / r.abs().clamp_min(1.0))[vis].max().item()
        badmask = (got[~vis] > -1000).sum().item()
        idx = ttnn.experimental.topk_large_indices(o, k=512)
        gi = ttnn.to_torch(idx).long()[:, :512]
        ov = []
        for t in range(T):
            nvis = (P0 + t + 1) // 4
            a = set(gi[t].tolist()) & set(range(nvis))
            bset = set(got[t].topk(min(512, width)).indices.tolist()) & set(range(nvis))
            ov.append(len(a & bset) / max(1, len(bset)))
        print(f"{name} T={T} P0={P0}: max rel err (visible) {err:.4f}, invisible not masked {badmask}, "
              f"topk vs torch topk on device scores {sum(ov) / len(ov):.4f}  ({dt * 1e3:.1f} ms)", flush=True)
    for T in (4, 32):
        A = IndexScore(dev, T, NB, nb)
        for P0 in (100, 2047, 8191, maxseq - T):
            check("decode", T, P0, A)
    for P0 in (0, maxseq - 2048):
        width = ((P0 + 2048) // 4 + 31) // 32 * 32
        width = max(width, 1024)
        A = IndexScore(dev, 2048, width, nb, prefill=True)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([2048, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev,
                                             ttnn.DRAM_MEMORY_CONFIG)
        check("prefill", 2048, P0, A, out=out, nbpad=width)
finally:
    ttnn.close_device(dev)
