"""Qwen4 FP8 row-major KV cache + attention (tsugumi/qwen4/qsa_attn.py, doc/14 QSA step 4-1) vs torch.
  - FP8KVWrite: cache bytes vs torch's e4m3 (round to nearest even; below 2^-6 -> 0 or 2^-6), prefill and decode rows
  - QSAAttention decode (T = 4, 32) and prefill (T = 2048) vs a causal reference on the dequantized cache
  - stage s: the same with a block selection (random 512 of the visible blocks per query, unordered, the rest of the
    row out-of-range filler like topk's) vs the reference mask (selected blocks + tail); S: also tiny membership
    windows (several windows per unit)
Shuffled page table. python scripts/test_qsa_attn.py [max_seq=8192] [stages: w d p s S, default wdp]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys
import time

import torch
import ttnn
from tsugumi.qwen4.qsa_attn import FP8KVWrite, QSAAttention, kv_cache

NH, NKV, HD, BS = 16, 2, 256, 64


def e4m3(x):
    """Device rounding: e4m3 RNE, clamp 448, |x| < 2^-6 -> 0 or 2^-6 (as uint8 bytes)."""
    x = x.bfloat16().float()
    y = x.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    small = x.abs() < 2 ** -6
    y = torch.where(small, torch.where(x.abs() >= 2 ** -7, torch.sign(x) * 2 ** -6, torch.zeros_like(x)), y)
    return y.to(torch.float8_e4m3fn).view(torch.uint8)


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()


def select(P0, T, gen):
    """idx [T, 512] (uint32-able) and the token mask [T, P0+T] of the reference (selected blocks + tail)."""
    idx = torch.empty(T, 512, dtype=torch.long)
    mask = torch.zeros(T, P0 + T, dtype=torch.bool)
    for t in range(T):
        pos = P0 + t
        nvis = (pos + 1) // 4
        if nvis > 512:  # random 512, recent blocks favored
            w = torch.rand(nvis, generator=gen) + (torch.arange(nvis) > nvis - 64).float()
            sel = w.topk(512).indices
        else:
            sel = torch.arange(nvis)
        row = torch.cat([sel, nvis + torch.randint(0, 4096, (512 - len(sel),), generator=gen)])  # filler >= nvis
        idx[t] = row[torch.randperm(512, generator=gen)]
        tok = torch.zeros(P0 + T, dtype=torch.bool)
        tok[(sel[:, None] * 4 + torch.arange(4)).flatten()] = True
        tok[nvis * 4: pos + 1] = True
        mask[t] = tok
    return idx, mask


def ref(q, K, V, P0, mask=None):  # q [T, NH, HD] (already / 16); K, V [N, NKV, HD]
    T = q.shape[0]
    out = torch.zeros(T, NH, HD)
    if mask is None:
        mask = torch.arange(P0 + T)[None, :] <= (P0 + torch.arange(T))[:, None]
    for h in range(NH):
        g = h // (NH // NKV)
        s = q[:, h] @ K[:P0 + T, g].T
        s = s.masked_fill(~mask, float("-inf"))
        out[:, h] = torch.softmax(s, -1) @ V[:P0 + T, g]
    return out


dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    maxseq = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    stages = sys.argv[2] if len(sys.argv) > 2 else "wdp"
    nb = maxseq // BS
    torch.manual_seed(0)
    perm = torch.randperm(nb)
    ptd = ttnn.from_torch(perm.to(torch.int32).view(1, nb), dtype=ttnn.int32, device=dev)
    kc, vc = kv_cache(dev, nb, NKV, HD), kv_cache(dev, nb, NKV, HD)
    K = (torch.randn(maxseq, NKV, HD) * 2).bfloat16().float()
    V = torch.randn(maxseq, NKV, HD).bfloat16().float()
    K[5, 0, :6] = torch.tensor([500.0, -1e-3, 0.009, 0.0078125, 0.00390625, 1.0625])
    # ---- fill by prefill chunks of 2048 (layout 1), except the last 64 positions: decode rows (layout 0, T = 4)
    TP = 2048
    wp = FP8KVWrite(dev, TP, NKV, HD, nb, layout=1)
    posd1 = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    t0 = time.time()
    for p in range(0, maxseq - 64, TP):
        n = min(TP, maxseq - 64 - p)
        src = lambda X: ttnn.from_torch(torch.nn.functional.pad(X[p:p + n], (0, 0, 0, 0, 0, TP - n)).permute(1, 0, 2)
                                        .unsqueeze(0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                        device=dev)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32), posd1)
        # padding rows (n < TP) land on positions >= maxseq - 64: the decode rows below overwrite them
        wp(src(K), src(V), kc, vc, posd1, ptd)
        ttnn.synchronize_device(dev)
        print(f"  prefill rows {p}.. written", flush=True)
    wd = FP8KVWrite(dev, 4, NKV, HD, nb, layout=0)
    posd4 = ttnn.from_torch(torch.zeros(4, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    for p in range(maxseq - 64, maxseq, 4):
        src = lambda X: ttnn.from_torch(X[p:p + 4].unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                        device=dev)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.arange(p, p + 4, dtype=torch.int32), dtype=ttnn.int32),
                                        posd4)
        wd(src(K), src(V), kc, vc, posd4, ptd)
    ttnn.synchronize_device(dev)
    print(f"cache filled {time.time() - t0:.1f}s", flush=True)

    def expect(X):  # [maxseq, NKV, HD] -> cache bytes [nb*NKV*16, 4*HD] in physical order
        b = e4m3(X).view(nb, BS // 4, 4, NKV, HD).permute(0, 3, 1, 2, 4).reshape(nb, NKV * BS // 4, 4 * HD)
        out = torch.empty_like(b)
        out[perm] = b
        return out.reshape(-1, 4 * HD)
    for name, X, c in (("K", K, kc), ("V", V, vc)):
        got = ttnn.to_torch(c).to(torch.uint8)
        bad = (got != expect(X)).sum().item()
        print(f"cache {name}: {bad} of {got.numel()} bytes differ", flush=True)
        if bad:
            i = (got != expect(X)).nonzero()[:5]
            print("   ", [(r, c_, got[r, c_].item(), expect(X)[r, c_].item()) for r, c_ in i.tolist()])
    Kq = e4m3(K).view(torch.float8_e4m3fn).float()
    Vq = e4m3(V).view(torch.float8_e4m3fn).float()
    # ---- decode / verify
    for T in ((4, 32) if "d" in stages else ()):
        A = QSAAttention(dev, T, NH=NH, NKV=NKV, HD=HD, nblocks=nb)
        posd = ttnn.from_torch(torch.zeros(T, dtype=torch.int32), dtype=ttnn.int32, device=dev)
        for P0 in ([0, 37, 4093, maxseq - 4] if T == 4 else [0, 1024, maxseq - 32]):
            q = torch.randn(T, NH, HD) * 2
            qs = (q / 16).bfloat16().float()
            qd = qs.view(1, T, NH, HD)
            if T == 32:
                qd = qd.permute(0, 2, 1, 3).contiguous()
            qd = ttnn.from_torch(qd, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.arange(P0, P0 + T, dtype=torch.int32),
                                                            dtype=ttnn.int32), posd)
            got = ttnn.to_torch(A(qd, kc, vc, posd, ptd)).float()[0, 0, :T].view(T, NH, HD)
            r = ref(qs, Kq, Vq, P0)
            print(f"decode T={T} P0={P0}: pcc {pcc(got, r):.6f} maxerr {(got - r).abs().max():.4f} "
                  f"nan {torch.isnan(got).sum().item()}", flush=True)
    # ---- prefill
    TP = 2048
    A = QSAAttention(dev, TP, NH=NH, NKV=NKV, HD=HD, nblocks=nb, prefill=True) if "p" in stages else None
    for P0 in ((0, 2048, maxseq - TP) if "p" in stages else ()):
        q = torch.randn(TP, NH, HD) * 2
        qs = (q / 16).bfloat16().float()
        qd = ttnn.from_torch(qs.permute(1, 0, 2).unsqueeze(0).contiguous(), dtype=ttnn.bfloat16,
                             layout=ttnn.TILE_LAYOUT, device=dev)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([P0], dtype=torch.int32), dtype=ttnn.int32),
                                        posd1)
        t0 = time.time()
        o = A(qd, kc, vc, posd1, ptd, p0=P0)
        ttnn.synchronize_device(dev)
        dt = time.time() - t0
        got = ttnn.to_torch(o).float()[0].permute(1, 0, 2)
        r = ref(qs, Kq, Vq, P0)
        print(f"prefill T={TP} P0={P0}: pcc {pcc(got, r):.6f} maxerr {(got - r).abs().max():.4f} "
              f"nan {torch.isnan(got).sum().item()}  ({dt * 1e3:.0f} ms incl. compile)", flush=True)
        if os.environ.get("QSA_DUMP"):  # got / reference / inputs, for an error analysis
            torch.save(dict(got=got, ref=r, q=qs, P0=P0), f"{os.environ['QSA_DUMP']}_{P0}.pt")
    # ---- selection
    gen = torch.Generator().manual_seed(1)
    for small in ((False, True) if "S" in stages else (False,) if "s" in stages else ()):
        if small:  # several membership windows per unit
            orig = QSAAttention._sel_cfg
            QSAAttention._sel_cfg = lambda self: (lambda Q, mb, memb: (Q, mb, 512 * mb))(*orig(self))
        for T in (4, 32):
            A = QSAAttention(dev, T, NH=NH, NKV=NKV, HD=HD, nblocks=nb, sel=True,
                             chunk_tiles=1 if T == 32 else 2)
            posd = ttnn.from_torch(torch.zeros(T, dtype=torch.int32), dtype=ttnn.int32, device=dev)
            for P0 in ([37, 2047, 2049, 4093, maxseq - 4] if T == 4 else [1024, 2032, maxseq - 32]):
                q = torch.randn(T, NH, HD) * 2
                qs = (q / 16).bfloat16().float()
                qd = qs.view(1, T, NH, HD)
                if T == 32:
                    qd = qd.permute(0, 2, 1, 3).contiguous()
                qd = ttnn.from_torch(qd, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.arange(P0, P0 + T, dtype=torch.int32),
                                                                dtype=ttnn.int32), posd)
                idx, mask = select(P0, T, gen)
                idxd = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, device=dev)
                got = ttnn.to_torch(A(qd, kc, vc, posd, ptd, idx=idxd)).float()[0, 0, :T].view(T, NH, HD)
                r = ref(qs, Kq, Vq, P0, mask)
                rd = ref(qs, Kq, Vq, P0)
                print(f"sel{' small windows' if small else ''} decode T={T} P0={P0}: pcc {pcc(got, r):.6f} maxerr "
                      f"{(got - r).abs().max():.4f} nan {torch.isnan(got).sum().item()}  (vs dense: pcc {pcc(got, rd):.4f})",
                      flush=True)
        TP = 2048
        A = QSAAttention(dev, TP, NH=NH, NKV=NKV, HD=HD, nblocks=nb, prefill=True, sel=True)
        for P0 in (0, maxseq - TP):
            q = torch.randn(TP, NH, HD) * 2
            qs = (q / 16).bfloat16().float()
            qd = ttnn.from_torch(qs.permute(1, 0, 2).unsqueeze(0).contiguous(), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=dev)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([P0], dtype=torch.int32), dtype=ttnn.int32),
                                            posd1)
            idx, mask = select(P0, TP, gen)
            idxd = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, device=dev)
            for it in range(2):  # the second run is timed (the first compiles)
                t0 = time.time()
                o = A(qd, kc, vc, posd1, ptd, idx=idxd, p0=P0)
                ttnn.synchronize_device(dev)
                dt = time.time() - t0
            got = ttnn.to_torch(o).float()
            # [1, NH, T, HD] (32-query units) or [1, 1, T, NH*HD] (4-query units, QSA_PF_Q4)
            got = got[0, 0].view(TP, NH, HD) if got.shape[1] == 1 else got[0].permute(1, 0, 2)
            r = ref(qs, Kq, Vq, P0, mask)
            print(f"sel{' small windows' if small else ''} prefill T={TP} P0={P0}: pcc {pcc(got, r):.6f} maxerr "
                  f"{(got - r).abs().max():.4f} nan {torch.isnan(got).sum().item()}  ({dt * 1e3:.0f} ms)", flush=True)
        if small:
            QSAAttention._sel_cfg = orig
finally:
    ttnn.close_device(dev)
