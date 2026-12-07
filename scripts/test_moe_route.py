"""kernels/moe_route.cpp (MoE._pf_route) against the host schedule of _routed_c: SRC, TBL (pos and weights) and the
GEMM schedules, on real top-k output of random logits (some experts empty or crowded)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import time

import numpy as np
import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
try:
    eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b", Precision("bfp4"), "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4",
                      max_seq=4096, log=lambda *x: None, n_layers=2)
    m = eng.layers[0]["mlp"]
    E, k = m.E, m.k
    for T, skew in ((2048, 0.0), (2048, 3.0), (512, 1.0)):
        g = torch.Generator().manual_seed(T + int(skew))
        lg = torch.randn(T, E, generator=g) + skew * torch.randn(1, E, generator=g)
        lt = ttnn.from_torch(lg.reshape(1, 1, T, E), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        val, idx = ttnn.topk(lt, k=k, dim=-1, largest=True, sorted=True)
        ws = ttnn.softmax(val, dim=-1, compute_kernel_config=m.ck)
        Rm = -(-(T * k + 31 * E) // 32) * 32
        out = m._pf_route(idx, ws, T, Rm)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            for t in m._pf_route(idx, ws, T, Rm):
                ttnn.deallocate(t)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / 10
        st, tb, sg, sd = [ttnn.to_torch(t).reshape(t.shape[-2], t.shape[-1]).to(torch.int64).numpy() & 0xFFFFFFFF
                          for t in out]
        # host reference (as _routed_c)
        ix = ttnn.to_torch(idx).reshape(T, k).to(torch.int64).numpy()
        wb = ttnn.to_torch(ws).reshape(T, k).view(torch.int16).numpy().astype(np.int64) & 0xFFFF
        ef = ix.reshape(-1)
        order = np.argsort(ef, kind="stable")
        cnt = np.bincount(ef, minlength=E)
        tiles = (cnt + 31) // 32
        toff = np.concatenate([[0], np.cumsum(tiles)[:-1]])
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        p = np.arange(len(ef)) + (toff * 32 - start)[ef[order]]
        pos = np.empty(len(ef), dtype=np.int64)
        pos[order] = p
        src = np.full(Rm, T, dtype=np.int64)
        src[p] = order // k
        wrow = np.zeros(Rm, dtype=np.int64)  # the routing weight of each sorted row (SRC high half)
        wrow[p] = wb.reshape(-1)[order]
        ok = [np.array_equal(st.reshape(-1), src | (wrow << 16)), np.array_equal(tb[:, :k], pos.reshape(T, k)),
              np.array_equal(tb[:, k:], wb)]
        for mm, S in ((m.mm_gf, sg), (m.mm_dn, sd)):
            u = mm.units(tiles, toff)
            n = len(u)
            o = np.argsort(-u[:, 2], kind="stable")
            i = np.arange(n)
            rnd, q = i // len(mm.coords), i % len(mm.coords)
            core = np.where(rnd % 2 == 0, q, len(mm.coords) - 1 - q)
            ref = np.zeros_like(S)
            ref[:, 0] = np.bincount(core, minlength=len(mm.coords))
            A = np.zeros((len(mm.coords), mm.U, 4), dtype=np.int64)
            A[core, rnd] = u[o]
            ref[:, 1:1 + 4 * mm.U] = A.reshape(len(mm.coords), -1)
            ok.append(np.array_equal(S, ref))
        print(f"T={T} skew={skew}: max tiles/expert {tiles.max()}, src/pos/w/sg/sd {ok}, route {dt * 1e3:.3f} ms")
finally:
    ttnn.close_device(dev)
