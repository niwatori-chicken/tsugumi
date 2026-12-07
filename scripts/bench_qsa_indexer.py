"""Device time of the Qwen4 QSA indexer of one layer in the T-row step (tsugumi/qwen4/indexer.py), traced, by
cumulative stages (random weights): 1 qk projection, 2 + raw key write, 3 + gather / mean / norm / RoPE / kc write,
4 + q norm / RoPE, 5 + scores, 6 + top-512; and the attention (dense vs the same 512 blocks for every row).
  python scripts/bench_qsa_indexer.py [T=4] [max_seq ...]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time
import types

import torch
import ttnn
from tsugumi.qwen4 import indexer as I
from tsugumi.qwen4.qsa_attn import QSAAttention, kv_cache

T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SEQS = [int(a) for a in sys.argv[2:]] or [4096, 32768, 262144]
H = 2048
dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
try:
    up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev)
    for ms in SEQS:
        torch.manual_seed(0)
        pre = "L."
        sd = {pre + "indexer.index_qk_proj.weight": torch.randn(640, H) / H ** 0.5,
              pre + "indexer.q_layernorm.weight": torch.zeros(128), pre + "indexer.k_layernorm.weight": torch.zeros(128)}
        ix = I.Indexer(dev, sd, pre, H, ms)
        ix.init_spec(T)
        nb = ms // 64
        P0 = int(_os.environ.get("P0", ms - 64))
        sh = types.SimpleNamespace(T=T)
        sh.kv_pos = up(torch.arange(P0, P0 + T, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        sh.kv_pt = up(torch.randperm(nb).to(torch.int32).view(1, nb), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        sh.icos, sh.isin = up(torch.ones(1, T, 1, 128)), up(torch.zeros(1, T, 1, 128))
        sh.kcos, sh.ksin = up(torch.ones(1, 1, 32, 128)), up(torch.zeros(1, 1, 32, 128))
        x = up(torch.randn(1, 1, 32, H), ttnn.bfloat16)
        x = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        kp, vp = kv_cache(dev, nb, 2, 256), kv_cache(dev, nb, 2, 256)
        q = ttnn.to_memory_config(up(torch.randn(1, T, 16, 256) / 16), ttnn.DRAM_MEMORY_CONFIG)
        A = {s: QSAAttention(dev, T, nblocks=nb, sel=s, chunk_tiles=1 if T == 32 else 2) for s in (False, True)}
        # the same 512 blocks for every row (real selections of neighbouring rows overlap heavily): the last 128
        # blocks and 384 random older ones
        nv = (P0 + 1) // 4
        if nv <= 512:  # every visible block, then filler (ids >= nvis are ignored)
            one = torch.arange(512)
        else:
            one = torch.cat([torch.arange(nv - 128, nv), torch.randperm(nv - 128)[:384]])
        idx0 = up(one.to(torch.int32).repeat(T, 1).view(T, 512), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

        def stages(n):
            def f():
                f32, bf = ttnn.float32, ttnn.bfloat16
                k = ix.k[T]
                y = ix.wqk(x, out_mem=I._L1, dtype=f32)
                if n >= 2:
                    raw = ttnn.typecast(ttnn.slice(y, (0, 0, 0, 512), (1, 1, 32, 640), memory_config=I._L1), bf)
                    k["wraw"](raw, None, ix.raw, None, sh.kv_pos, sh.kv_pt)
                    ttnn.deallocate(raw)
                if n >= 3:
                    gk = k["gather"](sh.kv_pos, sh.kv_pt, ix.raw)
                    m = ttnn.matmul(k["mean"], gk, memory_config=I._L1, compute_kernel_config=ix.ck)
                    mf = ttnn.typecast(m, f32)
                    kb = ix._norm(mf, ix.k_norm, I._L1)
                    kr = ix._rope(kb, sh.kcos, sh.ksin, I._L1)
                    krb = ttnn.typecast(kr, bf)
                    k["wkc"](krb, None, ix.kc, None, sh.kv_pos, sh.kv_pt)
                    for t in (m, mf, kb, kr, krb):
                        ttnn.deallocate(t)
                if n >= 4:
                    qq = ttnn.reshape(ttnn.slice(y, (0, 0, 0, 0), (1, 1, T, 512), memory_config=I._L1), (1, T, 4, 128))
                    qb = ttnn.typecast(ix._rope(ix._norm(qq, ix.q_norm_s, I._L1), sh.icos, sh.isin, I._L1), bf)
                    if n >= 5:
                        s = k["score"](qb, ix.kc, sh.kv_pos, sh.kv_pt)
                        if n >= 6:
                            ttnn.deallocate(ttnn.experimental.topk_large_indices(s, k=512))
                    ttnn.deallocate(qb)
                ttnn.deallocate(y)
            return f

        def attn(sel):
            return lambda: A[sel](q, kp, vp, sh.kv_pos, sh.kv_pt, idx=idx0 if sel else None)

        def timed(fn, reps=50):
            fn()
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            dt = (time.perf_counter() - t0) / reps
            ttnn.release_trace(dev, tid)
            return dt * 1e6
        names = ["qk proj", "+raw write", "+kc (gather..write)", "+q norm/rope", "+scores", "+top-512"]
        res = [timed(stages(n)) for n in range(1, 7)]
        at = [timed(attn(s)) for s in (False, True)]
        print(f"T={T} max_seq={ms} (P0={P0}): " + ", ".join(f"{a} {b:.0f}" for a, b in zip(names, res)) +
              f" us | attention dense {at[0]:.0f} us, selected {at[1]:.0f} us", flush=True)
        for t in (ix.raw, ix.kc, kp, vp, q, x, idx0):
            ttnn.deallocate(t)
finally:
    ttnn.close_device(dev)
