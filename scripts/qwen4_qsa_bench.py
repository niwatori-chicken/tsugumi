"""Qwen4 QSA indexer parts on the device (doc/14 「掘り下げ」, step 2): block scores and the top-512 selection.

  score[t, b] = sum_h relu(q[t, h] . k[b]) / sqrt(128)     (4 heads, 128 dims; k: one compressed key per 4 tokens)
  then the 512 best blocks per row (ttnn.experimental.topk_large_indices, row-major bf16 input).
Rows T (2,048: a prefill chunk; 32: decode / verify), columns NB = context / 4. Times are device times of the
traced ops (median of reps)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import torch
import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG


def timed(dev, f, reps=5):
    f()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    outs = f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append(time.perf_counter() - t0)
    ttnn.release_trace(dev, tid)
    return sorted(ts)[len(ts) // 2] * 1e3, outs


def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=256 << 20, l1_small_size=24576)
    ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                          fp32_dest_acc_en=True, packer_l1_acc=False)
    try:
        cfgs = [(2048, nb) for nb in (2048, 8192, 32768, 65536)] + [(32, nb) for nb in (8192, 65536)]
        if len(sys.argv) > 1:
            cfgs = [tuple(map(int, a.split("x"))) for a in sys.argv[1:]]
        torch.manual_seed(0)
        for T, NB in cfgs:
            q = torch.randn(1, 4, T, 128)
            k = torch.randn(1, 1, 128, NB)
            up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                           memory_config=DRAM)
            qd, kd = up(q / 128 ** 0.5), up(k)

            def score():
                s = ttnn.matmul(qd, kd, memory_config=DRAM, compute_kernel_config=ck)  # [1,4,T,NB]
                r = ttnn.relu(s, memory_config=DRAM)
                ttnn.deallocate(s)
                o = ttnn.sum(r, dim=1, keepdim=True, memory_config=DRAM)
                ttnn.deallocate(r)
                return o

            def score_heads():  # 4 matmuls with the relu fused, added up
                o = None
                for h in range(4):
                    qh = ttnn.slice(qd, (0, h, 0, 0), (1, h + 1, T, 128), memory_config=DRAM)
                    s = ttnn.matmul(qh, kd, memory_config=DRAM, compute_kernel_config=ck, activation="relu")
                    ttnn.deallocate(qh)
                    if o is None:
                        o = s
                    else:
                        o2 = ttnn.add(o, s, memory_config=DRAM)
                        ttnn.deallocate(o)
                        ttnn.deallocate(s)
                        o = o2
                return o

            t_s, sc = timed(dev, score)
            t_h, sc2 = timed(dev, score_heads)
            rm_in = ttnn.to_layout(sc2, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)

            def to_rm():
                return ttnn.to_layout(sc2, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)

            t_rm, _ = timed(dev, to_rm)

            def topk():
                return ttnn.experimental.topk_large_indices(rm_in, k=512)

            t_k, idx = timed(dev, topk)
            # correctness on a few rows
            ref = torch.relu(torch.einsum("bhtd,bdn->bhtn", (q / 128 ** 0.5).to(torch.bfloat16).float(),
                                          k[0].to(torch.bfloat16).float())).sum(1)[0]  # [T, NB]
            got = ttnn.to_torch(idx).reshape(T, -1)[:, :512].long()
            agree = []
            for r in range(0, T, max(1, T // 8)):
                agree.append(len(set(got[r].tolist()) & set(ref[r].topk(512).indices.tolist())) / 512)
            print(f"T={T} NB={NB} (context {NB * 4 // 1024}K): score {t_s:.2f} ms (4 heads fused {t_h:.2f}), "
                  f"to row-major {t_rm:.2f} ms, top-512 {t_k:.2f} ms; top-512 vs CPU fp32 "
                  f"{sum(agree) / len(agree):.3f}", flush=True)
            for t in (qd, kd, sc, sc2, rm_in, idx):
                ttnn.deallocate(t)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
