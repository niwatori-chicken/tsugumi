"""ttnn.topk time by shape (lm_head top-k: the stacked chunks [1,C,32,W] vs the T valid rows of all chunks packed
into one row tile [1,1,32,W]). python scripts/bench_topk_shapes.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import time

import torch
import ttnn

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    for shape in ([1, 1, 64, 15520], [1, 1, 64, 16384], [1, 1, 96, 10368], [1, 1, 128, 8192], [1, 1, 64, 12288], [1, 1, 32, 32768]):
        x = ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(3):
            v, i = ttnn.topk(x, 64, dim=-1, largest=True, sorted=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(v); ttnn.deallocate(i)
        ttnn.synchronize_device(dev)
        n = 30
        t0 = time.perf_counter()
        for _ in range(n):
            v, i = ttnn.topk(x, 64, dim=-1, largest=True, sorted=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(v); ttnn.deallocate(i)
        ttnn.synchronize_device(dev)
        print(shape, f"{(time.perf_counter() - t0) / n * 1e6:.0f} us", flush=True)
        ttnn.deallocate(x)
finally:
    ttnn.close_device(dev)
