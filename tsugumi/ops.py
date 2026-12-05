"""Building blocks for the lean B<=32 decode engine on a single P100A.

DecodeLinear: weight [K, N] stored DRAM WIDTH_SHARDED over the 7 banks (padded so that
`workers` readers per bank each get an equal slice), activation [1,1,M<=32,K] L1 width
sharded, DRAM-sharded matmul (measured ~415 GB/s for bfp4 at workers=3, in0_block_w=2).
"""
import math
import os

import torch
import ttnn

from .env import env

TILE = 32
ROWS_LINEAR = os.environ.get("TSUGUMI_ROWS_LINEAR", "1") == "1"  # M > 128: 2D matmul (see DecodeLinear)


def _in0_grid(k_tiles, max_cores=64, cores=None):
    for c in ([cores] if cores else range(max_cores, 0, -1)):
        if k_tiles % c == 0:
            for rows in range(1, 9):
                if c % rows == 0 and c // rows <= 8:
                    return c, rows, c // rows
    raise ValueError(k_tiles)


def compute_cfg(fidelity=ttnn.MathFidelity.LoFi, fp32_acc=False, approx=False, l1_acc=True):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity, math_approx_mode=approx, fp32_dest_acc_en=fp32_acc, packer_l1_acc=l1_acc
    )


def cache_path(cache_file, dtype):
    return f"{cache_file}.{str(dtype).split('.')[-1]}.tensorbin"


def has_cache(cache_file, dtype):
    return cache_file is not None and os.path.exists(cache_path(cache_file, dtype))


def load_or_convert(dev, w, dtype, mem, cache_file=None, pad_n=None):
    """Weight tensor on device, cached as a .tensorbin (keeps the memory config)."""
    if has_cache(cache_file, dtype):
        return ttnn.to_device(ttnn.load_tensor(cache_path(cache_file, dtype)), dev, memory_config=mem)
    assert w is not None, f"no weight and no cache for {cache_file}"
    if pad_n is not None and pad_n != w.shape[-1]:
        w = torch.nn.functional.pad(w, (0, pad_n - w.shape[-1]))
    t = ttnn.from_torch(w.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
    if cache_file is not None:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        ttnn.dump_tensor(cache_path(cache_file, dtype), t)
    return ttnn.to_device(t, dev, memory_config=mem)


# (DRAM banks, K) -> settings measured best on that board (scripts/mm_sweep.py); the rest use the defaults below,
# chosen on a P100A (7 banks). P150A (8 banks), K=6144 (GDN out / attention o projections): 59.1 -> 44.5 us
# (58% -> 78% of the DRAM roofline); workers stay 2, so the cached (padded) weights are unchanged.
TUNED = {
    (8, 6144): dict(in0_block_w=6, in0_cores=32),
    # Inkling 2 Mini on P150A (scratchpad sweep, bfp8, 3 workers per bank): hidden 2304 -> qkv / lm_head chunks,
    # 3072 -> o.  57 us / 153 us / 24 us vs ~75 / ~200 / ~35 us with the generic choice
    (8, 2304): dict(in0_block_w=3, in0_cores=24),
    (8, 3072): dict(in0_block_w=6, in0_cores=16),
}


class DecodeLinear:
    """y = x @ W for decode (M <= 32 rows). W given as torch [K, N] (ttnn orientation)."""

    def __init__(self, dev, w_kn, dtype, workers=None, in0_block_w=None, fidelity=None, cache_file=None, name="",
                 shape=None, no_weight=False, in0_cores=None, in0_tune=True):
        K, N = w_kn.shape if w_kn is not None else shape
        self.K, self.N, self.name = K, N, name
        banks = dev.dram_grid_size().x
        tuned = TUNED.get((banks, K), {}) if workers is None and in0_block_w is None and in0_cores is None else {}
        in0_block_w = tuned.get("in0_block_w", in0_block_w)
        in0_cores = tuned.get("in0_cores", in0_cores)
        if workers is None:
            workers = 3 if K <= 5120 else 2  # measured best on P100 (scripts/mmbench.py)
        n_tiles = math.ceil(N / TILE)
        shard_w = math.ceil(math.ceil(n_tiles / banks) / workers) * workers
        self.Np = shard_w * banks * TILE
        dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
        self.wmem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram_grid, (K, shard_w * TILE), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.w = None if no_weight else load_or_convert(dev, w_kn, dtype, self.wmem, cache_file, pad_n=self.Np)
        k_tiles = K // TILE
        tuned = False
        # in0_tune=False: callers that need one input sharding for every linear of the same K (Inkling feeds them from
        # one norm kernel) keep the generic grid
        if in0_tune and in0_cores is None and K <= 4096 and env("IN0_TUNE", "1") == "1":
            # Small K (MoE / hidden 2048 models; the 27B's K are all >= 5120 and keep the old grid): the K loop costs
            # ~0.8us per in0 block, so use few in0 cores with wide blocks, but enough cores that each one's share of
            # N stays <= 12 tiles (scripts/bench_small_matmul.py --sweep, doc/12)
            cands = []
            for c in range(1, 65):
                if k_tiles % c == 0:
                    try:
                        _in0_grid(k_tiles, cores=c)
                        cands.append(c)
                    except ValueError:
                        pass
            n_t = self.Np // TILE
            in0_cores = next((c for c in cands if math.ceil(n_t / c) <= 12), cands[-1])
            tuned = True
        c, rows, cols = _in0_grid(k_tiles, cores=in0_cores)
        self.in0_cores = c
        self.xmem = ttnn.create_sharded_memory_config(
            (TILE, K // c),
            ttnn.CoreGrid(y=rows, x=cols),
            ttnn.ShardStrategy.WIDTH,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        per_core_k = k_tiles // c
        if in0_block_w is None and tuned:
            in0_block_w = max(d for d in range(1, 17) if per_core_k % d == 0)
        if in0_block_w is None:
            in0_block_w = 2 if per_core_k % 2 == 0 else per_core_k
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=in0_block_w,
            per_core_M=1,
            per_core_N=math.ceil(self.Np / TILE / c),
            fused_activation=None,
            num_workers_per_dram_bank=workers,
        )
        if fidelity is None:
            fidelity = ttnn.MathFidelity.LoFi if dtype == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2
        self.ck = compute_cfg(fidelity)
        self.ck_rows = compute_cfg(fidelity, fp32_acc=True)

    def __call__(self, x, out_mem=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16):
        """x: [1,1,M,K] tile layout, any memory config. Returns [1,1,M,Np] in out_mem. M = 32; a multiple of 32 runs
        as 32-row pieces (the DRAM-sharded matmul takes one tile row) concatenated in out_mem."""
        m = x.shape[-2]
        if m > 4 * TILE and ROWS_LINEAR:  # many rows: one 2D matmul on an interleaved copy of the weight
            assert out_mem is not None
            w = ttnn.to_memory_config(self.w, ttnn.DRAM_MEMORY_CONFIG)
            y = ttnn.linear(x, w, memory_config=out_mem, compute_kernel_config=self.ck_rows, dtype=dtype)
            ttnn.deallocate(w)
            return y
        if m > TILE:
            assert m % TILE == 0 and out_mem is not None
            parts = [self(ttnn.slice(x, (0, 0, r, 0), (1, 1, r + TILE, self.K), memory_config=ttnn.L1_MEMORY_CONFIG),
                          out_mem, dtype) for r in range(0, m, TILE)]
            return ttnn.concat(parts, dim=-2, memory_config=out_mem)
        xmem, pc = self.xmem, self.pc
        xs = x if x.memory_config() == xmem else ttnn.to_memory_config(x, xmem)
        y = ttnn.linear(
            xs,
            self.w,
            program_config=pc,
            compute_kernel_config=self.ck,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=dtype,
        )
        if xs is not x:
            ttnn.deallocate(xs)
        if out_mem is not None:
            y2 = ttnn.to_memory_config(y, out_mem)
            ttnn.deallocate(y)
            y = y2
        return y
