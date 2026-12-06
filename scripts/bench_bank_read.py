"""DRAM read bandwidth when every core reads only one bank (experts-dram, doc/12): which core -> bank assignment,
how many cores per bank, block size and reads in flight give the most GB/s on this board.

    python scripts/bench_bank_read.py [--mb 32] [--iters 20]
Each configuration reads MB megabytes in total (split evenly over the banks and their cores) from a DRAM-sharded
buffer, in a trace repeated ITERS times."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import argparse
import time

import ttnn

KDIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "kernels")


def assignments(dev, banks):
    g = dev.compute_with_storage_grid_size()
    allc = [(x, y) for y in range(g.y) for x in range(g.x)]
    opt = [(c.x, c.y) for c in dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    # nearest: each core joins the bank whose optimal worker is closest (Manhattan, logical coords), groups balanced
    # by taking cores in order of distance while a bank has room
    cap = -(-len(allc) // banks)
    pairs = sorted((abs(x - ox) + abs(y - oy), b, (x, y)) for (x, y) in allc for b, (ox, oy) in enumerate(opt))
    near, used, cnt = {}, set(), [0] * banks
    for d, b, xy in pairs:
        if xy in used or cnt[b] >= cap:
            continue
        near[xy] = b
        used.add(xy)
        cnt[b] += 1
    return {
        "mod": {xy: i % banks for i, xy in enumerate(allc)},
        "near": near,
        "col": {xy: (xy[0] * banks) // g.x for xy in allc},
        "row": {xy: (xy[1] * banks) // g.y for xy in allc},
    }, opt


def run(dev, buf, wrap, assign, total, bb, nbuf, maxf, iters):
    banks = dev.dram_grid_size().x
    per_bank = {b: [xy for xy, bb_ in assign.items() if bb_ == b] for b in range(banks)}
    nblk_bank = total // banks // bb
    rt = []
    for b, cs in per_bank.items():
        for i, xy in enumerate(cs):
            n = nblk_bank // len(cs) + (1 if i < nblk_bank % len(cs) else 0)
            rt.append((xy, [b, buf.buffer_address(), (i * bb * 7919) % wrap // bb * bb, bb, wrap, n, bb, nbuf, maxf]))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*xy), ttnn.CoreCoord(*xy)) for xy, _ in rt])
    k = ttnn.KernelDescriptor(kernel_source=_os.path.join(KDIR, "bench_bank_read.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[], runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
    cb = ttnn.CBDescriptor(total_size=nbuf * bb, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=bb)])
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    ttnn.generic_op([buf, buf], prog)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(iters):
        ttnn.generic_op([buf, buf], prog)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / iters
    ttnn.release_trace(dev, tid)
    return nblk_bank * bb * banks / dt / 1e9, dt * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--search", type=int, default=0, help="also try N random core sets per cores-per-bank count")
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    try:
        banks = dev.dram_grid_size().x
        shard = 64 << 20  # bytes per bank
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                ttnn.ShardSpec(grid, (32, shard // 64), ttnn.ShardOrientation.ROW_MAJOR))
        buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, shard // 64 * banks]), ttnn.bfloat16,
                                             ttnn.TILE_LAYOUT, dev, mem)
        asg, opt = assignments(dev, banks)
        print(f"{banks} banks, optimal workers {opt}")
        total = a.mb << 20
        # 1 core per bank (the optimal worker)
        one = {xy: b for b, xy in enumerate(opt)}
        for bb in (8192, 16384, 36864, 73728):
            for maxf in (2, 4):
                gbs, us = run(dev, buf, shard, one, total, bb, max(maxf + 1, 3), maxf, a.iters)
                print(f"1/bank optimal  block {bb // 1024:3d}K inflight {maxf}: {gbs:6.1f} GB/s ({us:.0f} us)")
        for name, full in asg.items():
            for per in (2, 4, 8, 16):
                sub = {}
                cnt = [0] * banks
                for xy, b in sorted(full.items(), key=lambda kv: (abs(kv[0][0] - opt[kv[1]][0]) + abs(kv[0][1] - opt[kv[1]][1]))):
                    if cnt[b] < per:
                        sub[xy] = b
                        cnt[b] += 1
                for bb in (16384, 36864, 73728):
                    gbs, us = run(dev, buf, shard, sub, total, bb, 3, 2, a.iters)
                    print(f"{name:4s} {per:2d}/bank block {bb // 1024:3d}K inflight 2: {gbs:6.1f} GB/s ({us:.0f} us)")
        if a.search:
            import random
            g = dev.compute_with_storage_grid_size()
            allc = [(x, y) for y in range(g.y) for x in range(g.x)]
            for per in (2, 3, 4):
                best = (0, None)
                for seed in range(a.search):
                    rnd = random.Random(seed)
                    pick = rnd.sample(allc, per * banks)
                    sub = {xy: i % banks for i, xy in enumerate(pick)}
                    gbs = max(run(dev, buf, shard, sub, total, bb, 4, mf, a.iters)[0]
                              for bb in (16384,) for mf in (2, 3))
                    if gbs > best[0]:
                        best = (gbs, sub)
                print(f"random {per}/bank best of {a.search}: {best[0]:6.1f} GB/s "
                      f"{ {b: sorted(xy for xy, bb in best[1].items() if bb == b) for b in range(banks)} }")
                for bb in (8192, 16384, 36864):
                    for mf in (2, 3):
                        gbs, _ = run(dev, buf, shard, best[1], total, bb, 4, mf, a.iters)
                        print(f"   block {bb // 1024:3d}K inflight {mf}: {gbs:6.1f} GB/s")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
