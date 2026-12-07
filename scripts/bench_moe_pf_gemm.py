"""MoE prefill grouped GEMMs alone (tsugumi/moe_gemm.py on the bank-local weights of Qwen4-35B-A3B layer 0, doc/14):
the gate/up and down GEMMs for a T-token schedule (random router logits, + a per-expert bias of scale SKEW for an
uneven load), with the debug switches: X reads off, W reads off, compute off. Effective bandwidth from the bytes
each GEMM must move (W once per (unit, column slice), X once per column slice, Y once).
  python scripts/bench_moe_pf_gemm.py [T=2048] [--skew 1.0] [--nn-gu 16,8] [--nn-dn 32,16] [--reps 10]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import argparse
import os
import time

import numpy as np
import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.moe_gemm import MoEGemm
from tsugumi.qwen4.engine import Qwen4Engine

DRAM = ttnn.DRAM_MEMORY_CONFIG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("T", type=int, nargs="?", default=2048)
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--nn-gu", default="16")
    ap.add_argument("--nn-dn", default="32")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--modes", default="full,noX,noW,nocompute")
    a = ap.parse_args()
    T = a.T
    dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
    try:
        eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b", Precision("bfp4"),
                          "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=4096, log=lambda *x: None,
                          n_layers=1)
        m = eng.layers[0]["mlp"]
        E, I, H, k = m.E, m.I, m.H, m.k if hasattr(m, "k") else 8
        g = torch.Generator().manual_seed(0)
        lg = torch.randn(T, E, generator=g) + a.skew * torch.randn(1, E, generator=g)
        ix = lg.topk(k, dim=-1).indices.numpy()
        cnt = np.bincount(ix.reshape(-1), minlength=E)
        tiles = (cnt + 31) // 32
        toff = np.concatenate([[0], np.cumsum(tiles)[:-1]])
        Rm = -(-(T * k + 31 * E) // 32) * 32
        print(f"T={T} E={E} k={k} H={H} I={I}: rows per expert min {cnt.min()} median {int(np.median(cnt))} max "
              f"{cnt.max()}, row tiles {tiles.sum()} (useful rows {T * k / (tiles.sum() * 32):.0%})", flush=True)
        up = lambda shape, dt=ttnn.bfloat16: ttnn.from_torch(torch.randn(*shape, generator=g) * 0.5, dtype=dt,
                                                            layout=ttnn.TILE_LAYOUT, device=dev)
        X = up((1, 1, Rm, H))
        A2 = up((1, 1, Rm, I))
        al = lambda n, lay=ttnn.TILE_LAYOUT: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, n]), ttnn.bfloat16,
                                                                            lay, dev, DRAM)
        Gt, Ut, Y = al(I), al(I), al(H, ttnn.ROW_MAJOR_LAYOUT)
        wtb = 576
        nrt = int(tiles.sum())
        envs = {"full": {}, "noX": {"MOEGEMM_DBG_R": "1"}, "noW": {"MOEGEMM_DBG_R": "2"},
                "nocompute": {"MOEGEMM_SKIP": "1"}}
        for kind, nns in (("gu", a.nn_gu), ("dn", a.nn_dn)):
            for NN in (int(x) for x in nns.split(",")):
                if kind == "gu":
                    mm = MoEGemm(dev, H, 2 * I, NN=NN, RT=1, CT=4, layout=1)
                    call = lambda: mm(X, m.w_gu, Gt, mm.units(tiles, toff), Y2=Ut)
                    Kt, Nt = H // 32, 2 * I // 32
                else:
                    mm = MoEGemm(dev, I, H, NN=NN, RT=1, CT=4, layout=2)
                    call = lambda: mm(A2, m.w_dn, Y, mm.units(tiles, toff))
                    Kt, Nt = I // 32, H // 32
                units = mm.units(tiles, toff)
                wbytes = len(units) * Kt * NN * wtb
                xbytes = nrt * Kt * 2048 * (Nt // NN)
                ybytes = nrt * Nt * 2048
                for mode in a.modes.split(","):
                    for kk, vv in envs[mode].items():
                        os.environ[kk] = vv
                    call()
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    for _ in range(a.reps):
                        call()
                    ttnn.synchronize_device(dev)
                    dt = (time.perf_counter() - t0) / a.reps
                    ttnn.synchronize_device(dev)
                    th = time.perf_counter()
                    for _ in range(a.reps):  # host time of a launch (the device keeps up behind it)
                        call()
                    th = (time.perf_counter() - th) / a.reps
                    ttnn.synchronize_device(dev)
                    ts = 0.0
                    for _ in range(a.reps):  # one launch from an idle device to its end
                        ttnn.synchronize_device(dev)
                        t1 = time.perf_counter()
                        call()
                        ttnn.synchronize_device(dev)
                        ts += time.perf_counter() - t1
                    ts /= a.reps
                    print(f"   host per launch {th * 1e3:.3f} ms, idle-to-done {ts * 1e3:.3f} ms")
                    for kk in envs[mode]:
                        os.environ.pop(kk)
                    tot = wbytes + xbytes + ybytes
                    print(f"{kind} NN={NN:2d} wbuf={mm.cbs[1].total_size // (Kt * NN * wtb)} units {len(units):4d} "
                          f"{mode:9s}: {dt * 1e3:6.3f} ms  (W {wbytes / 1e6:.0f} MB, X {xbytes / 1e6:.0f} MB, "
                          f"Y {ybytes / 1e6:.0f} MB: {tot / dt / 1e9:.0f} GB/s)", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
