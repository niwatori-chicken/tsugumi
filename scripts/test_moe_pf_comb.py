"""MoE prefill routed experts (tsugumi/moe.py MoEDecode._routed_c): the fused combine (row-major down GEMM output +
kernels/moe_pf_comb_*.cpp) against the old path (TSUGUMI_MOE_PF_COMB=0), and the row-major down GEMM output against
the tiled one. Layer 0 of Qwen4-35B-A3B, random h and router logits.
  python scripts/test_moe_pf_comb.py [T=2048]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys

import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine


def pcc(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
    try:
        eng = Qwen4Engine(dev, "/mnt/HDD/qwen4-35b-a3b", Precision("bfp4"),
                          "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B/bfp4", max_seq=4096, log=lambda *a: None, n_layers=1)
        m = eng.layers[0]["mlp"]
        g = torch.Generator().manual_seed(0)
        h = torch.randn(1, 1, T, m.H, generator=g) * 0.5
        lg = torch.randn(1, 1, T, m.E, generator=g) * 2
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        # the down GEMM alone: tiled vs row-major output
        import numpy as np
        E, I, H = m.E, m.I, m.H
        tiles = np.zeros(E, dtype=np.int64)
        tiles[:16] = 2
        toff = np.concatenate([[0], np.cumsum(tiles)[:-1]])
        Rm = int(tiles.sum()) * 32
        A = torch.randn(1, 1, Rm, I, generator=g)
        Ad = up(A)
        Yt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                            ttnn.DRAM_MEMORY_CONFIG)
        Yr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Rm, H]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev,
                                            ttnn.DRAM_MEMORY_CONFIG)
        u = m.mm_dn.units(tiles, toff)
        m.mm_dn(Ad, m.w_dn, Yt, u)
        m.mm_dn(Ad, m.w_dn, Yr, u)
        yt, yr = ttnn.to_torch(Yt).float().reshape(Rm, H), ttnn.to_torch(Yr).float().reshape(Rm, H)
        print(f"down GEMM row-major vs tiled: PCC {pcc(yt, yr):.6f}, max diff {float((yt - yr).abs().max()):.4f}")
        d = (yt - yr).abs() > 1e-2
        print("  rows off", int(d.any(1).sum()), d.any(1).nonzero().flatten()[:10].tolist(),
              "cols off", int(d.any(0).sum()), d.any(0).nonzero().flatten()[:40].tolist())
        # the combine alone on synthetic rows
        k = m.k
        Y2 = torch.randn(Rm, H, generator=g).to(torch.bfloat16)
        pos = torch.randint(0, Rm, (T, k), generator=g)
        wts = torch.softmax(torch.randn(T, k, generator=g), -1).to(torch.bfloat16)
        if os.environ.get("SIMPLE") == "1":  # every slot = row t, weights 1/k: out = Y[t]
            pos = torch.arange(T).view(T, 1).repeat(1, k)
            wts = torch.full((T, k), 1.0 / k).to(torch.bfloat16)
        tbl = torch.zeros(T, 2 * k, dtype=torch.int64)
        tbl[:, :k] = pos
        tbl[:, k:] = wts.view(torch.int16).to(torch.int64) & 0xFFFF
        Yd = ttnn.from_torch(Y2.reshape(1, 1, Rm, H), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        Td = ttnn.from_torch(tbl.to(torch.int32).reshape(T, 2 * k), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=dev)
        o = ttnn.to_torch(m._pf_combine(Yd, Td, T)).float().reshape(T, H)
        ref = (Y2.float()[pos] * wts.float()[:, :, None]).sum(1)
        print(f"combine alone: PCC {pcc(ref, o):.6f}, max diff {float((ref - o).abs().max()):.4f}")
        terms = Y2.float()[pos] * wts.float()[:, :, None]  # [T, k, H]
        for name, alt in (("no weights", Y2.float()[pos].sum(1)), ("slot 0 only", terms[:, 0]),
                          ("last slot only", terms[:, -1]), ("slots 0+last", terms[:, 0] + terms[:, -1]),
                          ("products of 0..3", terms[:, :4].sum(1)), ("4..7", terms[:, 4:].sum(1))):
            print(f"  vs {name}: PCC {pcc(alt, o):.4f}")
        if os.environ.get("SIMPLE") == "1":
            print("ref[0,:8]", ref[0, :8].tolist(), "\nout[0,:8]", o[0, :8].tolist(), "\nout[1,:8]", o[1, :8].tolist())
            for r in (0, 1, 8):
                j = [int(((Y2.float() - o[r]).abs().sum(1)).argmin())]
                print(f"  out row {r} closest to Y row", j)
        d = (ref - o).abs() > 0.05
        print("  rows off", int(d.any(1).sum()), d.any(1).nonzero().flatten()[:10].tolist(),
              "cols off", int(d.any(0).sum()), d.any(0).nonzero().flatten()[:40].tolist())
        outs = {}
        for v in ("0", "1"):
            os.environ["TSUGUMI_MOE_PF_COMB"] = v
            hd, ld = up(h), up(lg)
            o = m._routed_c(hd, ld)
            outs[v] = ttnn.to_torch(o).float().reshape(T, m.H)
        import time
        for v in ("0", "1"):  # wall time of the routed experts (host schedule included)
            os.environ["TSUGUMI_MOE_PF_COMB"] = v
            hd, ld = up(h), up(lg)
            for i in range(4):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                o = m._routed_c(hd, ld)
                ttnn.synchronize_device(dev)
                dt = time.perf_counter() - t0
                ttnn.deallocate(o)
            print(f"MOE_PF_COMB={v}: _routed_c {dt * 1e3:.2f} ms")
        os.environ["TSUGUMI_MOE_PF_PROF"] = "1"
        for v in ("0", "1"):
            os.environ["TSUGUMI_MOE_PF_COMB"] = v
            m.pf_prof = {}
            for i in range(3):
                o = m._routed_c(up(h), up(lg))
                ttnn.deallocate(o)
            print(f"COMB={v} stages (ms, mean of 3):", {k_: round(v_ / 3 * 1e3, 2) for k_, v_ in m.pf_prof.items()})
        os.environ["TSUGUMI_MOE_PF_PROF"] = "0"
        a, b = outs["0"], outs["1"]
        print(f"T={T}: PCC {pcc(a, b):.6f}, max abs diff {float((a - b).abs().max()):.4f}, |ref| {float(a.abs().mean()):.4f}")
        bad = ((a - b).abs().max(dim=1).values > 0.1 * a.abs().max()).nonzero().flatten()
        print("rows off:", len(bad), bad[:20].tolist())
        if len(bad):
            col = ((a[bad[0]] - b[bad[0]]).abs() > 0.1 * a.abs().max()).nonzero().flatten()
            print("cols off in the first:", len(col), col[:20].tolist())
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
