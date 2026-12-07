"""Per-op device time of the Qwen4 large-T prefill's gated residual (Qwen4LargePrefill._gr, doc/14) and of the
injection after a block (_inject): the same ops as _gr, a device synchronization after each, averaged. Then the
fused path (_gr_f: hc_pre, down, hc_gmid, up, hc_mix with 1/rms) against the old one on the same inputs
(gr_attn, inject, gr_mlp: PCC of a, of the residual after the injection), and its per-op times.
  python scripts/bench_qwen4_pf_gr.py [T=2048] [reps=10]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import torch
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
DRAM = ttnn.DRAM_MEMORY_CONFIG


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        over = dict(gdn_in="bfp8", gdn_out="bfp8", attn_qkvg="bfp8", attn_o="bfp8")
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4", **over), f"{CACHE}/bfp4", max_seq=T + 512,
                          log=lambda m: None, n_layers=2)
        eng.init_spec(4, mtp=True)
        eng.init_large_prefill(2048)
        lp = eng.large
        HC, H = lp.HC, lp.H
        gr = eng.layers[0]["gr_attn"]
        w = lp.gr[id(gr)]
        Rk = gr.Rk
        h4 = ttnn.from_torch(torch.randn(1, HC, T, H) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        o = ttnn.from_torch(torch.randn(1, 1, T, H) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        acc = {}

        def tick(name, st):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            acc[name] = acc.get(name, 0.0) + t - st[0]
            st[0] = t

        for it in range(reps + 1):
            if it == 1:
                acc.clear()
            ttnn.synchronize_device(dev)
            st = [time.perf_counter()]
            hn = ttnn.rms_norm(h4, epsilon=eng.eps, memory_config=DRAM, compute_kernel_config=lp.ck)
            tick("rms_norm [1,HC,T,H]", st)
            d4 = lp._mmx(hn, w["wd4"], dtype=ttnn.float32)
            tick("down matmul (fp32 out)", st)
            d = lp._sum_streams(d4, T)
            tick("sum streams (slices+adds)", st)
            act = ttnn.silu(ttnn.slice(d, (0, 0, 0, 0), (1, 1, T, Rk), memory_config=DRAM), memory_config=DRAM)
            act = ttnn.typecast(act, ttnn.bfloat16)
            tick("slice+silu+typecast", st)
            g = ttnn.slice(d, (0, 0, 0, Rk), (1, 1, T, Rk + HC), memory_config=DRAM)
            g = ttnn.typecast(ttnn.multiply(ttnn.sigmoid(g, memory_config=DRAM), 2.0, memory_config=DRAM),
                              ttnn.bfloat16)
            inj = ttnn.concat([ttnn.slice(g, (0, 0, 0, s), (1, 1, T, s + 1), memory_config=DRAM) for s in range(HC)],
                              dim=1, memory_config=DRAM)
            tick("inj weights (slices+concat)", st)
            m = lp._mmx(act, gr.wu)
            tick("up matmul", st)
            a = eng.cx.kern.mix(m, hn, gr.nw, HC)
            tick("hc_mix", st)
            oi = ttnn.multiply(inj, o, memory_config=DRAM)
            tick("inject: multiply", st)
            out = ttnn.add(h4, oi, memory_config=DRAM)
            tick("inject: add", st)
            for t in (hn, d4, d, act, g, inj, m, a, oi, out):
                ttnn.deallocate(t)
        tot = sum(acc.values()) / reps
        print(f"T={T} HC={HC} H={H} Rk={Rk}: GR + inject {tot * 1e3:.2f} ms (synchronized per op)")
        for k, v in acc.items():
            print(f"  {k:30s} {v / reps * 1e3:7.3f} ms")

        # ---- fused vs old
        g2 = eng.layers[0]["gr_mlp"]
        th = lambda t: ttnn.to_torch(t).float()
        pcc = lambda x, y: float(torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1])
        a1, i1 = lp._gr(gr, h4, T)
        hb = lp._inject(h4, o, i1)
        a2, i2 = lp._gr(g2, hb, T)
        f1, j1, hf = lp._gr_f(gr, h4, T, None)
        f2, j2, hf2 = lp._gr_f(g2, hf, T, (o, j1))
        print(f"fused vs old: a(gr_attn) pcc {pcc(th(a1), th(f1)):.6f}, h after inject pcc {pcc(th(hb), th(hf2)):.6f} "
              f"max|d| {float((th(hb) - th(hf2)).abs().max()):.4f}, a(gr_mlp) pcc {pcc(th(a2), th(f2)):.6f}, "
              f"inj pcc {pcc(th(i2)[..., 0], th(j2)[..., 0]):.6f}")
        k = eng.cx.kern
        acc.clear()
        for it in range(reps + 1):
            if it == 1:
                acc.clear()
            ttnn.synchronize_device(dev)
            st = [time.perf_counter()]
            h2, R = k.pre(h4, o, j1, eng.eps)
            tick("hc_pre (inject + 1/rms)", st)
            d4 = lp._mmx(h2, w["wd4"], dtype=ttnn.float32)
            tick("down matmul (fp32 out)", st)
            act, inj = k.gmid(d4, R, Rk // 32, True, HC)
            tick("hc_gmid", st)
            m = lp._mmx(act, gr.wu)
            tick("up matmul", st)
            a = k.mix(m, h2, gr.nw, HC, R)
            tick("hc_mix (x 1/rms)", st)
            for t in (h2, R, d4, act, inj, m, a):
                ttnn.deallocate(t)
        tot = sum(acc.values()) / reps
        print(f"fused GR + inject {tot * 1e3:.2f} ms (synchronized per op)")
        for k_, v in acc.items():
            print(f"  {k_:30s} {v / reps * 1e3:7.3f} ms")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
