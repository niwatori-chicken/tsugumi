"""Qwen4 large-T prefill GR kernels (tsugumi/qwen4/hc.py HCKernels.pre / gmid / mix with R, doc/14) vs torch on
random data. python scripts/test_hc_prefill_kernels.py [T=256]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys

import torch
import ttnn

from tsugumi.qwen4.hc import HCKernels


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1])


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    HC, H, NA, eps = 4, 2048, 8, 1e-6
    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        k = HCKernels(dev)
        g = torch.Generator().manual_seed(0)
        up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        th = lambda t: ttnn.to_torch(t).float()
        h = (torch.randn(1, HC, T, H, generator=g) * (1 + torch.rand(1, HC, T, 1, generator=g) * 3)).bfloat16()
        o = (torch.randn(1, 1, T, H, generator=g)).bfloat16()
        w = (torch.rand(1, HC, T, 1, generator=g) * 2).bfloat16()
        # pre, no injection
        h2, R = k.pre(up(h), None, None, eps)
        rr = torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + eps)
        Rd = th(R)
        print(f"pre (no inj): R col0 pcc {pcc(Rd[..., 0], rr[..., 0]):.6f} max rel {float(((Rd[..., 0:1] - rr) / rr).abs().max()):.4f}"
              f" cols equal {bool((Rd == Rd[..., :1]).all())}  h' is h: {h2 is not None}")
        # pre with injection
        hd = up(h)
        h2, R = k.pre(hd, up(o), up(w.expand(1, HC, T, 32).contiguous()), eps)
        hr = (h.float() + w.float() * o.float())
        rr = torch.rsqrt(hr.bfloat16().float().pow(2).mean(-1, keepdim=True) + eps)
        print(f"pre (inj): h' pcc {pcc(th(h2), hr):.6f} max|d| {float((th(h2) - hr).abs().max()):.4f}; R pcc "
              f"{pcc(th(R)[..., 0], rr[..., 0]):.6f} max rel {float(((th(R)[..., 0:1] - rr) / rr).abs().max()):.4f}")
        # gmid
        Nt = NA + 1
        D = torch.randn(1, HC, T, Nt * 32, generator=g)
        r = (torch.rand(1, HC, T, 1, generator=g) + 0.5).bfloat16()
        act, inj = k.gmid(up(D, ttnn.float32), up(r.expand(1, HC, T, 32).contiguous()), NA, True, HC)
        d = (D * r.float()).sum(1, keepdim=True)  # [1,1,T,Nt*32]
        ra = torch.nn.functional.silu(d[..., :NA * 32])
        ri = 2 * torch.sigmoid(d[0, 0, :, NA * 32:NA * 32 + HC])  # [T, HC]
        ji = th(inj)  # [1,HC,T,32]
        print(f"gmid: act pcc {pcc(th(act), ra):.6f} max|d| {float((th(act) - ra).abs().max()):.4f}; inj pcc "
              f"{pcc(ji[0, :, :, 0].T, ri):.6f} cols equal {bool((ji == ji[..., :1]).all())}")
        # mix with R
        M = torch.randn(1, 1, T, HC * H, generator=g).bfloat16()
        NW = torch.randn(HC, 1, H, generator=g).expand(HC, 32, H).reshape(1, 1, HC * 32, H).bfloat16()  # rows alike
        A = k.mix(up(M), up(h), up(NW), HC, up(r.expand(1, HC, T, 32).contiguous()))
        m4 = M.float().view(T, HC, H).permute(1, 0, 2).unsqueeze(0)
        ref = (torch.sigmoid(m4) * h.float() * r.float() * NW.float().view(HC, 32, H)[:, :1].unsqueeze(0)).sum(1, keepdim=True)
        print(f"mix (R): pcc {pcc(th(A), ref):.6f} max|d| {float((th(A) - ref).abs().max()):.4f}")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
