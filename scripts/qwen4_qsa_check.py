"""Qwen4 QSA on the device (tsugumi/qwen4/indexer.py, doc/14 step 4) against the CPU reference on a long text
(scripts/qwen4_qsa_cpu.py -> /mnt/HDD/eval/qwen4_qsa_<NAME>_{16384,32768}.pt: the sparse (QSA) and the dense path),
teacher-forced in 32-row steps (eager): per position range, argmax == CPU sparse / CPU dense, and the PPL.
  --large P: the first P tokens by the large-T prefill (chunks of 2048, the indexer's prefill path), the rest in
             32-row steps (only those rows are scored)
  QWEN4_QSA=0: dense attention on the device (for comparison)
  --idx L1,L2: record the attention input of those layers (every row) and the device's top-512 blocks of every
             16th step past 2,048; compare with the reference indexer (fp32, checkpoint weights) on the same inputs

  python scripts/qwen4_qsa_check.py [N=16384] [--name ja] [--large P]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import argparse
import json
import os
import time

os.environ.setdefault("TSUGUMI_FULL_LOGITS", "1")
import torch
import torch.nn.functional as F
import ttnn

from tsugumi.model import Precision
from tsugumi.qwen4.engine import Qwen4Engine

MODEL = "/mnt/HDD/qwen4-35b-a3b"
CACHE = "/mnt/HDD/models/qe_cache/Qwen4-35B-A3B"
RANGES = [(0, 2051), (2051, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int, nargs="?", default=16384)
    ap.add_argument("--name", default="ja")
    ap.add_argument("--large", type=int, default=0)
    ap.add_argument("--idx", default="")
    a = ap.parse_args()
    L = 16384 if a.N <= 16384 else 32768  # the CPU reference covering N tokens
    ref = torch.load(f"/mnt/HDD/eval/qwen4_qsa_{a.name}_{L}.pt")
    ids = ref["ids"][:a.N].tolist()
    N = len(ids)
    V = json.load(open(f"{MODEL}/config.json"))["text_config"]["vocab_size"]
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        t0 = time.time()
        quiet = lambda m: print(m, flush=True) if "model loaded" in m else None
        maxseq = (N + 1023) // 1024 * 1024
        eng = Qwen4Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=maxseq, log=quiet)
        eng.init_spec(4)
        eng.init_prefill(32)
        print(f"engine up in {time.time() - t0:.0f}s (QWEN4_QSA={os.environ.get('QWEN4_QSA', '1')})", flush=True)
        eng.reset_spec()
        p0, a_prev = 0, 0
        if a.large:
            eng.init_large_prefill(2048)
            t1 = time.perf_counter()
            eng.large.run(ids[:a.large], start=0, with_mtp=False)
            print(f"large prefill {a.large} tokens: {time.perf_counter() - t1:.1f}s", flush=True)
            p0, a_prev = a.large, eng._a_prev
        eng.use_T(32)
        rec = {}
        for li in [int(x) for x in a.idx.split(",") if x]:
            ix = eng.layers[li]["mix"].idx
            rec[li] = dict(x=[], sel={})

            def hook(x, sh, _f=ix.forward_spec, _r=rec[li]):
                out = _f(x, sh)
                p = _r["pos"]
                _r["x"].append(ttnn.to_torch(x).float().reshape(32, -1)[:sh.T])
                if p >= 2048 and (p // 32) % 16 == 0:
                    _r["sel"][p] = ttnn.to_torch(out).long().reshape(sh.T, -1)[:, :512]
                return out
            ix.forward_spec = hook
        nll = torch.full((N - 1,), float("nan"))
        am = torch.full((N,), -1, dtype=torch.long)
        t1 = time.perf_counter()
        for pos in range(p0, N, 32):
            chunk = ids[pos:pos + 32]
            n = len(chunk)
            eng.set_inputs_spec(chunk, pos, a_prev)
            for r in rec.values():
                r["pos"] = pos
            out = eng.forward_spec()
            lg = ttnn.to_torch(out[0]).float().reshape(32, -1)[:n, :V]
            for t in out:
                for x in (t if isinstance(t, tuple) else (t,)):
                    if x is not None:
                        ttnn.deallocate(x)
            am[pos:pos + n] = lg.argmax(-1)
            m = min(n, N - 1 - pos)
            if m > 0:
                nll[pos:pos + m] = F.cross_entropy(lg[:m], torch.tensor(ids[pos + 1:pos + 1 + m]), reduction="none")
            eng._last_snap_all = False
            a_prev = n
            if (pos // 32) % 64 == 63:
                print(f"  {pos + n} rows, {time.perf_counter() - t1:.0f}s", flush=True)
        tag = os.environ.get("QWEN4_QSA", "1")
        torch.save(dict(nll=nll, argmax=am), f"/mnt/HDD/eval/qwen4_qsa_dev_{a.name}_{N}_qsa{tag}"
                                             f"{'_large%d' % a.large if a.large else ''}.pt")
        sp, de = ref["sparse"], ref["dense"]
        print(f"{a.name}: rows {p0}..{N} in 32-row steps ({time.perf_counter() - t1:.0f}s)")
        print("range          argmax==sparse  ==dense   PPL dev  sparse   dense   (CPU sparse==dense)")
        for lo, hi in RANGES:
            lo, hi = max(lo, p0), min(hi, N)
            if hi <= lo:
                continue
            s = slice(lo, hi)
            s1 = slice(lo, min(hi, N - 1))
            ppl = lambda x: torch.exp(x[s1].mean()).item()
            print(f"{lo:6d}-{hi:6d}   {(am[s] == sp['argmax'][s]).float().mean():12.1%}  "
                  f"{(am[s] == de['argmax'][s]).float().mean():7.1%}  {ppl(nll):7.3f} {ppl(sp['nll']):7.3f} "
                  f"{ppl(de['nll']):7.3f}   ({(sp['argmax'][s] == de['argmax'][s]).float().mean():.1%})", flush=True)
        for li, r in rec.items():
            check_idx(li, torch.cat(r["x"])[:N], r["sel"], p0)
    finally:
        ttnn.close_device(dev)


def check_idx(li, x, sels, p0):
    """Reference indexer (scripts/qwen4_qsa_cpu.py: indexer) on the recorded inputs x [N, H] (rows p0..)."""
    from safetensors import safe_open

    pre = f"model.language_model.layers.{li}.self_attn.indexer."
    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    w = {}
    for n in ("index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"):
        with safe_open(f"{MODEL}/{idx[pre + n]}", "pt") as f:
            w[n] = f.get_tensor(pre + n).float()
    rms = lambda v, g: v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + g)
    N = x.shape[0] + p0
    inv = 1.0 / (json.load(open(f"{MODEL}/config.json"))["text_config"]["rope_parameters"]["rope_theta"]
                 ** (torch.arange(0, 64, 2).double() / 64))

    def rope(v, pos):
        ang = pos.double()[:, None] * inv
        c, s = torch.cat([ang.cos()] * 2, -1).float(), torch.cat([ang.sin()] * 2, -1).float()
        while c.dim() < v.dim():
            c, s = c.unsqueeze(-2), s.unsqueeze(-2)
        r = v[..., :64]
        r = r * c + torch.cat([-r[..., 32:], r[..., :32]], -1) * s
        return torch.cat([r, v[..., 64:]], -1)
    qk = x @ w["index_qk_proj.weight"].T
    raw = qk[:, 512:]
    nb = x.shape[0] // 4
    pooled = raw[: nb * 4].view(nb, 4, 128).mean(1).bfloat16().float()
    kb = rope(rms(pooled, w["k_layernorm.weight"]), torch.arange(nb) * 4)
    ov, ex = [], []
    for p, dsel in sorted(sels.items()):
        T = dsel.shape[0]
        q = rope(rms(qk[p:p + T, :512].view(T, 4, 128), w["q_layernorm.weight"]), torch.arange(p, p + T))
        sc = torch.relu(torch.einsum("thd,bd->tbh", q, kb)).sum(-1)
        for t in range(T):
            nvis = (p + t + 1) // 4
            ref = set(sc[t, :nvis].topk(min(512, nvis)).indices.tolist())
            dev = set(v for v in dsel[t].tolist() if v < nvis)
            ov.append(len(ref & dev) / len(ref))
            ex.append(len(dev) == len(ref))
    ov = torch.tensor(ov)
    print(f"layer {li} indexer vs reference on the device inputs: top-512 overlap mean {ov.mean():.4f} "
          f"min {ov.min():.4f} (rows {len(ov)}), size ok {sum(ex)}/{len(ex)}", flush=True)


if __name__ == "__main__":
    main()
