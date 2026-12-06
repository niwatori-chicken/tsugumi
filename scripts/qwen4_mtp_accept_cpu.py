"""Qwen4-35B-A3B MTP on CPU (fp32): the draft formula (vLLM qwen4_exp/nvidia/mtp.py) and its greedy acceptance,
estimated with teacher forcing as in scripts/mtp_accept_cpu.py (doc/12), on the golden data of scripts/qwen4_ref.py.

  python scripts/qwen4_mtp_accept_cpu.py [K=3] [--norm joint|stream] [--kv engine|same]
Saves the drafts (joint norm, engine K/V) to /mnt/HDD/eval/qwen4_mtp_ref_384.pt for scripts/qwen4_check.py --mtp.

MTP pass i (i = 1..K), row t (position t+i, input token x[t+i]):
  e   = fc_embedding(RMS(embed(x[t+i])) (1 + w_e))                                    [H]
  hn  = RMS over all HC*H values of the multi-stream h (1 + w_h)   (--norm stream: per stream, llama.cpp)
  h'  = fc_hidden(hn_s) + e  for every stream s   (prev_block_output = e, prev_injection = None)
  h'' = the MTP decoder layer (gated residual -> attention -> inject -> gated residual -> MoE -> inject)
  draft = argmax lm_head(hyper_connection_mixer(h''));  the next pass takes h'' (the pre-mixer multi stream).
Pass 1 takes h = the main model's residual after its last layer (pre-mixer). Dense attention (exact <= 2,051).
Attention as in the engine (--kv engine, default): pass i at row t sees the pass-1 K/V of rows 0..t (the verified
prefix's MTP cache) and its own chain's pass-2..i entries of row t; --kv same: pass i sees pass-i K/V of rows 0..t
(the approximation of scripts/mtp_accept_cpu.py)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import sys
import time

import torch
import torch.nn.functional as F

from tsugumi.qwen4.ref import LM, Ref, Weights, sub

MODEL = "/mnt/HDD/qwen4-35b-a3b"
REF = "/mnt/HDD/eval/qwen4_ref_384.pt"


def main():
    args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] not in ("--norm", "--kv")]
    K = int(args[0]) if args else 3
    kvmode = sys.argv[sys.argv.index("--kv") + 1] if "--kv" in sys.argv else "engine"
    norms = [sys.argv[sys.argv.index("--norm") + 1]] if "--norm" in sys.argv else ["joint", "stream"]
    W = Weights(MODEL)
    R = Ref(W)
    H, HC = R.H, R.HC
    t0 = time.time()
    m = W("mtp.")
    emb = W(LM + "embed_tokens.")["weight"]
    lm = W("lm_head.")["weight"]
    lw = sub(m, "layers.0.")
    print(f"weights {time.time() - t0:.0f}s", flush=True)
    ref = torch.load(REF)

    c = W.cfg
    NH, NKV, HD = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    aw = sub(lw, "self_attn.")

    def attn(x, i, cache):
        """x [n, H] rows t = 0..n-1 of pass i (position t+i). cache: list of (k, v) of passes 1..i-1 (row t)."""
        n = x.shape[0]
        cos, sin = R.cos_sin(n + i)
        cos, sin = cos[i:, None], sin[i:, None]
        q, gate = (x @ aw["q_proj.weight"].T).view(n, NH, 2 * HD).chunk(2, -1)
        q = R.rope(R.rms(q, aw["q_norm.weight"]), cos, sin)
        k = R.rope(R.rms((x @ aw["k_proj.weight"].T).view(n, NKV, HD), aw["k_norm.weight"]), cos, sin)
        v = (x @ aw["v_proj.weight"].T).view(n, NKV, HD)
        cache.append((k, v))
        rep = NH // NKV
        qh = q.transpose(0, 1)  # [NH, n, HD]
        if kvmode == "same" or i == 1:
            kk, vv = k, v
            o = F.scaled_dot_product_attention(qh, kk.repeat_interleave(rep, 1).transpose(0, 1),
                                               vv.repeat_interleave(rep, 1).transpose(0, 1), is_causal=True,
                                               scale=HD ** -0.5)
        else:
            k1, v1 = cache[0]  # pass-1 rows: row s at position s+1; visible to row t: s <= t+i-1-1 -> s <= t
            n1 = k1.shape[0]
            K1 = k1[:n].repeat_interleave(rep, 1).transpose(0, 1)  # [NH, n, HD] (rows 0..n-1)
            V1 = v1[:n].repeat_interleave(rep, 1).transpose(0, 1)
            sc = (qh @ K1.transpose(1, 2)) * HD ** -0.5  # [NH, n, n]
            sc = sc.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
            ex = torch.stack([kj[:n] for kj, _ in cache[1:]], 2).repeat_interleave(rep, 1)  # [n, NH, i-1, HD]
            exv = torch.stack([vj[:n] for _, vj in cache[1:]], 2).repeat_interleave(rep, 1)
            sd = (q.unsqueeze(2) * ex).sum(-1).transpose(0, 1) * HD ** -0.5  # [NH, n, i-1]
            p = torch.softmax(torch.cat([sc, sd], -1), -1)
            o = p[..., :n] @ V1 + (p[..., n:].unsqueeze(-1) * exv.transpose(0, 1)).sum(2)
        o = o.transpose(0, 1).reshape(n, NH * HD) * torch.sigmoid(gate.reshape(n, NH * HD))
        return o @ aw["o_proj.weight"].T

    def mtp_pass(h_in, tok, i, norm, cache):
        n = len(tok)
        e = R.rms(emb[tok], m["pre_fc_norm_embedding.weight"]) @ m["fc_embedding.weight"].T
        hn = R.rms(h_in, m["pre_fc_norm_hidden.weight"], None if norm == "joint" else H)
        h = (hn.view(n, HC, H) @ m["fc_hidden.weight"].T + e[:, None]).flatten(-2)
        a, inj = R.gated_residual(h, sub(lw, "attn_hyper_connection."))
        h = R.inject(h, attn(a, i, cache), inj)
        a, inj = R.gated_residual(h, sub(lw, "mlp_hyper_connection."))
        h = R.inject(h, R.moe(a, sub(lw, "mlp.")), inj)
        y = R.gated_residual(h, sub(m, "hyper_connection_mixer."), combine=False)
        return h, (y @ lm.T).argmax(-1)

    save = {}
    for norm in norms:
        tot = [0, 0, [[0, 0] for _ in range(K)]]
        for name, r in ref.items():
            x = torch.as_tensor(r["ids"])
            pred = torch.as_tensor(r["argmax"])
            N = len(x)
            h_in = r["h"][-1].float()
            drafts, cache = [], []
            with torch.no_grad():
                for i in range(1, K + 1):
                    n = N - i
                    h_in, d = mtp_pass(h_in[:n], x[i:i + n], i, norm, cache)
                    drafts.append(d)  # row t: draft for position t+i+1
            if norm == "joint" and kvmode == "engine":
                save[name] = drafts
            steps, acc, pos = 0, 0, [[0, 0] for _ in range(K)]
            for t in range(0, N - 1 - K):
                if x[t + 1] != pred[t]:
                    continue
                steps += 1
                for i in range(1, K + 1):
                    pos[i - 1][1] += 1
                    if drafts[i - 1][t] != pred[t + i]:
                        break
                    pos[i - 1][0] += 1
                    acc += 1
                    if x[t + i + 1] != pred[t + i]:
                        break
            print(f"kv {kvmode} norm {norm:6s} {name:8s} steps {steps:4d}  drafts/step {acc / max(steps, 1):.2f}  " +
                  " / ".join(f"{a / max(b, 1):.2f}" for a, b in pos), flush=True)
            tot[0] += steps
            tot[1] += acc
            for k in range(K):
                tot[2][k][0] += pos[k][0]
                tot[2][k][1] += pos[k][1]
        print(f"kv {kvmode} norm {norm:6s} all      steps {tot[0]:4d}  drafts/step {tot[1] / tot[0]:.2f}  " +
              " / ".join(f"{a / max(b, 1):.2f}" for a, b in tot[2]), f"({time.time() - t0:.0f}s)", flush=True)
    if save:
        torch.save(save, REF.replace("qwen4_ref_", "qwen4_mtp_ref_"))  # drafts[i][t]: pass i+1, row t

if __name__ == "__main__":
    main()
