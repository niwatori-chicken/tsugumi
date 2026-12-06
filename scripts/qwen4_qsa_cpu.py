"""Qwen4-35B-A3B on CPU, one layer at a time (doc/14): how the Qwen Sparse Attention (QSA) indexer selects blocks
on a long text, and what dense attention instead of QSA does to the output (the long-context prefill question).

  python scripts/qwen4_qsa_cpu.py NAME [T=16384]       NAME: ja (doc/11+12+08) | en (wikitext-103 train)
  python scripts/qwen4_qsa_cpu.py NAME [T] --kv bf16,bfp8,e4m3,e4m3s,k16v8s
      KV-cache precision instead (doc/14, QSA step 3): one sparse (QSA) path per format, the attention K / V
      rounded after RoPE; PPL per position range, NLL change and argmax agreement against the first format.
      bf16 | bfp8 (16-element blocks with a shared exponent, 7-bit mantissa: the device's tile format) | e4m3 (no
      scale) | e4m3s (FP8 e4m3 with an fp32 scale per 128 elements) | k16v8s (K bf16, V e4m3s)

Two paths run through the 40 layers side by side:
  sparse: the reference semantics (each query attends its top-512 4-token blocks + the incomplete tail block)
  dense : causal full attention in every attention layer (the indexer ignored)
Per attention layer (sparse path inputs) it records, for queries past 2,051 tokens:
  - 32-token KV tiles touched per query, unions over 32 / 256 consecutive queries (vs. dense tile count)
  - where the selected blocks are (recent window, first block, distance histogram)
  - dense-softmax mass on the selected tokens, relative error of the attention output (sparse vs dense)
  - selection overlap when q / block keys / scores are rounded to bf16 (device-like precision)
  - overlap of the selections of query t and t+1, t+32
At the end: per-token NLL and greedy argmax of both paths (agreement, PPL by position range).
Output: /mnt/HDD/eval/qwen4_qsa_<NAME>_<T>.pt and a printed summary. Reference: transformers 5.23 qwen4_exp."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_chunk_gated_delta_rule

MODEL = "/mnt/HDD/qwen4-35b-a3b"
NAME = sys.argv[1] if len(sys.argv) > 1 else "ja"
T = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
KV = sys.argv[sys.argv.index("--kv") + 1].split(",") if "--kv" in sys.argv else None
OUT = f"/mnt/HDD/eval/qwen4_qsa_{NAME}_{T}{'_kv' if KV else ''}.pt"
torch.set_num_threads(16)

cfg = json.load(open(f"{MODEL}/config.json"))["text_config"]
H, HC, EPS = cfg["hidden_size"], cfg["hc_count"], cfg["rms_norm_eps"]
EOS = cfg["eos_token_id"]
NB_TOP = cfg["indexer_budget"] // cfg["indexer_compress_ratio"]  # 512 blocks
CR = cfg["indexer_compress_ratio"]  # 4
DENSE_LIMIT = cfg["indexer_budget"] + CR - 1  # up to here every visible token is selected
WMAP = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]


def tensors(prefix, skip=None):
    sd = {}
    for f in sorted({f for k, f in WMAP.items() if k.startswith(prefix)}):
        with safe_open(f"{MODEL}/{f}", "pt") as h:
            for k in h.keys():
                if k.startswith(prefix) and not (skip and skip in k):
                    t = h.get_tensor(k)
                    sd[k[len(prefix):]] = t.float() if t.is_floating_point() else t
    return sd


def rms(x, w, group=None, one_plus=True):
    sh = x.shape
    if group:
        x = x.reshape(*sh[:-1], -1, group)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    x = x.reshape(sh)
    return x * ((1 + w) if one_plus else w)


# ---------------------------------------------------------------- text
def load_text():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{MODEL}/tokenizer-compat/tokenizer.json")
    if NAME == "ja":
        d = "/home/ni/Documents/tt_infer/doc/"
        s = "".join(open(d + f).read() for f in ["11-b1-qwen38-27b-engine.md", "12-moe-port-hypotheses.md",
                                                  "08-moe-offload-thought-experiment.md", "07-plamo3-decode-profiling.md"])
    else:
        import pyarrow.parquet as pq
        tb = pq.read_table("/mnt/HDD/eval/corpus/wikitext-103-raw-v1/train-00000-of-00002.parquet")
        s = "".join(tb.column("text").to_pylist()[:6000])
    ids = tok.encode(s).ids
    assert len(ids) >= T, len(ids)
    return torch.tensor(ids[:T])


# ---------------------------------------------------------------- PLE (n-gram embedding, layer 1)
def ngram_ids(ids, mult, sizes, offs):
    hist = torch.cat([torch.full((2,), EOS, dtype=torch.long), ids.long()])
    sh = [hist[2 - s: len(hist) - s] for s in range(3)]  # shift 0,1,2 (no EOS inside the text)
    blocks = []
    for n in (2, 3):
        mixed = sh[0] * mult[0]
        for p in range(1, n):
            mixed = torch.bitwise_xor(mixed, sh[p] * mult[p])
        a, b = (n - 2) * 8, (n - 1) * 8
        blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes[a:b].view(1, -1)) + offs[a:b].view(1, -1))
    return torch.cat(blocks, -1)  # [T, 16]


def ngram_rows(rows):
    """rows [T,16] global row ids -> [T, 2048] fp32, reading each 1.25M-row shard once (the table is 41GB)."""
    cache = f"/mnt/HDD/eval/qwen4_ngram_{NAME}_{T}.pt"
    if os.path.exists(cache):
        return torch.load(cache)
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    n_sh = 128
    with safe_open(f"{MODEL}/{WMAP[pre + '0.weight']}", "pt") as h:
        per = h.get_slice(pre + "0.weight").get_shape()[0]
    out = torch.zeros(rows.numel(), 128)
    flat = rows.flatten()
    t0 = time.time()
    for s in range(n_sh):
        k = f"{pre}{s}.weight"
        sel = ((flat >= s * per) & (flat < (s + 1) * per)).nonzero().flatten()
        if sel.numel() == 0:
            continue
        with safe_open(f"{MODEL}/{WMAP[k]}", "pt") as h:
            w = h.get_tensor(k)
        out[sel] = w[flat[sel] - s * per].float()
        if s % 16 == 0:
            print(f"  ngram shard {s}/{n_sh} {time.time()-t0:.0f}s", flush=True)
    out = out.view(rows.shape[0], 16 * 128)
    torch.save(out, cache)
    return out


def ple(h, emb, w):
    k = rms(emb @ w["key_proj.weight"].T, w["norm_key.weight"], H).view(-1, HC, H)
    v = emb @ w["value_proj.weight"].T
    q = rms(h, w["norm_query.weight"], H).view(-1, HC, H)
    g = (k * q).sum(-1, keepdim=True) / math.sqrt(H)
    g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    gv = (torch.sigmoid(g) * v.unsqueeze(1)).flatten(-2)  # [T, 8192]
    gn = rms(gv, w["norm_conv.weight"], H)
    x = F.pad(gn.T.unsqueeze(0), (9, 0))
    c = F.silu(F.conv1d(x, w["conv1d.weight"], groups=HC * H, dilation=3))[0].T
    return gv + c


# ---------------------------------------------------------------- blocks
def gated_residual(h, w, combine=True):
    hn = rms(h, w["hc_norm.weight"], H)
    m = torch.sigmoid(F.silu(hn @ w["input_mix_weight_down.weight"].T / HC) @ w["input_mix_weight_up.weight"].T)
    a = (m.view(-1, HC, H) * hn.view(-1, HC, H)).mean(1)
    if not combine:
        return a
    inj = 2 * torch.sigmoid(hn @ w["block_inject_weight.weight"].T / HC)
    return a, inj


def inject(h, o, inj):
    return h + (o.unsqueeze(1) * inj.unsqueeze(-1)).flatten(-2)


def moe(x, w):
    logits = x @ w["gate.weight"].T
    p = torch.softmax(logits, -1)
    tv, ti = p.topk(8, -1)
    tv = tv / tv.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    gu, dn = w["experts.gate_up_proj"], w["experts.down_proj"]
    for e in ti.unique().tolist():
        r, kpos = (ti == e).nonzero(as_tuple=True)
        g, u = (x[r] @ gu[e].T).chunk(2, -1)
        out.index_add_(0, r, (F.silu(g) * u) @ dn[e].T * tv[r, kpos, None])
    se = (F.silu(x @ w["shared_expert.gate_proj.weight"].T) * (x @ w["shared_expert.up_proj.weight"].T)) \
        @ w["shared_expert.down_proj.weight"].T
    return out + torch.sigmoid(x @ w["shared_expert_gate.weight"].T) * se


def gdn(x, w):
    Tn = x.shape[0]
    qkv = x @ w["in_proj_qkv.weight"].T
    qkv = F.silu(F.conv1d(F.pad(qkv.T.unsqueeze(0), (3, 0)), w["conv1d.weight"], groups=qkv.shape[1]))[0].T
    q, k, v = qkv.split([2048, 2048, 4096], -1)
    q, k, v = q.view(1, Tn, 16, 128), k.view(1, Tn, 16, 128), v.view(1, Tn, 32, 128)
    z = (x @ w["in_proj_z.weight"].T).view(Tn, 32, 128)
    beta = torch.sigmoid(x @ w["in_proj_b.weight"].T).unsqueeze(0)
    g = (-w["A_log"].exp() * F.softplus(x @ w["in_proj_a.weight"].T + w["dt_bias"])).unsqueeze(0)
    q, k = q.repeat_interleave(2, 2), k.repeat_interleave(2, 2)
    o, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    o = o[0]  # [T, 32, 128]
    o = rms(o, w["norm.weight"], one_plus=False) * torch.sigmoid(z)  # Qwen4: sigmoid output gate
    return o.reshape(Tn, 4096) @ w["out_proj.weight"].T


INV = 1.0 / (cfg["rope_parameters"]["rope_theta"] ** (torch.arange(0, 64, 2).float() / 64))
POS = torch.arange(T).float()
ANG = torch.outer(POS, INV)
COS, SIN = torch.cat([ANG.cos()] * 2, -1), torch.cat([ANG.sin()] * 2, -1)  # [T, 64]


def rope(x, cos, sin):  # x [..., D], rotary on the first 64 dims; cos/sin broadcastable to x[..., :64]
    r, p = x[..., :64], x[..., 64:]
    r = r * cos + torch.cat([-r[..., 32:], r[..., :32]], -1) * sin
    return torch.cat([r, p], -1)


def bf(x):
    return x.to(torch.bfloat16).float()


def bfp8(x):
    """Block float: 16 consecutive values (along the last dim) share the exponent of the largest; 7-bit mantissa."""
    sh = x.shape
    g = x.reshape(-1, 16)
    e = torch.floor(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-30)))
    step = torch.exp2(e - 6)
    return (torch.round(g / step).clamp(-127, 127) * step).reshape(sh)


def e4m3(x, block=None):
    if block is None:
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    sh = x.shape
    g = x.reshape(-1, block)
    sc = (g.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30)
    return ((g / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc).reshape(sh)


def kv_round(k, v, fmt):
    f = {"bf16": bf, "bfp8": bfp8, "e4m3": e4m3, "e4m3s": lambda t: e4m3(t, 128)}
    if fmt == "k16v8s":
        return bf(k), e4m3(v, 128)
    return f[fmt](k), f[fmt](v)


def indexer(x, w, stats):
    """Selection mask [T, T] (bool, causal) of the reference, plus statistics. Also a bf16-rounded variant."""
    qk = x @ w["indexer.index_qk_proj.weight"].T
    qi = rms(qk[:, :512].view(T, 4, 128), w["indexer.q_layernorm.weight"])
    qi = rope(qi, COS[:, None], SIN[:, None])
    raw = qk[:, 512:]
    nb = T // CR
    pooled = bf(raw[: nb * CR].view(nb, CR, 128).mean(1))  # reference casts the mean back to bf16
    kb = rms(pooled, w["indexer.k_layernorm.weight"])
    kb = rope(kb, COS[0::CR][:nb], SIN[0::CR][:nb])
    sel = torch.zeros(T, nb, dtype=torch.bool)
    sel16 = torch.zeros(T, nb, dtype=torch.bool)
    tpos = torch.arange(T)
    nvis = (tpos + 1) // CR
    C = 512
    for s in range(0, T, C):
        e = min(s + C, T)
        sc = torch.relu(torch.einsum("thd,bd->tbh", qi[s:e], kb)).sum(-1) / math.sqrt(128)
        sc16 = bf(torch.relu(torch.einsum("thd,bd->tbh", bf(qi[s:e]), bf(kb))).sum(-1) / math.sqrt(128))
        vis = torch.arange(nb)[None, :] < nvis[s:e, None]
        for S, out in ((sc, sel), (sc16, sel16)):
            S = S.masked_fill(~vis, float("-inf"))
            k = min(NB_TOP, int(nvis[e - 1]))
            if k == 0:
                continue
            tv, idx = S.topk(min(k + 1, S.shape[1]), -1)
            if out is sel and stats is not None and k == NB_TOP:
                big = nvis[s:e] > NB_TOP
                kth, nxt = tv[big, k - 1], tv[big, k]
                stats.setdefault("kth_zero", []).append((kth <= 0).float())
                stats.setdefault("kth_gap", []).append(((kth - nxt) / kth.abs().clamp_min(1e-9)))
                stats.setdefault("kth_val", []).append(kth)
            idx = idx[:, :k]
            m = torch.zeros_like(vis)
            m.scatter_(1, idx, True)
            out[s:e] = m & vis
    # rows with fewer than 512 visible blocks select all of them (topk over -inf picked some invisible ones above)
    small = nvis <= NB_TOP
    sel[small] = (torch.arange(nb)[None, :] < nvis[small, None])
    sel16[small] = sel[small]
    # token mask: selected blocks + tail
    tok = sel.repeat_interleave(CR, 1)
    tok = F.pad(tok, (0, T - tok.shape[1]))
    tail = (tpos[None, :] >= (nvis * CR)[:, None]) & (tpos[None, :] <= tpos[:, None])
    tok = tok | tail
    if stats is not None:
        for key in ("kth_zero", "kth_gap", "kth_val"):
            if key in stats:
                stats[key] = torch.cat(stats[key])
        selection_stats(sel, sel16, nvis, stats)
    return tok


def selection_stats(sel, sel16, nvis, st):
    q0 = DENSE_LIMIT + 1  # queries whose selection is a real top-512
    q0 = (q0 + 255) // 256 * 256
    S = sel[q0:]
    n = S.shape[0]
    nb = S.shape[1]
    tiles = S.view(n, nb // 8, 8).any(-1)  # 32-token tiles (8 blocks)
    st["tiles_per_query"] = tiles.sum(-1).float()
    ctx_tiles = ((torch.arange(q0, q0 + n) + 1 + 31) // 32).float()
    st["dense_tiles_per_query"] = ctx_tiles
    for g in (4, 8, 16, 32, 256):
        Sg = S[: n // g * g].view(n // g, g, nb).any(1)
        st[f"union{g}_blocks"] = Sg.sum(-1).float()
        st[f"union{g}_tiles"] = Sg.view(n // g, nb // 8, 8).any(-1).sum(-1).float()
        st[f"dense{g}_tiles"] = ctx_tiles[g - 1:: g][: n // g]
    # where: distance of each selected block from the query (in tokens)
    qpos = torch.arange(q0, q0 + n)
    bpos = torch.arange(nb) * CR
    dist = (qpos[:, None] - bpos[None, :]).float()
    d = dist[S]
    edges = torch.tensor([0, 64, 256, 1024, 4096, 16384, 1 << 30]).float()
    st["dist_hist"] = torch.histc(torch.bucketize(d, edges).float(), bins=len(edges) - 1, min=1, max=len(edges) - 1) / n
    st["first_block_rate"] = S[:, 0].float().mean()
    last = (dist < 256) & (dist >= 0)  # blocks fully in the last 256 tokens
    st["recent256_coverage"] = ((S & last).sum(-1).float() / last.sum(-1).clamp_min(1)).mean()
    # contiguous runs of selected blocks (how clustered)
    runs = (S[:, 1:] & ~S[:, :-1]).sum(-1) + S[:, 0].long()
    st["runs_per_query"] = runs.float()
    # bf16 overlap, temporal stability
    S16 = sel16[q0:]
    st["bf16_overlap"] = ((S & S16).sum(-1).float() / S.sum(-1).float())
    st["overlap_t1"] = ((S[1:] & S[:-1]).sum(-1).float() / S[1:].sum(-1).float())
    st["overlap_t32"] = ((S[32:] & S[:-32]).sum(-1).float() / S[32:].sum(-1).float())
    st["q0"] = q0


def attention(x, w, tokmask, stats=None, kv=None):
    """tokmask None: causal dense. Otherwise [T,T] bool selection (already causal). kv: KV format (kv_round).
    Returns o_proj output."""
    q, gate = (x @ w["q_proj.weight"].T).view(T, 16, 512).chunk(2, -1)
    gate = gate.reshape(T, 4096)
    q = rms(q, w["q_norm.weight"])
    k = rms((x @ w["k_proj.weight"].T).view(T, 2, 256), w["k_norm.weight"])
    v = (x @ w["v_proj.weight"].T).view(T, 2, 256)
    q, k = rope(q, COS[:, None], SIN[:, None]), rope(k, COS[:, None], SIN[:, None])
    if kv is not None:
        k, v = kv_round(k, v, kv)
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)  # [h, T, 256]
    out = torch.empty(16, T, 256)
    mass, err = [], []
    C = 256
    for s in range(0, T, C):
        e = min(s + C, T)
        causal = torch.arange(e)[None, :] <= torch.arange(s, e)[:, None]
        for kvh in range(2):
            qh = q[kvh * 8:(kvh + 1) * 8, s:e]  # [8, C, 256]
            sc = qh @ k[kvh, :e].T / 16.0  # [8, C, e]
            pd = torch.softmax(sc.masked_fill(~causal, float("-inf")), -1)
            if tokmask is None:
                out[kvh * 8:(kvh + 1) * 8, s:e] = pd @ v[kvh, :e]
                continue
            m = tokmask[s:e, :e]
            ps = torch.softmax(sc.masked_fill(~m, float("-inf")), -1)
            os_ = ps @ v[kvh, :e]
            out[kvh * 8:(kvh + 1) * 8, s:e] = os_
            if stats is not None and s >= stats["q0"]:
                od = pd @ v[kvh, :e]
                mass.append((pd * m).sum(-1).flatten())
                err.append(((os_ - od).norm(dim=-1) / os_.norm(dim=-1).clamp_min(1e-9)).flatten())
    if stats is not None and mass:
        stats["dense_mass_on_selected"] = torch.cat(mass)
        stats["rel_err_attn_out"] = torch.cat(err)
    o = out.transpose(0, 1).reshape(T, 4096) * torch.sigmoid(gate)
    return o @ w["o_proj.weight"].T


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    ids = load_text()
    print(f"{NAME}: {T} tokens", flush=True)
    pw = tensors("model.language_model.layers.1.ple.", skip="ngram_embedding.shard")
    rows = ngram_ids(ids, pw["ple_embedding.layer_multipliers"], pw["ple_embedding.ngram_heads_vocab_sizes"],
                     pw["ple_embedding.ngram_heads_offsets"])
    emb_ng = ngram_rows(rows)
    print(f"ngram rows ready {time.time()-t0:.0f}s", flush=True)
    emb = tensors("model.language_model.embed_tokens.")["weight"]
    h = emb[ids].repeat(1, HC)
    del emb
    paths = KV or ["sparse", "dense"]
    hs = {p: h.clone() for p in paths}
    stats = {}
    for i in range(cfg["num_hidden_layers"]):
        tl = time.time()
        w = tensors(f"model.language_model.layers.{i}.", skip="ngram_embedding.shard")
        attn_layer = cfg["layer_types"][i] == "full_attention"
        for path in paths:
            h = hs[path]
            if i == 1:
                h = h + ple(h, emb_ng, {k[4:]: v for k, v in w.items() if k.startswith("ple.")})
            a, inj = gated_residual(h, {k[len("attn_hyper_connection."):]: v for k, v in w.items()
                                        if k.startswith("attn_hyper_connection.")})
            if attn_layer:
                aw = {k[len("self_attn."):]: v for k, v in w.items() if k.startswith("self_attn.")}
                if KV:
                    tok = indexer(a, aw, None)
                    o = attention(a, aw, tok, kv=path)
                elif path == "sparse":
                    st = {}
                    tok = indexer(a, aw, st)
                    o = attention(a, aw, tok, st)
                    stats[i] = st
                else:
                    o = attention(a, aw, None)
            else:
                o = gdn(a, {k[len("linear_attn."):]: v for k, v in w.items() if k.startswith("linear_attn.")})
            h = inject(h, o, inj)
            a, inj = gated_residual(h, {k[len("mlp_hyper_connection."):]: v for k, v in w.items()
                                        if k.startswith("mlp_hyper_connection.")})
            h = inject(h, moe(a, {k[4:]: v for k, v in w.items() if k.startswith("mlp.")}), inj)
            hs[path] = h
        p0 = paths[0]
        dh = "  ".join(f"{p} {((hs[p] - hs[p0]).norm(dim=-1) / hs[p0].norm(dim=-1)).mean():.4f}" for p in paths[1:])
        msg = f"layer {i:2d} {'attn' if attn_layer else 'gdn '} {time.time()-tl:5.1f}s  |h - h_{p0}|/|h_{p0}|: {dh}"
        if attn_layer and not KV:
            st = stats[i]
            msg += (f"  tiles/q {st['tiles_per_query'].mean():.0f} (dense {st['dense_tiles_per_query'].mean():.0f})"
                    f"  u32 {st['union32_tiles'].mean():.0f}  u256 {st['union256_tiles'].mean():.0f}"
                    f"  mass {st['dense_mass_on_selected'].mean():.3f}  err {st['rel_err_attn_out'].mean():.3f}"
                    f"  bf16 {st['bf16_overlap'].mean():.3f}")
        print(msg, flush=True)
        del w
    mix = tensors("model.language_model.hyper_connection_mixer.")
    lm = tensors("lm_head.")["weight"]
    res = {"stats": stats, "ids": ids}
    for path in paths:
        y = gated_residual(hs[path], mix, combine=False)
        nll, am = torch.empty(T - 1), torch.empty(T, dtype=torch.long)
        for s in range(0, T, 1024):
            lg = y[s:s + 1024] @ lm.T
            am[s:s + 1024] = lg.argmax(-1)
            e = min(s + 1024, T - 1)
            if e > s:
                nll[s:e] = F.cross_entropy(lg[: e - s], ids[s + 1:e + 1], reduction="none")
        res[path] = {"nll": nll, "argmax": am}
    torch.save(res, OUT)
    if KV:
        n0, a0 = res[paths[0]]["nll"], res[paths[0]]["argmax"]
        for a_, b_ in ((0, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768)):
            if a_ >= T - 1:
                break
            b_ = min(b_, T - 1)
            print(f"pos {a_:5d}-{b_:5d}: " + "  ".join(
                f"{p} PPL {res[p]['nll'][a_:b_].mean().exp():.3f} (NLL {res[p]['nll'][a_:b_].mean() / n0[a_:b_].mean() - 1:+.2%}, "
                f"argmax {(res[p]['argmax'][a_:b_] == a0[a_:b_]).float().mean():.3f})" for p in paths), flush=True)
        print(f"done {time.time()-t0:.0f}s -> {OUT}")
        return
    ns, nd = res["sparse"]["nll"], res["dense"]["nll"]
    agree = (res["sparse"]["argmax"] == res["dense"]["argmax"]).float()
    for a_, b_ in ((0, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768)):
        if a_ >= T - 1:
            break
        b_ = min(b_, T - 1)
        print(f"pos {a_:5d}-{b_:5d}: PPL sparse {ns[a_:b_].mean().exp():.3f} dense {nd[a_:b_].mean().exp():.3f}"
              f"  argmax agree {agree[a_:b_].mean():.4f}  top1 acc sparse "
              f"{(res['sparse']['argmax'][a_:b_] == ids[a_ + 1:b_ + 1]).float().mean():.3f}", flush=True)
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
