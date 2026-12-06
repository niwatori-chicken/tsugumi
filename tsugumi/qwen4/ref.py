"""Qwen4-35B-A3B CPU reference (fp32, one layer at a time), dense causal attention: exact for sequences of up to
2,051 tokens, where every visible block is selected by the QSA indexer (doc/14). Same arithmetic as
scripts/qwen4_qsa_cpu.py (transformers 5.23 qwen4_exp)."""
import json
import math

import torch
import torch.nn.functional as F
from safetensors import safe_open

LM = "model.language_model."


class Weights:
    def __init__(self, model_dir):
        self.dir = model_dir
        self.cfg = json.load(open(f"{model_dir}/config.json"))["text_config"]
        self.wmap = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]

    def __call__(self, prefix, skip="ngram_embedding.shard"):
        sd = {}
        for f in sorted({f for k, f in self.wmap.items() if k.startswith(prefix)}):
            with safe_open(f"{self.dir}/{f}", "pt") as h:
                for k in h.keys():
                    if k.startswith(prefix) and not (skip and skip in k):
                        t = h.get_tensor(k)
                        sd[k[len(prefix):]] = t.float() if t.is_floating_point() else t
        return sd


def sub(w, p):
    return {k[len(p):]: v for k, v in w.items() if k.startswith(p)}


class Ref:
    def __init__(self, W: Weights):
        self.W = W
        c = W.cfg
        self.H, self.HC, self.eps = c["hidden_size"], c["hc_count"], c["rms_norm_eps"]
        theta = c["rope_parameters"]["rope_theta"]
        self.rd = int(c["head_dim"] * c["partial_rotary_factor"])
        self.inv = 1.0 / (theta ** (torch.arange(0, self.rd, 2).double() / self.rd))

    def rms(self, x, w, group=None, one_plus=True):
        sh = x.shape
        if group:
            x = x.reshape(*sh[:-1], -1, group)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x.reshape(sh)
        return x * ((1 + w) if one_plus else w)

    def cos_sin(self, T):
        a = torch.outer(torch.arange(T).double(), self.inv)
        return torch.cat([a.cos()] * 2, -1).float(), torch.cat([a.sin()] * 2, -1).float()

    def rope(self, x, cos, sin):
        r, p = x[..., :self.rd], x[..., self.rd:]
        h = self.rd // 2
        r = r * cos + torch.cat([-r[..., h:], r[..., :h]], -1) * sin
        return torch.cat([r, p], -1)

    def ple(self, h, emb, w):
        H, HC = self.H, self.HC
        k = self.rms(emb @ w["key_proj.weight"].T, w["norm_key.weight"], H).view(-1, HC, H)
        v = emb @ w["value_proj.weight"].T
        q = self.rms(h, w["norm_query.weight"], H).view(-1, HC, H)
        g = (k * q).sum(-1, keepdim=True) / math.sqrt(H)
        g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
        gv = (torch.sigmoid(g) * v.unsqueeze(1)).flatten(-2)
        gn = self.rms(gv, w["norm_conv.weight"], H)
        x = F.pad(gn.T.unsqueeze(0), (9, 0))
        c = F.silu(F.conv1d(x, w["conv1d.weight"], groups=HC * H, dilation=3))[0].T
        return gv + c

    def gated_residual(self, h, w, combine=True):
        H, HC = self.H, self.HC
        hn = self.rms(h, w["hc_norm.weight"], H)
        m = torch.sigmoid(F.silu(hn @ w["input_mix_weight_down.weight"].T / HC) @ w["input_mix_weight_up.weight"].T)
        a = (m.view(-1, HC, H) * hn.view(-1, HC, H)).mean(1)
        if not combine:
            return a
        return a, 2 * torch.sigmoid(hn @ w["block_inject_weight.weight"].T / HC)

    @staticmethod
    def inject(h, o, inj):
        return h + (o.unsqueeze(1) * inj.unsqueeze(-1)).flatten(-2)

    def moe(self, x, w):
        c = self.W.cfg
        p = torch.softmax(x @ w["gate.weight"].T, -1)
        tv, ti = p.topk(c["num_experts_per_tok"], -1)
        tv = tv / tv.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        gu, dn = w["experts.gate_up_proj"], w["experts.down_proj"]
        for e in ti.unique().tolist():
            r, kp = (ti == e).nonzero(as_tuple=True)
            g, u = (x[r] @ gu[e].T).chunk(2, -1)
            out.index_add_(0, r, (F.silu(g) * u) @ dn[e].T * tv[r, kp, None])
        se = (F.silu(x @ w["shared_expert.gate_proj.weight"].T) * (x @ w["shared_expert.up_proj.weight"].T)) \
            @ w["shared_expert.down_proj.weight"].T
        return out + torch.sigmoid(x @ w["shared_expert_gate.weight"].T) * se

    def gdn(self, x, w):
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_chunk_gated_delta_rule
        c = self.W.cfg
        T = x.shape[0]
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], \
            c["linear_value_head_dim"]
        qkv = x @ w["in_proj_qkv.weight"].T
        qkv = F.silu(F.conv1d(F.pad(qkv.T.unsqueeze(0), (3, 0)), w["conv1d.weight"], groups=qkv.shape[1]))[0].T
        q, k, v = qkv.split([nk * dk, nk * dk, nv * dv], -1)
        q, k, v = q.view(1, T, nk, dk), k.view(1, T, nk, dk), v.view(1, T, nv, dv)
        z = (x @ w["in_proj_z.weight"].T).view(T, nv, dv)
        beta = torch.sigmoid(x @ w["in_proj_b.weight"].T).unsqueeze(0)
        g = (-w["A_log"].exp() * F.softplus(x @ w["in_proj_a.weight"].T + w["dt_bias"])).unsqueeze(0)
        q, k = q.repeat_interleave(nv // nk, 2), k.repeat_interleave(nv // nk, 2)
        o, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        o = self.rms(o[0], w["norm.weight"], one_plus=False) * torch.sigmoid(z)  # Qwen4: sigmoid output gate
        return o.reshape(T, nv * dv) @ w["out_proj.weight"].T

    def attention(self, x, w, cos, sin):
        c = self.W.cfg
        T = x.shape[0]
        NH, NKV, HD = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q, gate = (x @ w["q_proj.weight"].T).view(T, NH, 2 * HD).chunk(2, -1)
        q = self.rms(q, w["q_norm.weight"])
        k = self.rms((x @ w["k_proj.weight"].T).view(T, NKV, HD), w["k_norm.weight"])
        v = (x @ w["v_proj.weight"].T).view(T, NKV, HD)
        q, k = self.rope(q, cos[:, None], sin[:, None]), self.rope(k, cos[:, None], sin[:, None])
        rep = NH // NKV
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True,
                                           scale=HD ** -0.5)
        o = o.transpose(0, 1).reshape(T, NH * HD) * torch.sigmoid(gate.reshape(T, NH * HD))
        return o @ w["o_proj.weight"].T

    def run(self, seqs, keep_layers=True, log=print):
        """seqs: list of (ids [T], emb_ng [T, 2048] n-gram rows), each at positions 0..T-1 (dense attention).
        Returns per sequence (logits [T, V] float32, per-layer h [40][T, 8192] bf16 if keep_layers). The weights
        are read once per layer for all sequences."""
        W, c = self.W, self.W.cfg
        emb = W(LM + "embed_tokens.")["weight"]
        hs = [emb[torch.as_tensor(ids)].repeat(1, self.HC) for ids, _ in seqs]
        del emb
        keep = [[] for _ in seqs]
        for i in range(c["num_hidden_layers"]):
            w = W(f"{LM}layers.{i}.")
            for j, (ids, emb_ng) in enumerate(seqs):
                h = hs[j]
                if "ple.key_proj.weight" in w:
                    h = h + self.ple(h, emb_ng, sub(w, "ple."))
                a, inj = self.gated_residual(h, sub(w, "attn_hyper_connection."))
                if c["layer_types"][i] == "full_attention":
                    cos, sin = self.cos_sin(len(ids))
                    o = self.attention(a, sub(w, "self_attn."), cos, sin)
                else:
                    o = self.gdn(a, sub(w, "linear_attn."))
                h = self.inject(h, o, inj)
                a, inj = self.gated_residual(h, sub(w, "mlp_hyper_connection."))
                h = self.inject(h, self.moe(a, sub(w, "mlp.")), inj)
                hs[j] = h
                if keep_layers:
                    keep[j].append(h.to(torch.bfloat16))
            log(f"layer {i}")
            del w
        mix = W(LM + "hyper_connection_mixer.")
        lm = W("lm_head.")["weight"]
        return [(self.gated_residual(h, mix, combine=False) @ lm.T, k) for h, k in zip(hs, keep)]
