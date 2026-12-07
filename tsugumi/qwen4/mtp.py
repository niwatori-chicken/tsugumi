"""Qwen4-35B-A3B MTP head on the device (vLLM qwen4_exp/nvidia/mtp.py; the formula and its acceptance on CPU:
scripts/qwen4_mtp_accept_cpu.py, doc/14):
  e  = fc_embedding(RMS(embed(token)) (1 + w_e))
  hn = RMS over all HC*H values of the token's multi-stream h (1 + w_h)          (one norm over the 4 streams)
  h' = fc_hidden(hn_s) + e  for every stream s
  -> one decoder layer (gated residual, attention (dense; own paged KV), inject, gated residual, MoE, inject)
  -> hyper_connection_mixer -> lm_head (the main model's, bfp4 over the draft vocabulary: MTPHead._draft_lm).
The input h is the main model's pre-mixer residual (stacked [HC*32, H], engine.hid_src) or the previous MTP pass's
output h'' (written back to hid_src): same interface as tsugumi/model.py MTPHead (run, capture, init_spec)."""
import os

import torch
import ttnn

from ..attn import AttnDecode
from .qsa_attn import Qwen4Attn, use_fp8_kv
from ..env import env
from ..model import MTPHead
from ..moe import make_mlp
from .hc import GatedResidual

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG


class Qwen4MTP(MTPHead):
    def __init__(self, eng, prec, cache_dir, full_lm=None):
        dev, sd, tc, cx = eng.dev, eng.sd, eng.cfg, eng.cx
        self.eng = eng
        H, HC = eng.H, eng.HC
        p = "mtp."
        hc_tag = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bfp8"}[eng.hc_dtype]
        c = os.path.join(cache_dir, "mtp")
        bf = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                       device=dev, memory_config=_DRAM)
        self.n_emb = bf((1.0 + sd[p + "pre_fc_norm_embedding.weight"].float()).view(1, 1, 1, H).expand(1, 1, 32, H))
        self.n_hid = cx.norm_w(sd[p + "pre_fc_norm_hidden.weight"])  # [R, H] (1 + w_h), row block s = stream s
        self.w_e = cx.weight(sd[p + "fc_embedding.weight"].float().T, f"{c}.fc_emb.{hc_tag}")
        self.w_h = cx.weight(sd[p + "fc_hidden.weight"].float().T, f"{c}.fc_hid.{hc_tag}")
        lp = p + "layers.0."
        self.gr_attn = GatedResidual(cx, sd, lp + "attn_hyper_connection.", f"{c}.hc_attn.{hc_tag}")
        self.gr_mlp = GatedResidual(cx, sd, lp + "mlp_hyper_connection.", f"{c}.hc_mlp.{hc_tag}")
        self.mixer = GatedResidual(cx, sd, p + "hyper_connection_mixer.", f"{c}.mixer.{hc_tag}", combine=False)
        Attn = Qwen4Attn if use_fp8_kv() else AttnDecode
        self.attn = Attn(dev, sd, lp + "self_attn.", tc, eng.max_seq, wdtype=prec["attn_qkvg"],
                         cache_prefix=c + ".attn")
        self.mlp = make_mlp(dev, sd, lp + "mlp.", H, tc, prec, c + ".mlp")
        self.x_emb = ttnn.from_torch(torch.zeros(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev, memory_config=_L1)
        self.m_sel = ttnn.from_torch(torch.zeros(1, 1, cx.R, cx.R), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev)
        self.trace = None
        self.out = None
        self.traces = {}
        # draft lm_head: bfp4, rows of the 63,168-token draft vocabulary of Qwen3.6 (same tokenizer); full_lm: the
        # main model's lm_head
        full_lm = env("QWEN4_MTP_FULL_LM", "0") == "1" if full_lm is None else full_lm
        self._draft_lm(eng, cache_dir, draft_lm_bfp8=full_lm)

    def _joint_norm(self, h):
        """RMS over each token's HC*H values of the stacked h [1,1,R,H], times (1 + w_h)."""
        cx, e = self.eng.cx, self.eng
        sq = ttnn.multiply(h, h, memory_config=_L1)
        rs = cx.mm(sq, cx.onesH)  # [R, 32]: the row's sum of squares (every column)
        ttnn.deallocate(sq)
        tot = cx.mm(cx.S_sum, rs)  # [32, 32]: the token's sum over the streams
        ttnn.deallocate(rs)
        inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(tot, 1.0 / (cx.HC * cx.H), memory_config=_L1), e.eps,
                                  memory_config=_L1), memory_config=_L1)
        ttnn.deallocate(tot)
        ie = cx.expand(inv)  # [R, H]
        ttnn.deallocate(inv)
        hn = ttnn.multiply(h, ie, memory_config=_L1)
        ttnn.deallocate(ie)
        out = ttnn.multiply(hn, self.n_hid, memory_config=_L1)
        ttnn.deallocate(hn)
        return out

    def forward(self):
        e, cx = self.eng, self.eng.cx
        hid = cx.mm(self.m_sel, e.hid_src)  # [R, H]: the selected rows of every stream
        en = ttnn.rms_norm(self.x_emb, epsilon=e.eps, weight=None, memory_config=_L1, compute_kernel_config=cx.ck)
        en2 = ttnn.multiply(en, self.n_emb, memory_config=_L1)
        ttnn.deallocate(en)
        emb = cx.mm(en2, self.w_e)  # [32, H]
        ttnn.deallocate(en2)
        hn = self._joint_norm(hid)
        ttnn.deallocate(hid)
        hh = cx.mm(hn, self.w_h)  # [R, H]: fc_hidden per stream (shared weight)
        ttnn.deallocate(hn)
        er = cx.rep(emb, 2)
        ttnn.deallocate(emb)
        h = ttnn.add(hh, er, memory_config=_L1)
        ttnn.deallocate(hh)
        ttnn.deallocate(er)
        pend = None
        for gr, fn in ((self.gr_attn, lambda x: self.attn.forward_spec(x, e.sh)), (self.gr_mlp, self.mlp)):
            h, pend = e._block(h, gr, fn, lambda _: None, ("", ""), pend)  # frees the old h
        y, h = e._final_mixer(h, pend, self.mixer)
        hd = ttnn.to_memory_config(h, _DRAM)
        ttnn.copy(hd, e.hid_src)  # the next chained pass's input
        ttnn.deallocate(hd)
        ttnn.deallocate(h)
        yr = ttnn.to_memory_config(y, e.resid_mem)
        ttnn.deallocate(y)
        logits, am = e._logits_argmax(e._lm_head_rows(yr, self.lm_chunks))
        ttnn.deallocate(yr)
        return logits, am

    def run(self, tokens, pos, sel_rows):
        """tokens: rows (positions pos..); sel_rows[i] = the hid_src token row feeding MTP row i."""
        e = self.eng
        x = torch.zeros(1, 1, 32, e.H, dtype=torch.bfloat16)
        if len(tokens):
            x[0, 0, :len(tokens)] = e.embed_rows(tokens)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=_L1), self.x_emb)
        def sel():
            M = torch.zeros(1, 1, e.cx.R, e.cx.R)
            for s in range(e.HC):
                for i, r in enumerate(sel_rows):
                    M[0, 0, s * 32 + i, s * 32 + r] = 1.0
            return M

        ttnn.copy_host_to_device_tensor(e._host_tensor(("mtp_sel", tuple(sel_rows)), sel), self.m_sel)
        e._set_positions(pos)
        tr = self.traces.get(e.key)
        if tr is not None:
            ttnn.execute_trace(e.dev, tr[0], cq_id=0, blocking=False)
            out = tr[1]
        else:
            out = self.forward()
        # while the pass runs: the n-gram rows of its last token, an input of the next verify step (the current
        # token, or a draft of the chain). The tokens before pos: this chain's (a hint only: set_inputs_spec
        # hashes the real history)
        seq = getattr(self, "_seq", [])
        base = seq[:pos] if len(seq) >= pos else e.toks[:pos]
        self._seq = base + list(tokens)
        if tokens:
            e.prefetch_ngram(base + list(tokens[:-1]), [tokens[-1]])
        am = ttnn.to_torch(out[1]).reshape(-1)[: e.T]
        if self.vocab_map is not None:
            return [self.vocab_map[int(v)] for v in am]
        return [int(v) for v in am]
