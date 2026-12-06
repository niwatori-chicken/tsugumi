"""Qwen4-35B-A3B on the tsugumi engine: the first, correctness-first version (doc/14 step 2).

Same GDN / attention / MoE layers as Qwen3.6-35B-A3B (Qwen35Engine, T-row modes); new here (tsugumi/qwen4/hc.py):
  - the 4-stream residual h, stacked along the rows ([4*32, 2048]), and the gated residual (hyper-connection) at
    the input of every mixer and MLP:  hn = groupRMS(h) (1 + w);  a = mean_i(sigmoid(up(silu(down(hn) / 4)))_i hn_i);
    inj = 2 sigmoid(inject(hn) / 4);  after the block: h_i += o inj_i  (rms_norm + 3 custom kernels + small ops)
  - the PLE n-gram embedding before layer 1 (rows looked up on the host, tsugumi/qwen4/ngram.py)
  - the final hyper-connection mixer in place of the final norm
  - the GDN output gate is sigmoid (GDNDecode reads output_gate_type)
Attention is dense: exact up to 2,051 tokens; past that the reference attends only the QSA indexer's top-512
blocks (doc/14 「掘り下げ」), which is not implemented yet. MTP: tsugumi/qwen4/mtp.py. Large-T prefill: tsugumi/qwen4/prefill.py.
"""
import os

import torch
import ttnn

from ..attn import AttnDecode
from ..env import env
from ..gdn import GDNDecode, GDNWeights
from ..model import LM_PREFIX, Qwen35Engine, SpecShared
from ..moe import make_mlp
from .hc import PLE, GatedResidual, HCCtx, from_streams_host, to_streams_host
from .ngram import Int8Table, NgramHash, SafetensorsTable

_L1 = ttnn.L1_MEMORY_CONFIG
_DRAM = ttnn.DRAM_MEMORY_CONFIG
NGRAM_DIR = env("QWEN4_NGRAM", "/home/ni/models/qwen4-35b-a3b-ngram")


class Qwen4Engine(Qwen35Engine):
    def __init__(self, dev, model_dir, prec, cache_dir, max_seq=4096, ngram_dir=NGRAM_DIR, log=print,
                 hc_dtype=None, n_layers=None):
        # hyper-connection / PLE projection weights: bfp8 (a of one gated residual within ~0.7% of fp32, bf16 0.6%)
        self.hc_dtype = hc_dtype or {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[env("QWEN4_HC_DTYPE", "bfp8")]
        super().__init__(dev, model_dir, prec, cache_dir, max_seq=max_seq, n_layers=n_layers, log=log)
        self.HH = self.H * self.HC
        ttnn.deallocate(self.x_in)
        self.x_in = None
        z = lambda r: ttnn.from_torch(torch.zeros(1, 1, r, self.H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                      device=dev, memory_config=_DRAM)
        self.h_in = z(32 * self.HC)  # embeddings, once per stream (stacked rows)
        self.e_in = z(32)  # n-gram rows (16 x 128)
        eos = self.cfg["eos_token_id"]
        self.hash = NgramHash(self.sd, eos[0] if isinstance(eos, list) else eos)
        self.table = SafetensorsTable(model_dir) if ngram_dir == "bf16" else Int8Table(ngram_dir)
        self.toks = []

    def _load_layers(self, log):
        import time
        dev, sd, tc, prec, cache_dir, max_seq = self.dev, self.sd, self.cfg, self.prec, self.cache_dir, self.max_seq
        self.HC = tc["hc_count"]
        hc_tag = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bfp8"}[self.hc_dtype]
        self.cx = cx = HCCtx(dev, self.H, self.HC, self.eps, self.hc_dtype)
        self.ple_layer = tc["ple_layer_ids"][0] - 1  # 1-indexed in the config
        t0 = time.time()
        self.layers = []
        for i, lt in enumerate(self.layer_types):
            p = f"{LM_PREFIX}layers.{i}."
            c = os.path.join(cache_dir, f"L{i}")
            L = dict(type=lt)
            if lt == "linear_attention":
                L["mix"] = GDNDecode(dev, GDNWeights(sd, p + "linear_attn."), tc, wdtype=prec["gdn_in"],
                                     out_dtype=prec["gdn_out"], cache_prefix=c + ".gdn")
            else:
                L["mix"] = AttnDecode(dev, sd, p + "self_attn.", tc, max_seq, wdtype=prec["attn_qkvg"],
                                      cache_prefix=c + ".attn")
            L["mlp"] = make_mlp(dev, sd, p + "mlp.", self.H, tc, prec, c + ".mlp")
            L["gr_attn"] = GatedResidual(cx, sd, p + "attn_hyper_connection.", f"{c}.hc_attn.{hc_tag}")
            L["gr_mlp"] = GatedResidual(cx, sd, p + "mlp_hyper_connection.", f"{c}.hc_mlp.{hc_tag}")
            if i == self.ple_layer:
                self.ple = PLE(cx, sd, p + "ple.", f"{c}.ple.{hc_tag}")
            self.layers.append(L)
            log(f"loaded layer {i + 1}/{len(self.layer_types)} ({lt}), {time.time() - t0:.0f}s")
        self.mixer = GatedResidual(cx, sd, LM_PREFIX + "hyper_connection_mixer.",
                                   os.path.join(cache_dir, f"mixer.{hc_tag}"), combine=False)
        self.final_norm = None

    # ---- modes ----
    def init_spec(self, T, mtp=False, verify_T=None):
        super().init_spec(T, mtp=False, verify_T=verify_T)
        self.ple.init_mode(T)
        ttnn.deallocate(self.hid_src)
        # MTP input: the pre-mixer residual of every row (stacked streams)
        self.hid_src = ttnn.from_torch(torch.zeros(1, 1, 32 * self.HC, self.H), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=_DRAM)
        if mtp:
            from .mtp import Qwen4MTP

            self.mtp = Qwen4MTP(self, self.prec, self.cache_dir)
            if hasattr(self.mtp.mlp, "eng"):
                self.mtp.mlp.eng = self
            self.mtp.init_spec(T)

    def init_verify(self, TV=8):
        super().init_verify(TV)
        self.ple.init_mode(TV)

    def init_prefill(self, TP=32):
        super().init_prefill(TP)
        self.ple.init_mode(TP)

    def reset_spec(self):
        super().reset_spec()
        self.ple.reset()
        self.toks = []

    def init_large_prefill(self, t_max=2048):
        """Large-T prompt prefill (tsugumi/qwen4/prefill.py). After init_spec (with the MTP) / init_prefill."""
        from .prefill import Qwen4LargePrefill

        self.large = Qwen4LargePrefill(self, t_max=t_max)
        self.large.warmup()

    # ---- step inputs ----
    def set_inputs_spec(self, tokens, pos, a_prev):
        assert pos <= len(self.toks), (pos, len(self.toks))
        hist = self.toks[:pos]
        self.toks = hist + list(tokens)
        n = len(tokens)
        x = torch.zeros(1, 1, 32 * self.HC, self.H, dtype=torch.bfloat16)
        e = torch.zeros(1, 1, 32, self.H, dtype=torch.bfloat16)
        if n:
            x = to_streams_host(self.embed_rows(tokens).repeat(1, self.HC), self.HC)
            e[0, 0, :n] = self.table.lookup(self.hash.rows(hist, tokens)).to(torch.bfloat16)
        for src, dst in ((x, self.h_in), (e, self.e_in)):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(src, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=_DRAM), dst)
        self._set_positions(pos)
        sh = self.sh
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(SpecShared.hist_matrix(a_prev), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), sh.m_hist)
        from ..gdn_kernel import GDNFusedKernel

        GDNFusedKernel.set_idx(sh.idx, max(a_prev - 1, 0) if self._last_snap_all else 0)
        self.ple.set_hist(self.key, a_prev)

    # ---- device graph ----
    def _to_l1(self, y):
        """[1,1,32,>=H] (any L1 layout) -> [1,1,32,H] interleaved L1."""
        if y.memory_config().is_sharded():
            yi = ttnn.to_memory_config(y, _L1)
            ttnn.deallocate(y)
            y = yi
        if y.shape[-1] == self.H:
            return y
        r = ttnn.slice(y, (0, 0, 0, 0), (1, 1, 32, self.H), memory_config=_L1)
        ttnn.deallocate(y)
        return r

    def _block(self, h, gr, fn, mark, names):
        a, inj = gr(h)
        ar = ttnn.to_memory_config(a, self.resid_mem)
        ttnn.deallocate(a)
        mark(names[0])
        o = self._to_l1(fn(ar))
        ttnn.deallocate(ar)
        mark(names[1])
        h2 = GatedResidual.inject(self.cx, h, o, inj)
        ttnn.deallocate(o)
        ttnn.deallocate(inj)
        if h is not self.h_in:
            ttnn.deallocate(h)
        mark("inject")
        return h2

    def forward_spec(self, dbg=None, mark=None):
        """dbg: a list to append each layer's h [32, HC*H] (torch) to. mark(label): called after each part of the
        step (profiling: scripts/qwen4_profile_step.py). Both for eager runs only."""
        mark = mark or (lambda _: None)
        h = self.h_in
        sh = self.sh
        for i, L in enumerate(self.layers):
            if i == self.ple_layer:
                h2 = self.ple(h, self.e_in, self.key, sh.sel_ck)
                if h is not self.h_in:
                    ttnn.deallocate(h)
                h = h2
                mark("ple")
            kind = "gdn" if L["type"] == "linear_attention" else "attn"
            h = self._block(h, L["gr_attn"], lambda x: L["mix"].forward_spec(x, sh), mark, ("gr", kind))
            h = self._block(h, L["gr_mlp"], L["mlp"], mark, ("gr", "moe"))
            if dbg is not None:
                dbg.append(from_streams_host(ttnn.to_torch(h).float(), self.HC))
        hd = ttnn.to_memory_config(h, _DRAM)  # main pre-mixer residual: MTP input, returned (the large prefill reads
        if getattr(self, "hid_src", None) is not None:  # the last T-row step's rows from it)
            ttnn.copy(hd, self.hid_src)
        y, _ = self.mixer(h)
        if h is not self.h_in:
            ttnn.deallocate(h)
        yr = ttnn.to_memory_config(y, self.resid_mem)
        ttnn.deallocate(y)
        mark("gr")
        outs = self._lm_head_rows(yr)
        ttnn.deallocate(yr)
        logits, tk = self._logits_topk(outs)
        mark("lm_head")
        return logits, tk, hd
