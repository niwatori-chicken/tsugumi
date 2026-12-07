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
from .qsa_attn import Qwen4Attn, use_fp8_kv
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
        # gated residuals as 3 ops each, the previous block's injection applied inside (kernels/hc_pd, hc_mid2, hc_up)
        self.gr_fused = env("QWEN4_GR_FUSED", "1") == "1"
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
                Attn = Qwen4Attn if use_fp8_kv() else AttnDecode
                L["mix"] = Attn(dev, sd, p + "self_attn.", tc, max_seq, wdtype=prec["attn_qkvg"],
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
        self._idx_inputs()

    def init_verify(self, TV=8):
        super().init_verify(TV)
        self.ple.init_mode(TV)
        self._idx_inputs()

    def init_prefill(self, TP=32):
        super().init_prefill(TP)
        self.ple.init_mode(TP)
        self._idx_inputs()

    def _idx_inputs(self):
        """QSA indexer step inputs of every mode (tsugumi/qwen4/indexer.py): RoPE of the rows (icos / isin) and of
        the blocks the step completes (kcos / ksin, row j: position 4 (P0 // 4 + j))."""
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        for sh in self.sh_by.values():
            if not hasattr(sh, "icos"):
                sh.icos, sh.isin = up(torch.ones(1, sh.T, 1, 128)), up(torch.zeros(1, sh.T, 1, 128))
                sh.kcos, sh.ksin = up(torch.ones(1, 1, 32, 128)), up(torch.zeros(1, 1, 32, 128))

    # ---- QSA: dense / selecting variants of every mode (tsugumi/qwen4/indexer.py) ----
    def _has_qsa(self):
        return any(L["type"] == "full_attention" and getattr(L["mix"], "idx", None) is not None for L in self.layers)

    def _qsa_select(self, sel):
        """Mode variant for the next step: the selecting graph / traces (sel) or the dense ones (caches only)."""
        for sh in self.sh_by.values():
            sh.qsa_sel = sel
        st = getattr(self, "_qsa_traces", None)
        if st is not None and getattr(self, "_qsa_cur", None) != sel:
            self.spec_traces, self.spec_outs, mt = st[sel]
            if self.mtp is not None:
                self.mtp.traces = mt
            self.spec_trace = self.spec_traces.get(self.key)
            self.spec_out = self.spec_outs.get(self.key)
        self._qsa_cur = sel

    def capture_all(self):
        """As the base class, for both QSA variants: compile all, then capture all (dense set, selecting set)."""
        if not self._has_qsa():
            return super().capture_all()
        modes = sorted(k for k in self.sh_by if isinstance(k, int))[::-1]
        self._qsa_traces, self._qsa_cur = None, None
        for sel in (False, True):
            self._qsa_force = sel
            for T in modes:
                self.use_T(T)
                self.set_inputs_spec([0], 0, 0)
                self.forward_spec()
                if self.mtp is not None:
                    self.mtp.run([0], 0, [0])
        store = {}
        for sel in (False, True):
            self._qsa_force = sel
            self._qsa_select(sel)
            self.spec_traces, self.spec_outs = {}, {}
            if self.mtp is not None:
                self.mtp.traces = {}
            for T in modes:
                self.use_T(T)
                self.capture_spec(compile_first=False)
                if self.mtp is not None:
                    self.mtp.capture(compile_first=False)
            store[sel] = (self.spec_traces, self.spec_outs, self.mtp.traces if self.mtp is not None else None)
        self._qsa_force = None
        self._qsa_traces, self._qsa_cur = store, True
        self.use_T(self.T_dec)
        self.reset_spec()

    def _set_positions(self, pos):
        super()._set_positions(pos)
        sh = self.sh
        if not hasattr(sh, "icos"):
            return
        from .indexer import needs_select

        force = getattr(self, "_qsa_force", None)
        self._qsa_select(force if force is not None else needs_select(pos, sh.T))
        h = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        T = sh.T
        rows = [self._rope_bf(pos + i) for i in range(T)]
        blk = [self._rope_bf(4 * (pos // 4 + j)) for j in range(T // 4)]
        kc = torch.ones(1, 1, 32, 128, dtype=torch.bfloat16)
        ks = torch.zeros(1, 1, 32, 128, dtype=torch.bfloat16)
        kc[0, 0, :T // 4] = torch.cat([c for c, _ in blk], dim=2)[0, 0, :, :128]
        ks[0, 0, :T // 4] = torch.cat([s_ for _, s_ in blk], dim=2)[0, 0, :, :128]
        for src, dst in ((torch.cat([c for c, _ in rows], dim=1)[..., :128], sh.icos),
                         (torch.cat([s_ for _, s_ in rows], dim=1)[..., :128], sh.isin), (kc, sh.kcos), (ks, sh.ksin)):
            ttnn.copy_host_to_device_tensor(h(src), dst)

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
    def prefetch_ngram(self, hist, toks):
        """Start reading the n-gram rows of toks (following hist) into the page cache: a hint for a coming
        set_inputs_spec (the rows are looked up again there)."""
        pf = getattr(self.table, "prefetch", None)
        if pf is not None and toks:
            pf(self.hash.rows(hist, toks))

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
        ttnn.copy_host_to_device_tensor(self._host_tensor(("m_hist", a_prev), lambda: SpecShared.hist_matrix(a_prev)),
                                        sh.m_hist)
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

    def _block(self, h, gr, fn, mark, names, pend=None):
        """One gated residual + its block. -> (h, pend): fused (gr_fused), h is the residual with the previous
        injection pend applied (by the gated residual's first op) and pend this block's (o, INJ4), applied by the next
        one; otherwise h after this block's injection and pend None."""
        if self.gr_fused:
            a, inj4, h2 = gr.fused(h, pend)
            if pend is not None:
                ttnn.deallocate(pend[0])
                ttnn.deallocate(pend[1])
                if h is not self.h_in and h2 is not h:
                    ttnn.deallocate(h)
        else:
            assert pend is None
            a, inj = gr(h)
        ar = ttnn.to_memory_config(a, self.resid_mem)
        ttnn.deallocate(a)
        mark(names[0])
        o = self._to_l1(fn(ar))
        ttnn.deallocate(ar)
        mark(names[1])
        if self.gr_fused:
            return h2, (o, inj4)
        h2 = GatedResidual.inject(self.cx, h, o, inj)
        ttnn.deallocate(o)
        ttnn.deallocate(inj)
        if h is not self.h_in:
            ttnn.deallocate(h)
        mark("inject")
        return h2, None

    def _settle(self, h, pend, keep=None):
        """h with the pending injection applied (ttnn ops), freeing h (unless h_in / keep) and pend."""
        if pend is None:
            return h
        h2 = GatedResidual.apply(self.cx, h, pend)
        ttnn.deallocate(pend[0])
        ttnn.deallocate(pend[1])
        if h is not self.h_in and h is not keep:
            ttnn.deallocate(h)
        return h2

    def _final_mixer(self, h, pend, mixer=None):
        """-> (y, the pre-mixer residual h (the injection applied), L1); frees the old h / pend."""
        mixer = mixer or self.mixer
        if self.gr_fused:
            y, _, h2 = mixer.fused(h, pend)
            if pend is not None:
                ttnn.deallocate(pend[0])
                ttnn.deallocate(pend[1])
                if h is not self.h_in and h2 is not h:
                    ttnn.deallocate(h)
            return y, h2
        y, _ = mixer(h)
        return y, h

    def forward_spec(self, dbg=None, mark=None):
        """dbg: a list to append each layer's h [32, HC*H] (torch) to. mark(label): called after each part of the
        step (profiling: scripts/qwen4_profile_step.py). Both for eager runs only."""
        mark = mark or (lambda _: None)
        h, pend = self.h_in, None
        sh = self.sh
        for i, L in enumerate(self.layers):
            if i == self.ple_layer:
                h = self._settle(h, pend)
                pend = None
                h2 = self.ple(h, self.e_in, self.key, sh.sel_ck)
                if h is not self.h_in:
                    ttnn.deallocate(h)
                h = h2
                mark("ple")
            kind = "gdn" if L["type"] == "linear_attention" else "attn"
            h, pend = self._block(h, L["gr_attn"], lambda x: L["mix"].forward_spec(x, sh), mark, ("gr", kind), pend)
            h, pend = self._block(h, L["gr_mlp"], L["mlp"], mark, ("gr", "moe"), pend)
            if dbg is not None:
                h = self._settle(h, pend)
                pend = None
                dbg.append(from_streams_host(ttnn.to_torch(h).float(), self.HC))
        y, h = self._final_mixer(h, pend)
        hd = ttnn.to_memory_config(h, _DRAM)  # main pre-mixer residual: MTP input, returned (the large prefill reads
        if getattr(self, "hid_src", None) is not None:  # the last T-row step's rows from it)
            ttnn.copy(hd, self.hid_src)
        if h is not self.h_in:
            ttnn.deallocate(h)
        yr = ttnn.to_memory_config(y, self.resid_mem)
        ttnn.deallocate(y)
        mark("gr")
        outs = self._lm_head_rows(yr, raw=True)
        ttnn.deallocate(yr)
        logits, tk = self._logits_topk(outs, rows=self.T)
        mark("lm_head")
        return logits, tk, hd
