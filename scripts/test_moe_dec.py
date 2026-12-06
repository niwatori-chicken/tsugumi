"""MoEDecodeExperts (kernels/moe_dec_*.cpp, routed experts of a T-row decode step in a trace) vs torch, with the real
bfp4 expert stacks of one layer of Qwen3.6-35B-A3B (method C cache) and real routes (moe_route_stats.py output):
router output (logits, plus junk columns like the shared gate) -> gate/up kernel (top k + softmax on every core) ->
down kernel, captured in a trace; between replays only the logits change (other tokens), and every replay is
checked against torch (top k and softmax of the same bf16 logits).
  python scripts/test_moe_dec.py [--layer 20] [--T 1,4,32] [--iters 100] [--nn-gu 1] [--nn-dn 2] [--bl]
--bl: the bank-local layout (to_bank_layout, converted on the device) and kernels (tsugumi/moe_bl.py)"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import sys
import time

import torch
import ttnn
from tsugumi.moe_dec import MoEDecodeExperts
from tsugumi.moe_bl import MoEDecodeBL, to_bank_layout

arg = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
layer = int(arg("--layer", "20"))
Ts = [int(x) for x in arg("--T", "1,4,32").split(",")]
iters = int(arg("--iters", "100"))
nn_gu, nn_dn = int(arg("--nn-gu", "1")), int(arg("--nn-dn", "2"))
E, k, H, I = 256, 8, 2048, 512
C = "/mnt/HDD/models/qe_cache/Qwen36_35BA3B/bfp4"
d = torch.load("/mnt/HDD/eval/moe_routes_q36.pt")
routes = d["routes"][d["names"].index("ja prose")][layer]  # [n tokens, k]

dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
try:
    w_gu = ttnn.load_tensor(f"{C}/L{layer}.mlp.exC.gu.BFLOAT4_B.tensorbin", device=dev)
    w_dn = ttnn.load_tensor(f"{C}/L{layer}.mlp.exC.dn.BFLOAT4_B.tensorbin", device=dev)
    BL = "--bl" in sys.argv  # bank-local layout and kernels (tsugumi/moe_bl.py)
    if BL:
        b_gu, b_dn = to_bank_layout(dev, w_gu, w_dn, H, I, E)
    Wgu = ttnn.to_torch(w_gu).reshape(E, H, 2 * I)
    Wdn = ttnn.to_torch(w_dn).reshape(E, I, H)
    if BL:
        ttnn.deallocate(w_gu)
        ttnn.deallocate(w_dn)
        w_gu, w_dn = b_gu, b_dn
    print("weights loaded", flush=True)

    def logits_for(t0, T):
        """[32, E+32] (router output: logits, then junk): rows < T pick the real route of tokens t0.. with close
        logits (softmax weights not far from uniform), rows >= T random."""
        g = torch.Generator().manual_seed(t0)
        L = torch.randn(32, E + 32, generator=g) * 0.5 - 1.5
        L[:, E + 1:] = 50.0  # must be ignored (column E: the shared expert's gate logit, used by combine)
        for t in range(T):
            for j, e in enumerate(routes[t0 + t].tolist()):
                L[t, e] = 4.0 - 0.37 * j
        return L

    def route_ref(L, T):
        lb = L[:T, :E].bfloat16().float()
        v, i = lb.topk(k, dim=-1)
        return i, torch.softmax(v, dim=-1)

    def ref(x, idx, wts, T):
        out = torch.zeros(T, H)
        for t in range(T):
            for j in range(k):
                e = int(idx[t, j])
                g = x[t] @ Wgu[e, :, :I].float()
                u = x[t] @ Wgu[e, :, I:].float()
                out[t] += float(wts[t, j]) * ((torch.nn.functional.silu(g) * u) @ Wdn[e].float())
        return out

    for T in Ts:
        me = MoEDecodeBL(dev, H, I, E, k, T) if BL else MoEDecodeExperts(dev, H, I, E, k, T, nn_gu=nn_gu, nn_dn=nn_dn)
        g = torch.Generator().manual_seed(1)
        xh = (torch.randn(32, H, generator=g) * 0.5).bfloat16()
        x = ttnn.from_torch(xh.reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
        lg = ttnn.from_torch(logits_for(0, T).reshape(1, 1, 32, E + 32), dtype=ttnn.bfloat16,
                             layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        state = {}

        def step():
            state.update(out=me(x, lg, w_gu, w_dn))

        step()  # compile (checked too: eager and traced runs must agree)
        idx0, wts0 = route_ref(logits_for(0, T), T)
        got0 = ttnn.to_torch(state["out"]).reshape(32, H).float()[:T]
        r0 = ref(xh[:T].float(), idx0, wts0, T)
        print(f"  T={T} eager: PCC {torch.corrcoef(torch.stack([got0.flatten(), r0.flatten()]))[0, 1].item():.5f}",
              flush=True)
        ttnn.deallocate(state["out"])
        # combine: routed + shared * sigmoid(gate logit) in one op (shared output padded wider than H, like the real one)
        Sh = (torch.randn(32, H + 640, generator=g) * 0.5).bfloat16()
        St = ttnn.from_torch(Sh.reshape(1, 1, 32, H + 640), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        oc = me(x, lg, w_gu, w_dn, shared=St)
        Lb = logits_for(0, T).bfloat16().float()
        rc = r0 + Sh[:T, :H].float() * torch.sigmoid(Lb[:T, E:E + 1])
        gc = ttnn.to_torch(oc).reshape(32, H).float()[:T]
        print(f"  T={T} combine: PCC {torch.corrcoef(torch.stack([gc.flatten(), rc.flatten()]))[0, 1].item():.5f} "
              f"maxerr {(gc - rc).abs().max().item():.3e}", flush=True)
        ttnn.deallocate(oc)
        ttnn.deallocate(St)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        step()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        worst, unions = 1.0, []
        for rep, t0 in enumerate(range(0, 5 * T, T)):
            L = logits_for(t0, T)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(L.reshape(1, 1, 32, E + 32), dtype=ttnn.bfloat16,
                                                            layout=ttnn.TILE_LAYOUT), lg)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            idx, wts = route_ref(L, T)
            assert all(set(idx[t].tolist()) == set(routes[t0 + t].tolist()) for t in range(T))
            got = ttnn.to_torch(state["out"]).reshape(32, H).float()
            r = ref(xh[:T].float(), idx, wts, T)
            pcc = torch.corrcoef(torch.stack([got[:T].flatten(), r.flatten()]))[0, 1].item()
            worst = min(worst, pcc)
            unions.append(len(set(idx.flatten().tolist())))
            if rep == 0 and T < 32:
                print(f"  T={T} rows>=T max |out| {got[T:].abs().max().item():.2e}", flush=True)
        t1 = time.perf_counter()
        for _ in range(iters):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t1) / iters
        u = sum(unions) / len(unions)
        mb = u * (H * 2 * I + I * H) * 576 / 1024 / 1e6
        print(f"T={T}: worst PCC {worst:.5f} over {len(unions)} routings, union {u:.1f} experts; "
              f"route+experts {dt * 1e6:.1f} us/replay ({mb:.1f} MB of weights -> {mb / 1e3 / dt:.0f} GB/s)",
              flush=True)
        ttnn.release_trace(dev, tid)
finally:
    ttnn.close_device(dev)
