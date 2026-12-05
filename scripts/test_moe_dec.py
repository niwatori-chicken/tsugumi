"""MoEDecodeExperts (kernels/moe_dec_*.cpp, routed experts of a T-row decode step in a trace) vs torch, with the real
bfp4 expert stacks of one layer of Qwen3.6-35B-A3B (method C cache) and real routes (moe_route_stats.py output):
device topk -> routing weights -> gate/up kernel -> down kernel, captured in a trace; between replays only the
logits change (other tokens), and every replay is checked against torch.
  python scripts/test_moe_dec.py [--layer 20] [--T 1,4,32] [--iters 100] [--nn-gu 1] [--nn-dn 2]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import sys
import time

import torch
import ttnn
from tsugumi.moe_dec import MoEDecodeExperts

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
    Wgu = ttnn.to_torch(w_gu).reshape(E, H, 2 * I)
    Wdn = ttnn.to_torch(w_dn).reshape(E, I, H)
    print("weights loaded", flush=True)

    def logits_for(t0, T):
        """[1,1,32,E]: rows < T pick the real route of tokens t0.., in order (rows >= T random)."""
        g = torch.Generator().manual_seed(t0)
        L = torch.randn(32, E, generator=g)
        for t in range(T):
            for j, e in enumerate(routes[t0 + t].tolist()):
                L[t, e] = 10.0 - 0.3 * j
        return L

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
        me = MoEDecodeExperts(dev, H, I, E, k, T, nn_gu=nn_gu, nn_dn=nn_dn)
        g = torch.Generator().manual_seed(1)
        xh = (torch.randn(32, H, generator=g) * 0.5).bfloat16()
        x = ttnn.from_torch(xh.reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
        lg = ttnn.from_torch(logits_for(0, T).reshape(1, 1, 32, E), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        state = {}

        def step():
            val, idx = ttnn.topk(lg, k=k, dim=-1, largest=True, sorted=True)
            wts = ttnn.softmax(val, dim=-1)
            out = me(x, idx, wts, w_gu, w_dn)
            state.update(idx=idx, wts=wts, out=out)
            ttnn.deallocate(val)

        step()  # compile (checked too: eager and traced runs must agree)
        idx0 = ttnn.to_torch(state["idx"]).reshape(32, k)[:T].long()
        wts0 = ttnn.to_torch(state["wts"]).reshape(32, k)[:T].float()
        got0 = ttnn.to_torch(state["out"]).reshape(32, H).float()[:T]
        r0 = ref(xh[:T].float(), idx0, wts0, T)
        print(f"  T={T} eager: PCC {torch.corrcoef(torch.stack([got0.flatten(), r0.flatten()]))[0, 1].item():.5f}",
              flush=True)
        for t in ("idx", "wts", "out"):
            ttnn.deallocate(state[t])
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        step()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        worst, unions = 1.0, []
        for rep, t0 in enumerate(range(0, 5 * T, T)):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(logits_for(t0, T).reshape(1, 1, 32, E),
                                                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), lg)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            idx = ttnn.to_torch(state["idx"]).reshape(32, k)[:T].long()
            wts = ttnn.to_torch(state["wts"]).reshape(32, k)[:T].float()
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
              f"topk+softmax+experts {dt * 1e6:.1f} us/replay ({mb:.1f} MB of weights -> {mb / 1e3 / dt:.0f} GB/s)",
              flush=True)
        ttnn.release_trace(dev, tid)
finally:
    ttnn.close_device(dev)
