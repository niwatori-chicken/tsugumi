"""Traced time of the parts of MoEDecodeExperts (gate/up, down, combine) with real layer weights and routes; each
part repeated N times in one trace. Debug switches of the kernels via env (MOEDEC_DBG_R, MOEDEC_DBG_DN,
MOEDEC_SKIP) separate reads from compute.
  python scripts/bench_moe_dec_parts.py [--T 1,4,32] [--n 50] [--layer 20] [--bl]"""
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
N = int(arg("--n", "50"))
E, k, H, I = 256, 8, 2048, 512
C = "/mnt/HDD/models/qe_cache/Qwen36_35BA3B/bfp4"
d = torch.load("/mnt/HDD/eval/moe_routes_q36.pt")
routes = d["routes"][d["names"].index("ja prose")][layer]

dev = ttnn.open_device(device_id=0, trace_region_size=256 << 20, l1_small_size=24576)
try:
    w_gu = ttnn.load_tensor(f"{C}/L{layer}.mlp.exC.gu.BFLOAT4_B.tensorbin", device=dev)
    w_dn = ttnn.load_tensor(f"{C}/L{layer}.mlp.exC.dn.BFLOAT4_B.tensorbin", device=dev)
    BL = "--bl" in sys.argv  # bank-local layout and kernels (tsugumi/moe_bl.py)
    if BL:
        b_gu, b_dn = to_bank_layout(dev, w_gu, w_dn, H, I, E)
        ttnn.deallocate(w_gu)
        ttnn.deallocate(w_dn)
        w_gu, w_dn = b_gu, b_dn
    L1 = ttnn.L1_MEMORY_CONFIG

    def timed(fn):
        fn()
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(N):
            fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        dt = (time.perf_counter() - t) / N
        ttnn.release_trace(dev, tid)
        return dt * 1e6

    for T in Ts:
        me = MoEDecodeBL(dev, H, I, E, k, T) if BL else MoEDecodeExperts(dev, H, I, E, k, T)
        L = torch.randn(32, E + 32) * 0.5 - 1.5
        for t in range(T):
            for j, e in enumerate(routes[t].tolist()):
                L[t, e] = 4.0 - 0.37 * j
        U = len(set(routes[:T].flatten().tolist()))
        x = ttnn.from_torch(torch.randn(1, 1, 32, H).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=L1)
        lg = ttnn.from_torch(L.reshape(1, 1, 32, E + 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                             memory_config=L1)
        S = ttnn.from_torch(torch.randn(1, 1, 32, H).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=L1)
        A = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, me.Umax * 32, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                           dev, me.a_mem)
        P = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, me.G * 32, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, L1)
        gu_mb = U * H * 2 * I / 1024 * 576 / 1e6
        dn_mb = U * I * H / 1024 * 576 / 1e6
        t_gu = timed(lambda: me.gate_up(x, lg, w_gu, A))
        t_dn = timed(lambda: me.down(A, w_dn, P))
        t_cb = timed(lambda: ttnn.deallocate(me.combine(P, S, lg)))
        t_all = timed(lambda: ttnn.deallocate(me(x, lg, w_gu, w_dn, shared=S)))
        print(f"T={T} union {U}: gate_up {t_gu:6.1f} us ({gu_mb / t_gu * 1e3:5.0f} GB/s)  down {t_dn:6.1f} us "
              f"({dn_mb / t_dn * 1e3:5.0f} GB/s)  combine {t_cb:5.1f} us  all {t_all:6.1f} us", flush=True)
finally:
    ttnn.close_device(dev)
