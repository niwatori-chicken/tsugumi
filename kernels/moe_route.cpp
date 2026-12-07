// MoE large-T prefill: the routing schedule on the device (tsugumi/moe.py _pf_route), replacing the host round trip
// after the top-k (readback + numpy + uploads: the device sat idle ~0.65 ms a layer, doc/14). One core (BRISC).
// In: IDX top-k indices [T, K] (uint16, TILE), WS routing weights [T, K] (bf16, TILE; softmax over the top k).
// Out (row-major uint32):
//   SRC [Rm/32, 32]: the token of each sorted row (T: a zero row) in the low 16 bits, its routing weight (bf16) in
//        the high 16 (0 for a zero row); rows of expert e from row tile toff[e]
//   TBL [T, 2K]: the row of entry (t, j), then the bf16 bits of its weight (moe_pf_comb_*.cpp)
//   SG / SD [NC, SW]: the gate/up and down GEMM schedules (moe_gemm_*.cpp SCHED: n units, then (e, r0, nr, n0))
// Same result as the host (_routed_c): ranks within an expert in entry order (a stable sort), units (e, chunk,
// slice) dealt biggest first in a snake order over the cores.
// CT: 0 T, 1 K, 2 E, 3 Rm, 4 NC, 5 U, 6 SW, 7 NRMAX, 8 NS_G, 9 NSTEP_G, 10 NS_D, 11 NSTEP_D, accessors IDX, WS, SRC,
// TBL, SG, SD.  Common RT: their addresses.  CB 0: scratch.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#ifndef ROUTE_SKIP
#define ROUTE_SKIP 0  // debug bits: 1 histogram, 2 scatter, 4 SRC/TBL writes, 8 schedules
#endif

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t E = get_compile_time_arg_val(2);
    constexpr uint32_t Rm = get_compile_time_arg_val(3);
    constexpr uint32_t NC = get_compile_time_arg_val(4);
    constexpr uint32_t U = get_compile_time_arg_val(5);
    constexpr uint32_t SW = get_compile_time_arg_val(6);
    constexpr uint32_t NRMAX = get_compile_time_arg_val(7);
    constexpr uint32_t NS_G = get_compile_time_arg_val(8);
    constexpr uint32_t NSTEP_G = get_compile_time_arg_val(9);
    constexpr uint32_t NS_D = get_compile_time_arg_val(10);
    constexpr uint32_t NSTEP_D = get_compile_time_arg_val(11);
    constexpr auto aI = TensorAccessorArgs<12>();
    constexpr auto aW = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    constexpr auto aS = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aT = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    constexpr auto aG = TensorAccessorArgs<aT.next_compile_time_args_offset()>();
    constexpr auto aD = TensorAccessorArgs<aG.next_compile_time_args_offset()>();
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(2));
    const auto sT = TensorAccessor(aT, get_common_arg_val<uint32_t>(3));
    const auto sG = TensorAccessor(aG, get_common_arg_val<uint32_t>(4));
    const auto sD = TensorAccessor(aD, get_common_arg_val<uint32_t>(5));
    static_assert(K <= 16 && T % 32 == 0 && Rm % 32 == 0);
    constexpr uint32_t TT = T / 32;
    constexpr uint32_t NU = NC * U;  // unit capacity (asserted on the host against the worst case)

    // scratch: faces 0 and 2 (columns 0..15) of each index / weight tile, then the tables. The per-expert counters
    // live in the RISC-V's local memory (L1 read-modify-writes made the histogram and the scatter ~0.5 ms each).
    static uint32_t cnt[E], toff[E], run[E];
    uint32_t l1 = CircularBuffer(0).get_write_ptr();
    const uint32_t l1_idx = l1;
    l1 += TT * 1024;
    const uint32_t l1_w = l1;
    l1 += TT * 1024;
    uint32_t* src = reinterpret_cast<uint32_t*>(l1);
    l1 += Rm * 4;
    uint32_t* tbl = reinterpret_cast<uint32_t*>(l1);
    l1 += T * 2 * K * 4;
    uint32_t* un = reinterpret_cast<uint32_t*>(l1);  // units (e, r0, nr, slice)
    l1 += NU * 16;
    uint32_t* sch = reinterpret_cast<uint32_t*>(l1);  // one schedule [NC, SW]
    l1 += NC * SW * 4;

    for (uint32_t tt = 0; tt < TT; ++tt) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(sI.get_noc_addr(tt, f * 1024), l1_idx + (tt * 2 + f) * 512, 512);
            noc_async_read(sW.get_noc_addr(tt, f * 1024), l1_w + (tt * 2 + f) * 512, 512);
        }
    }
    for (uint32_t e = 0; e < E; ++e) {
        cnt[e] = 0;
    }
    for (uint32_t r = 0; r < Rm; ++r) {
        src[r] = T;
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");
    // entry (t, j): face (t / 16) of tile t / 32 ([16][16] uint16, row t % 16), column j; 2 entries a word
    const uint32_t* idx = reinterpret_cast<const uint32_t*>(l1_idx);
    const uint32_t* wv = reinterpret_cast<const uint32_t*>(l1_w);
    for (uint32_t t = 0; t < ((ROUTE_SKIP & 1) ? 0 : T); ++t) {
        const uint32_t* q = idx + (t >> 4) * 128 + (t & 15) * 8;
        for (uint32_t j = 0; j < K / 2; ++j) {
            const uint32_t v = q[j];
            cnt[v & 0xFFFF] += 1;
            cnt[v >> 16] += 1;
        }
    }
    uint32_t o = 0;
    for (uint32_t e = 0; e < E; ++e) {
        toff[e] = o;
        run[e] = o * 32;
        o += (cnt[e] + 31) / 32;
    }
    for (uint32_t t = 0; t < ((ROUTE_SKIP & 2) ? 0 : T); ++t) {
        const uint32_t b = (t >> 4) * 128 + (t & 15) * 8;
        const uint32_t* q = idx + b;
        const uint32_t* w = wv + b;
        uint32_t* row = tbl + t * 2 * K;
        for (uint32_t j = 0; j < K / 2; ++j) {
            const uint32_t v = q[j], wj = w[j];
            const uint32_t p0 = run[v & 0xFFFF]++;
            const uint32_t p1 = run[v >> 16]++;
            src[p0] = t | (wj << 16);  // the routing weight (bf16) in the high half (moe_gemm WSCALE)
            src[p1] = t | (wj & 0xFFFF0000);
            row[2 * j] = p0;
            row[2 * j + 1] = p1;
            row[K + 2 * j] = wj & 0xFFFF;
            row[K + 2 * j + 1] = wj >> 16;
        }
    }
    for (uint32_t r = 0; r < ((ROUTE_SKIP & 4) ? 0 : Rm / 32); ++r) {
        noc_async_write(reinterpret_cast<uint32_t>(src + r * 32), sS.get_noc_addr(r), 128);
    }
    for (uint32_t t = 0; t < ((ROUTE_SKIP & 4) ? 0 : T); ++t) {
        noc_async_write(reinterpret_cast<uint32_t>(tbl + t * 2 * K), sT.get_noc_addr(t), 2 * K * 4);
    }

    // the two GEMM schedules: units in (e, chunk, slice) order, a counting sort by nr (biggest first, stable), dealt
    // in a snake order
    for (uint32_t g = 0; g < ((ROUTE_SKIP & 8) ? 0 : 2); ++g) {
        const uint32_t ns = g ? NS_D : NS_G, nstep = g ? NSTEP_D : NSTEP_G;
        uint32_t nb[NRMAX + 1];
        for (uint32_t r = 0; r <= NRMAX; ++r) {
            nb[r] = 0;
        }
        uint32_t n = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t te = (cnt[e] + 31) / 32;
            for (uint32_t a = 0; a < te; a += NRMAX) {
                const uint32_t nr = te - a < NRMAX ? te - a : NRMAX;
                nb[nr] += ns;
                for (uint32_t s = 0; s < ns; ++s) {
                    uint32_t* u = un + 4 * n++;
                    u[0] = e;
                    u[1] = toff[e] + a;
                    u[2] = nr;
                    u[3] = s * nstep;
                }
            }
        }
        uint32_t at[NRMAX + 1];
        uint32_t acc = 0;
        for (uint32_t r = NRMAX; r >= 1; --r) {
            at[r] = acc;
            acc += nb[r];
        }
        if (g == 1) {
            noc_async_write_barrier();  // sch is reused: the gate/up schedule's pages are out
        }
        for (uint32_t i = 0; i < NC * SW; ++i) {
            sch[i] = 0;
        }
        for (uint32_t q = 0; q < n; ++q) {
            const uint32_t* u = un + 4 * q;
            const uint32_t i = at[u[2]]++;
            const uint32_t rnd = i / NC, p = i % NC;
            uint32_t* d = sch + ((rnd & 1) ? NC - 1 - p : p) * SW;
            d[0] += 1;
            d[1 + 4 * rnd] = u[0];
            d[2 + 4 * rnd] = u[1];
            d[3 + 4 * rnd] = u[2];
            d[4 + 4 * rnd] = u[3];
        }
        for (uint32_t c = 0; c < NC; ++c) {
            noc_async_write(reinterpret_cast<uint32_t>(sch + c * SW), (g ? sD : sG).get_noc_addr(c), SW * 4);
        }
    }
    noc_async_write_barrier();
}
