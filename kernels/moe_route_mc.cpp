// MoE large-T prefill: the routing schedule on the device, on C + 2 cores (tsugumi/moe.py _pf_route). Same outputs
// as moe_route.cpp (one core, ~0.8 ms: the in-order RISC-V pays ~20 cycles an entry), see there for the formats.
// Workers w < C: tokens [w*TPW, (w+1)*TPW).
//   1 fill their share of SRC (pages w, w + C, ...) with T, read their index / weight faces, count per expert
//   2 write the counts to the coordinator's (core 0) table H [C][E], increment its semaphore 0; the coordinator
//     waits for C and raises semaphore 1 on every core
//   3 read H, toff[e] (all counts), own first row of expert e = toff[e] * 32 + counts of earlier workers; scatter:
//     the TBL rows of their tokens, SRC entries by inline writes (SRC is an L1 tensor)
// Cores C, C + 1: after step 2, the gate/up resp. down GEMM schedule (as moe_route.cpp).
// CT: 0 T, 1 K, 2 E, 3 Rm, 4 NC, 5 U, 6 SW, 7 NRMAX, 8 NS_G, 9 NSTEP_G, 10 NS_D, 11 NSTEP_D, 12 C, accessors IDX, WS,
// SRC, TBL, SG, SD.  Common RT: 6 addresses, then the NOC x, y of cores 0 .. C + 1.  CB 0: scratch.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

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
    constexpr uint32_t C = get_compile_time_arg_val(12);
    constexpr auto aI = TensorAccessorArgs<13>();
    constexpr auto aW = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    constexpr auto aS = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aT = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    constexpr auto aG = TensorAccessorArgs<aT.next_compile_time_args_offset()>();
    constexpr auto aD = TensorAccessorArgs<aG.next_compile_time_args_offset()>();
    static_assert(K <= 16 && K % 2 == 0 && T % (32 * C) == 0 && Rm % 32 == 0);
    constexpr uint32_t TPW = T / C;  // tokens of a worker
    constexpr uint32_t TTW = TPW / 32;
    constexpr uint32_t NU = NC * U;
    const uint32_t me = get_absolute_logical_y() * GRID_X + get_absolute_logical_x();
    if (me >= C + 2) {
        return;
    }
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(2));
    const auto sT = TensorAccessor(aT, get_common_arg_val<uint32_t>(3));
    const auto sG = TensorAccessor(aG, get_common_arg_val<uint32_t>(4));
    const auto sD = TensorAccessor(aD, get_common_arg_val<uint32_t>(5));
    auto noc_of = [](uint32_t c, uint32_t addr) -> uint64_t {
        return get_noc_addr(get_common_arg_val<uint32_t>(6 + 2 * c), get_common_arg_val<uint32_t>(7 + 2 * c), addr);
    };

    static uint32_t cnt[E], run[E];
    uint32_t l1 = CircularBuffer(0).get_write_ptr();
    uint32_t* H = reinterpret_cast<uint32_t*>(l1);  // [C][E] (the coordinator's is the gathered one)
    const uint32_t l1_H = l1;
    l1 += C * E * 4;
    const uint32_t l1_idx = l1;
    l1 += TTW * 1024;
    const uint32_t l1_w = l1;
    l1 += TTW * 1024;
    uint32_t* tbl = reinterpret_cast<uint32_t*>(l1);
    l1 += TPW * 2 * K * 4;
    uint32_t* fill = reinterpret_cast<uint32_t*>(l1);  // a SRC page of T, then this worker's counts
    l1 += 128 + E * 4;
    uint32_t* un = reinterpret_cast<uint32_t*>(l1);
    l1 += NU * 16;
    uint32_t* sch = reinterpret_cast<uint32_t*>(l1);
    l1 += NC * SW * 4;

    const uint32_t* idx = reinterpret_cast<const uint32_t*>(l1_idx);
    const uint32_t* wv = reinterpret_cast<const uint32_t*>(l1_w);
    if (me < C) {
        for (uint32_t tt = 0; tt < TTW; ++tt) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(sI.get_noc_addr(me * TTW + tt, f * 1024), l1_idx + (tt * 2 + f) * 512, 512);
                noc_async_read(sW.get_noc_addr(me * TTW + tt, f * 1024), l1_w + (tt * 2 + f) * 512, 512);
            }
        }
        for (uint32_t i = 0; i < 32; ++i) {
            fill[i] = T;
        }
        for (uint32_t p = me; p < Rm / 32; p += C) {
            noc_async_write(reinterpret_cast<uint32_t>(fill), sS.get_noc_addr(p), 128);
        }
        for (uint32_t e = 0; e < E; ++e) {
            cnt[e] = 0;
        }
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        for (uint32_t t = 0; t < TPW; ++t) {
            const uint32_t* q = idx + (t >> 4) * 128 + (t & 15) * 8;
            for (uint32_t j = 0; j < K / 2; ++j) {
                const uint32_t v = q[j];
                cnt[v & 0xFFFF] += 1;
                cnt[v >> 16] += 1;
            }
        }
        uint32_t* mine = fill + 32;
        for (uint32_t e = 0; e < E; ++e) {
            mine[e] = cnt[e];
        }
        noc_async_write(reinterpret_cast<uint32_t>(mine), noc_of(0, l1_H + me * E * 4), E * 4);
        noc_async_write_barrier();  // (the SRC fill too: the scatter comes after the barrier below)
        noc_semaphore_inc(noc_of(0, get_semaphore(0)), 1);
    }
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    if (me == 0) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), C);
        for (uint32_t c = 1; c < C + 2; ++c) {
            noc_semaphore_inc(noc_of(c, get_semaphore(1)), 1);
        }
    } else {
        noc_semaphore_wait(go, 1);
        noc_async_read(noc_of(0, l1_H), l1_H, C * E * 4);
        noc_async_read_barrier();
    }
    asm volatile("" ::: "memory");
    // toff in run (rows), then this worker's first row per expert
    uint32_t o = 0;
    for (uint32_t e = 0; e < E; ++e) {
        uint32_t tot = 0, before = 0;
        for (uint32_t c = 0; c < C; ++c) {
            const uint32_t h = H[c * E + e];
            before += c < me ? h : 0;
            tot += h;
        }
        cnt[e] = tot;
        run[e] = o * 32 + before;
        o += (tot + 31) / 32;
    }
    if (me < C) {
        for (uint32_t t = 0; t < TPW; ++t) {
            const uint32_t b = (t >> 4) * 128 + (t & 15) * 8;
            const uint32_t* q = idx + b;
            const uint32_t* w = wv + b;
            uint32_t* row = tbl + t * 2 * K;
            const uint32_t tg = me * TPW + t;
            for (uint32_t j = 0; j < K / 2; ++j) {
                const uint32_t v = q[j], wj = w[j];
                const uint32_t p0 = run[v & 0xFFFF]++;
                const uint32_t p1 = run[v >> 16]++;
                // SRC word: token, routing weight (bf16) in the high half (moe_gemm WSCALE)
                noc_inline_dw_write(sS.get_noc_addr(p0 >> 5, (p0 & 31) * 4), tg | (wj << 16));
                noc_inline_dw_write(sS.get_noc_addr(p1 >> 5, (p1 & 31) * 4), tg | (wj & 0xFFFF0000));
                row[2 * j] = p0;
                row[2 * j + 1] = p1;
                row[K + 2 * j] = wj & 0xFFFF;
                row[K + 2 * j + 1] = wj >> 16;
            }
            noc_async_write(reinterpret_cast<uint32_t>(row), sT.get_noc_addr(tg), 2 * K * 4);
        }
    } else {
        // a GEMM schedule: units in (e, chunk, slice) order, counting sort by nr (biggest first, stable), snake deal
        const uint32_t g = me - C;
        const uint32_t ns = g ? NS_D : NS_G, nstep = g ? NSTEP_D : NSTEP_G;
        uint32_t nb[NRMAX + 1];
        for (uint32_t r = 0; r <= NRMAX; ++r) {
            nb[r] = 0;
        }
        uint32_t n = 0, toff = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t te = (cnt[e] + 31) / 32;
            for (uint32_t a = 0; a < te; a += NRMAX) {
                const uint32_t nr = te - a < NRMAX ? te - a : NRMAX;
                nb[nr] += ns;
                for (uint32_t s = 0; s < ns; ++s) {
                    uint32_t* u = un + 4 * n++;
                    u[0] = e;
                    u[1] = toff + a;
                    u[2] = nr;
                    u[3] = s * nstep;
                }
            }
            toff += te;
        }
        uint32_t at[NRMAX + 1];
        uint32_t acc = 0;
        for (uint32_t r = NRMAX; r >= 1; --r) {
            at[r] = acc;
            acc += nb[r];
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
