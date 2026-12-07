// Qwen4 indexer scores (doc/14, QSA) — reader. score[t, b] = sum_h relu(q[t, h] . k[b]) (q pre-scaled by
// 1/sqrt(128)) for the blocks b visible to query t (b < nvis(t) = (pos(t) + 1) / 4), the rest a large negative
// value; row-major bf16 out [T, NBPAD] for ttnn's topk.
// Q row tiles: TPT queries x 4 heads, row h * TPT + tl = head h of query rt * TPT + tl. A unit = (row group rg of RG
// row tiles, split s of the group's key chunks): 32 blocks per chunk, chunks [0, ceil(nb_hi / 32)) with nb_hi =
// nvis of the group's last query; split s takes [s*nch/S, (s+1)*nch/S).
//   Q   : [1, T, 4 (pad 32), 128] bf16 TILE (page t * 4 + kd, row h), normed + roped, pre-scaled
//   KC  : bf16 row-major, page = 16 blocks (one 64-token page) x 128: page of b = PT[b / 16], row b % 16
// Pushes per unit: info (nloc, c0, P0, nrt), Q (nrt * 4 tiles, zero outside the queries), per chunk: KC rows
// (4 pages: 32 rows x 256 B), mask tiles for the (chunk, row tile) pairs with (c+1)*32 > nvis(first query of rt).
//   H   : bf16 tile, the head-sum matrix (pushed once to c_H)
// CT: 0 T, 1 TPT, 2 RG, 3 NQT, 4 S, 5 POSB, 6 PTB, then accessors Q, KC, POS, PT, H.  RT: 0..4 addrs, 5 NU, per unit rg, s
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_Q = 0, c_KR = 1, c_H = 4, c_MASK = 5, c_INFO = 6, c_SCR = 7, c_PT = 8;
constexpr uint16_t NEG = 0xC6EA;  // bf16 -29952

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t TPT = get_compile_time_arg_val(1);
    constexpr uint32_t RG = get_compile_time_arg_val(2);
    constexpr uint32_t NQT = get_compile_time_arg_val(3);
    constexpr uint32_t S = get_compile_time_arg_val(4);
    constexpr uint32_t POSB = get_compile_time_arg_val(5);
    constexpr uint32_t PTB = get_compile_time_arg_val(6);
    constexpr auto aQ = TensorAccessorArgs<7>();
    constexpr auto aK = TensorAccessorArgs<aQ.next_compile_time_args_offset()>();
    constexpr auto aP = TensorAccessorArgs<aK.next_compile_time_args_offset()>();
    constexpr auto aT = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aH = TensorAccessorArgs<aT.next_compile_time_args_offset()>();
    const auto sQ = TensorAccessor(aQ, get_arg_val<uint32_t>(0));
    const auto sK = TensorAccessor(aK, get_arg_val<uint32_t>(1));
    const auto sP = TensorAccessor(aP, get_arg_val<uint32_t>(2));
    const auto sT = TensorAccessor(aT, get_arg_val<uint32_t>(3));
    const auto sH = TensorAccessor(aH, get_arg_val<uint32_t>(4));
    const uint32_t NU = get_arg_val<uint32_t>(5);
    Noc noc;
    CircularBuffer ch(c_H);
    ch.reserve_back(1);
    noc.async_read(sH, ch, 2048, {.page_id = 0}, {.offset_bytes = 0});
    CircularBuffer cq(c_Q), ckr(c_KR), cm(c_MASK), info(c_INFO), scr(c_SCR), cpt(c_PT);
    scr.reserve_back(4);
    cpt.reserve_back(1);
    const uint32_t sbase = scr.get_write_ptr();
    noc.async_read(sP, scr, POSB, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sT, cpt, PTB, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    const uint32_t P0 = (uint32_t)reinterpret_cast<volatile tt_l1_ptr int32_t*>(sbase)[0];
    volatile tt_l1_ptr int32_t* PT = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpt.get_write_ptr());
    ch.push_back(1);

    for (uint32_t u = 0; u < NU; ++u) {
        const uint32_t rg = get_arg_val<uint32_t>(6 + 2 * u);
        const uint32_t s = get_arg_val<uint32_t>(7 + 2 * u);
        const uint32_t rt0 = rg * RG;
        const uint32_t nrt = NQT - rt0 < RG ? NQT - rt0 : RG;
        const uint32_t tend = (rt0 + nrt) * TPT < T ? (rt0 + nrt) * TPT : T;
        const uint32_t nb_hi = (P0 + tend) / 4;  // nvis of the group's last query
        const uint32_t nch = (nb_hi + 31) / 32;
        const uint32_t base_n = nch / S, rem = nch % S;
        const uint32_t c0 = s * base_n + (s < rem ? s : rem);
        const uint32_t c1 = c0 + base_n + (s < rem ? 1 : 0);
        info.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
            w[0] = c1 - c0;
            w[1] = c0;
            w[2] = P0;
            w[3] = nrt;
            w[4] = rt0;
        }
        info.push_back(1);
        if (c1 == c0) continue;
        // ---- Q: row h*TPT + tl of tile (rt, kd) = row h of source tile (t = rt*TPT + tl, kd) ----
        cq.reserve_back(nrt * 4);
        const uint32_t qbase = cq.get_write_ptr();
        volatile tt_l1_ptr uint32_t* qz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qbase);
        for (uint32_t i = 0; i < nrt * 4 * 512; ++i) qz[i] = 0;
        for (uint32_t r = 0; r < nrt; ++r) {
            for (uint32_t tl = 0; tl < TPT; ++tl) {
                const uint32_t t = (rt0 + r) * TPT + tl;
                if (t >= T) break;
                for (uint32_t kd = 0; kd < 4; ++kd) {
                    noc.async_read(sQ, scr, 2048, {.page_id = t * 4 + kd}, {.offset_bytes = kd * 2048});
                }
                noc.async_read_barrier();
                for (uint32_t h = 0; h < 4; ++h) {
                    const uint32_t rr = h * TPT + tl;
                    for (uint32_t kd = 0; kd < 4; ++kd) {
                        for (uint32_t f = 0; f < 2; ++f) {
                            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                qbase + (r * 4 + kd) * 2048 + (((rr >> 4) * 2 + f) * 256 + (rr & 15) * 16) * 2);
                            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                sbase + kd * 2048 + (f * 256 + h * 16) * 2);
                            for (uint32_t w = 0; w < 8; ++w) dst[w] = src[w];
                        }
                    }
                }
            }
        }
        cq.push_back(nrt * 4);
        // ---- chunks ----
        for (uint32_t c = c0; c < c1; ++c) {
            const uint32_t b0 = c * 32;
            ckr.reserve_back(4);
            noc.async_read(sK, ckr, 4096, {.page_id = (uint32_t)PT[b0 / 16]}, {.offset_bytes = 0});
            // the second half may lie past the allocated pages: then reread the first (finite, masked)
            const uint32_t b1 = b0 + 16 < nb_hi ? b0 + 16 : b0;
            noc.async_read(sK, ckr, 4096, {.page_id = (uint32_t)PT[b1 / 16]}, {.offset_bytes = 4096});
            noc.async_read_barrier();
            ckr.push_back(4);
            for (uint32_t r = 0; r < nrt; ++r) {
                const uint32_t tf = (rt0 + r) * TPT;
                if ((c + 1) * 32 <= (P0 + tf + 1) / 4) continue;  // every block visible to every query of rt
                cm.reserve_back(1);
                volatile tt_l1_ptr uint16_t* m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
                for (uint32_t rr = 0; rr < 32; ++rr) {
                    const uint32_t t = tf + rr;
                    const uint32_t nv = (rr < TPT && t < T) ? (P0 + t + 1) / 4 : 0xffffffffu;
                    for (uint32_t col = 0; col < 32; ++col) {
                        m[((rr >> 4) * 2 + (col >> 4)) * 256 + (rr & 15) * 16 + (col & 15)] =
                            (b0 + col < nv) ? (uint16_t)0 : NEG;
                    }
                }
                cm.push_back(1);
            }
        }
    }
}
