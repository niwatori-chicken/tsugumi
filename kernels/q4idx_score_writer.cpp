// Qwen4 indexer scores (doc/14, QSA) — writer: rows tl < TPT of each output tile (query (rt0 + r) * TPT + tl, 32
// blocks of chunk c) -> OUT row t at block c*32; then the unit's share of the blocks past the visible chunks,
// [nch*32, NBPAD), filled with the large negative value (rows of the group).
//   OUT : bf16 row-major [T, NBPAD] (page = row)
// CT: 0 T, 1 TPT, 2 RG, 3 NQT, 4 S, 5 POSB, then accessors OUT, POS.  RT: 0, 1 addrs, 2 NBPAD, 3 NU, per unit rg, s
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_O = 16, c_ST = 17, c_NEG = 18, c_POS = 19;

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t TPT = get_compile_time_arg_val(1);
    constexpr uint32_t RG = get_compile_time_arg_val(2);
    constexpr uint32_t NQT = get_compile_time_arg_val(3);
    constexpr uint32_t S = get_compile_time_arg_val(4);
    constexpr uint32_t POSB = get_compile_time_arg_val(5);
    constexpr auto aO = TensorAccessorArgs<6>();
    constexpr auto aP = TensorAccessorArgs<aO.next_compile_time_args_offset()>();
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(0));
    const auto sP = TensorAccessor(aP, get_arg_val<uint32_t>(1));
    const uint32_t NBPAD = get_arg_val<uint32_t>(2);
    const uint32_t NU = get_arg_val<uint32_t>(3);
    Noc noc;
    CircularBuffer co(c_O), cst(c_ST), cneg(c_NEG), cpos(c_POS);
    cpos.reserve_back(1);
    cst.reserve_back(1);
    cneg.reserve_back(1);
    noc.async_read(sP, cpos, POSB, {.page_id = 0}, {.offset_bytes = 0});
    volatile tt_l1_ptr uint32_t* nb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cneg.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) nb[i] = 0xC6EAC6EAu;
    noc.async_read_barrier();
    const uint32_t P0 = (uint32_t)reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpos.get_write_ptr())[0];
    const uint32_t stb = cst.get_write_ptr();
    for (uint32_t u = 0; u < NU; ++u) {
        const uint32_t rg = get_arg_val<uint32_t>(4 + 2 * u);
        const uint32_t s = get_arg_val<uint32_t>(5 + 2 * u);
        const uint32_t rt0 = rg * RG;
        const uint32_t nrt = NQT - rt0 < RG ? NQT - rt0 : RG;
        const uint32_t tbeg = rt0 * TPT;
        const uint32_t tend = (rt0 + nrt) * TPT < T ? (rt0 + nrt) * TPT : T;
        const uint32_t nb_hi = (P0 + tend) / 4;
        const uint32_t nch = (nb_hi + 31) / 32;
        const uint32_t base_n = nch / S, rem = nch % S;
        const uint32_t c0 = s * base_n + (s < rem ? s : rem);
        const uint32_t c1 = c0 + base_n + (s < rem ? 1 : 0);
        for (uint32_t c = c0; c < c1; ++c) {
            for (uint32_t r = 0; r < nrt; ++r) {
                co.wait_front(1);
                const uint32_t ob = co.get_read_ptr();
                for (uint32_t tl = 0; tl < TPT; ++tl) {
                    const uint32_t t = (rt0 + r) * TPT + tl;
                    if (t >= T) break;
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb + tl * 64);
                    for (uint32_t f = 0; f < 2; ++f) {
                        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            ob + (((tl >> 4) * 2 + f) * 256 + (tl & 15) * 16) * 2);
                        for (uint32_t w = 0; w < 8; ++w) dst[f * 8 + w] = src[w];
                    }
                    noc.async_write(cst, sO, 64, {.offset_bytes = tl * 64}, {.page_id = t, .offset_bytes = c * 64});
                }
                noc.async_write_barrier();
                co.pop_front(1);
            }
        }
        // fill [nch*32, NBPAD) for rows tbeg..tend-1: this split's share, in 32-block (64 B) units
        const uint32_t fu = (NBPAD - nch * 32) / 32;
        const uint32_t fb = fu / S, fr = fu % S;
        const uint32_t f0 = s * fb + (s < fr ? s : fr), f1 = f0 + fb + (s < fr ? 1 : 0);
        for (uint32_t t = tbeg; t < tend; ++t) {
            for (uint32_t f = f0; f < f1;) {
                const uint32_t n = f1 - f < 32 ? f1 - f : 32;  // up to 2 KB per write
                noc.async_write(cneg, sO, n * 64, {.offset_bytes = 0},
                                {.page_id = t, .offset_bytes = (nch * 32 + f * 32) * 2});
                f += n;
            }
        }
        noc.async_write_barrier();
    }
}
