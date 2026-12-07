// Qwen4 attention over the row-major FP8 KV cache (doc/14, QSA) — writer, NU units per core.
// NORM 0: partial O (RT x HDT), m (RT), l (RT) fp32 tiles to PART (as gqa_attn_writer.cpp):
//   page of (s, g, r, j) = ((s * NKV + g) * RT + r) * (HDT + 2) + j   (j < HDT: O, HDT: m, HDT+1: l)
// NORM 1: O / l bf16 tiles to OUT [1, NH, T, HD]: page ((g * GH + r) * TT + qt) * HDT + d
// NORM 2 (reader QMODE 2): the unit's tile (row h' * 4 + t: head g*GH + h', token 4qt + t) to OUT [1, 1, T, NH*HD]
//   (the heads concatenated), as 128 B face-row runs: page (4qt / 32) * NH * HDT + (g * GH + h') * HDT + d
// CT: 0 RT, 1 HDT, 2 NKV, 3 NORM, 4 GH, 5 TT, then accessor PART / OUT.  RT: 0 addr, 1 NU, then per unit: g, s, qt
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_FB = 15, c_FO = 16, c_FM = 17, c_FL = 18;

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0);
    constexpr uint32_t HDT = get_compile_time_arg_val(1);
    constexpr uint32_t NKV = get_compile_time_arg_val(2);
    constexpr uint32_t NORM = get_compile_time_arg_val(3);
    constexpr uint32_t GH = get_compile_time_arg_val(4);
    constexpr uint32_t TT = get_compile_time_arg_val(5);
    constexpr auto aO = TensorAccessorArgs<6>();
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(0));
    const uint32_t NU = get_arg_val<uint32_t>(1);
    constexpr uint32_t J = HDT + 2;
    Noc noc;
    CircularBuffer fb(c_FB), fo(c_FO), fm(c_FM), fl(c_FL);
    for (uint32_t u = 0; u < NU; ++u) {
        const uint32_t g = get_arg_val<uint32_t>(2 + 3 * u);
        const uint32_t s = get_arg_val<uint32_t>(3 + 3 * u);
        const uint32_t qt = get_arg_val<uint32_t>(4 + 3 * u);
        if constexpr (NORM == 2) {
            const uint32_t q0 = qt * 4, so = (q0 & 15) * 32, sf = ((q0 & 31) >> 4) * 2;
            const uint32_t pbase = (q0 / 32) * NKV * GH * HDT;
            for (uint32_t d = 0; d < HDT; ++d) {
                fb.wait_front(1);
                const uint32_t l1 = fb.get_read_ptr();
                for (uint32_t h = 0; h < GH; ++h) {
                    const uint32_t page = pbase + (g * GH + h) * HDT + d;
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_write(l1 + ((h >> 2) * 2 + f) * 512 + (h & 3) * 128,
                                        sO.get_noc_addr(page, (sf + f) * 512 + so), 128);
                    }
                }
                noc.async_write_barrier();
                fb.pop_front(1);
            }
            continue;
        }
        if constexpr (NORM) {
            for (uint32_t r = 0; r < RT; ++r) {
                for (uint32_t d = 0; d < HDT; ++d) {
                    fb.wait_front(1);
                    noc.async_write(fb, sO, 2048, {.offset_bytes = 0}, {.page_id = ((g * GH + r) * TT + qt) * HDT + d});
                    noc.async_write_barrier();
                    fb.pop_front(1);
                }
            }
            continue;
        }
        for (uint32_t r = 0; r < RT; ++r) {
            const uint32_t page0 = ((s * NKV + g) * RT + r) * J;
            for (uint32_t d = 0; d < HDT; ++d) {
                fo.wait_front(1);
                noc.async_write(fo, sO, 4096, {.offset_bytes = 0}, {.page_id = page0 + d});
                noc.async_write_barrier();
                fo.pop_front(1);
            }
        }
        for (uint32_t r = 0; r < RT; ++r) {
            const uint32_t page0 = ((s * NKV + g) * RT + r) * J;
            fm.wait_front(1);
            noc.async_write(fm, sO, 4096, {.offset_bytes = 0}, {.page_id = page0 + HDT});
            fl.wait_front(1);
            noc.async_write(fl, sO, 4096, {.offset_bytes = 0}, {.page_id = page0 + HDT + 1});
            noc.async_write_barrier();
            fm.pop_front(1);
            fl.pop_front(1);
        }
    }
}
