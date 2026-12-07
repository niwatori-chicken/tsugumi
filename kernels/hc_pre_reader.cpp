// Qwen4 large-T prefill: the injection of the previous block + the RMS statistics of the streams, before a gated
// residual (tsugumi/qwen4/hc.py HCKernels.pre, doc/14) — reader.
//   H' = H + INJ_s * O   (INJ 1; INJ 0: H' = H, not written),   R[s, t] = rsqrt(mean_j H'[s, t, j]^2 + eps)
// Replaces multiply + add + rms_norm on [1, HC, T, H] (the normalized streams are never written: the down projection
// takes H' and the scaling by R comes after it, hc_gmid; the mixing kernel scales by R too).
//   H   : [1, HC, T, H] bf16 TILE (page (s * TT + tt) * Ht + j);  O : [1, 1, T, H] (page tt * Ht + j)
//   INJ : [1, HC, T, 32] bf16, the weight of stream s for token t in every column (page s * TT + tt)
//   CONST: HCKernels.const (page 0: ones)
// Units u = s * TT + tt (a row tile of one stream, Ht tiles), core c: [c * NU / NC, (c + 1) * NU / NC).
// CT: 0 Ht, 1 TT, 2 HC, 3 NC, 4 INJ, 5 B (tiles per batch), accessors H, O, INJ, CONST. common RT: their addresses.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t INJ = get_compile_time_arg_val(4);
    constexpr uint32_t B = get_compile_time_arg_val(5);
    constexpr auto aH = TensorAccessorArgs<6>();
    constexpr auto aO = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    constexpr auto aI = TensorAccessorArgs<aO.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(0));
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(1));
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(2));
    const auto sC = TensorAccessor(aC, get_common_arg_val<uint32_t>(3));
    constexpr uint32_t NU = HC * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer ch(0), co(1), ci(2), cc(3);
    cc.reserve_back(1);
    noc.async_read(sC, cc, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    cc.push_back(1);
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t tt = u % TT;
        if constexpr (INJ) {
            ci.reserve_back(1);
            noc.async_read(sI, ci, 2048, {.page_id = u}, {.offset_bytes = 0});
            noc.async_read_barrier();
            ci.push_back(1);
        }
        for (uint32_t j0 = 0; j0 < Ht; j0 += B) {
            ch.reserve_back(B);
            for (uint32_t i = 0; i < B; ++i) {
                noc.async_read(sH, ch, 2048, {.page_id = u * Ht + j0 + i}, {.offset_bytes = i * 2048});
            }
            if constexpr (INJ) {
                co.reserve_back(B);
                for (uint32_t i = 0; i < B; ++i) {
                    noc.async_read(sO, co, 2048, {.page_id = tt * Ht + j0 + i}, {.offset_bytes = i * 2048});
                }
            }
            noc.async_read_barrier();
            ch.push_back(B);
            if constexpr (INJ) co.push_back(B);
        }
    }
}
