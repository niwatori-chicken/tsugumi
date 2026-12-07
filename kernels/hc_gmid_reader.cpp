// Qwen4 large-T prefill gated residual, after the down projection of the unnormalized streams (HCKernels.gmid,
// doc/14) — reader. d[t, n] = sum_s R[s, t] * D[s, t, n];  n < NA: ACT = silu(d);  n = NA (INJ): INJ_s = 2 sigmoid(d[:, s])
// in every column.
//   D : [1, HC, T, (NA + INJ) * 32] fp32 TILE (page (s * TT + tt) * Nt + n);  R : [1, HC, T, 32] bf16 (page s * TT + tt)
//   CONST: HCKernels.const (pages 10 + s: B_s, row s = 1: x @ B_s = x[:, s] in every column)
// Units u = tt * Nt + n, core c: [c * NU / NC, (c + 1) * NU / NC). CT: 0 Nt, 1 TT, 2 HC, 3 NC, 4 INJ, accessors D, R,
// CONST. common RT: their addresses.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t INJ = get_compile_time_arg_val(4);
    constexpr auto aD = TensorAccessorArgs<5>();
    constexpr auto aR = TensorAccessorArgs<aD.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aR.next_compile_time_args_offset()>();
    const auto sD = TensorAccessor(aD, get_common_arg_val<uint32_t>(0));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(1));
    const auto sC = TensorAccessor(aC, get_common_arg_val<uint32_t>(2));
    constexpr uint32_t NU = Nt * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer cd(0), cr(1), cc(2);
    if constexpr (INJ) {
        cc.reserve_back(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_read(sC, cc, 2048, {.page_id = 10 + s}, {.offset_bytes = s * 2048});
        }
        noc.async_read_barrier();
        cc.push_back(HC);
    }
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t tt = u / Nt, n = u % Nt;
        cd.reserve_back(HC);
        cr.reserve_back(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_read(sD, cd, 4096, {.page_id = (s * TT + tt) * Nt + n}, {.offset_bytes = s * 4096});
            noc.async_read(sR, cr, 2048, {.page_id = s * TT + tt}, {.offset_bytes = s * 2048});
        }
        noc.async_read_barrier();
        cd.push_back(HC);
        cr.push_back(HC);
    }
}
