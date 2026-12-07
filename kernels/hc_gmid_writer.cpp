// Qwen4 large-T prefill gated residual, the middle (see hc_gmid_reader.cpp) — writer: ACT [1, 1, T, NA * 32]
// (page tt * NA + n), INJ [1, HC, T, 32] (page s * TT + tt). CT: 0 Nt, 1 TT, 2 HC, 3 NC, 4 INJ, accessors ACT, INJ.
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
    constexpr auto aA = TensorAccessorArgs<5>();
    constexpr auto aJ = TensorAccessorArgs<aA.next_compile_time_args_offset()>();
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    const auto sJ = TensorAccessor(aJ, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t NA = Nt - INJ;
    constexpr uint32_t NU = Nt * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer ca(3), cj(5);
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t tt = u / Nt, n = u % Nt;
        if (n < NA) {
            ca.wait_front(1);
            noc.async_write(ca, sA, 2048, {.offset_bytes = 0}, {.page_id = tt * NA + n});
            noc_async_writes_flushed();
            ca.pop_front(1);
        } else {
            for (uint32_t s = 0; s < HC; ++s) {
                cj.wait_front(1);
                noc.async_write(cj, sJ, 2048, {.offset_bytes = 0}, {.page_id = s * TT + tt});
                noc_async_writes_flushed();
                cj.pop_front(1);
            }
        }
    }
    noc.async_write_barrier();
}
