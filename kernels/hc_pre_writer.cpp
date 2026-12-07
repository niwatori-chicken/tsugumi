// Qwen4 large-T prefill: injection + RMS statistics (see hc_pre_reader.cpp) — writer: H' tiles (INJ 1) and the R tile
// of every unit. CT: 0 Ht, 1 TT, 2 HC, 3 NC, 4 INJ, accessors H', R. common RT: their addresses.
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
    constexpr auto aH = TensorAccessorArgs<5>();
    constexpr auto aR = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(0));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t NU = HC * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer cho(4), cr(6);
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        if constexpr (INJ) {
            for (uint32_t j = 0; j < Ht; ++j) {
                cho.wait_front(1);
                noc.async_write(cho, sH, 2048, {.offset_bytes = 0}, {.page_id = u * Ht + j});
                noc_async_writes_flushed();
                cho.pop_front(1);
            }
        }
        cr.wait_front(1);
        noc.async_write(cr, sR, 2048, {.offset_bytes = 0}, {.page_id = u});
        noc_async_writes_flushed();
        cr.pop_front(1);
    }
    noc.async_write_barrier();
}
