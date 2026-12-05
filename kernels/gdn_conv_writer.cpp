// GDN short conv of a T-row step — writer: per column tile, the new history (CB 6) to Hc and the conv output
// (CB 7) to OUT; the gate core (index NC, when NAB > 0) writes GE (CB 11) and BE (CB 12), NAB fp32 tiles each.
// CT: 0 Ct, 1 NC, 2 NAB, accessors HC, OUT, GE, BE.  common RT: their addresses.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t NAB = get_compile_time_arg_val(2);
    constexpr auto aHC = TensorAccessorArgs<3>();
    constexpr auto aO = TensorAccessorArgs<aHC.next_compile_time_args_offset()>();
    constexpr auto aGE = TensorAccessorArgs<aO.next_compile_time_args_offset()>();
    constexpr auto aBE = TensorAccessorArgs<aGE.next_compile_time_args_offset()>();
    const auto sHC = TensorAccessor(aHC, get_common_arg_val<uint32_t>(0));
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(1));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    Noc noc;
    if (NAB > 0 && core == NC) {
        const auto sGE = TensorAccessor(aGE, get_common_arg_val<uint32_t>(2));
        const auto sBE = TensorAccessor(aBE, get_common_arg_val<uint32_t>(3));
        CircularBuffer cge(11), cbe(12);
        cge.wait_front(NAB);
        cbe.wait_front(NAB);
        for (uint32_t i = 0; i < NAB; ++i) {
            noc.async_write(cge, sGE, 4096, {.offset_bytes = i * 4096}, {.page_id = i});
            noc.async_write(cbe, sBE, 4096, {.offset_bytes = i * 4096}, {.page_id = i});
        }
        noc.async_write_barrier();
        cge.pop_front(NAB);
        cbe.pop_front(NAB);
        return;
    }
    if (core >= Ct || core >= NC) {
        return;
    }
    CircularBuffer chn(6), co(7);
    for (uint32_t c = core; c < Ct; c += NC) {
        chn.wait_front(1);
        noc.async_write(chn, sHC, 2048, {.offset_bytes = 0}, {.page_id = c});
        co.wait_front(1);
        noc.async_write(co, sO, 2048, {.offset_bytes = 0}, {.page_id = c});
        noc.async_write_barrier();
        chn.pop_front(1);
        co.pop_front(1);
    }
}
