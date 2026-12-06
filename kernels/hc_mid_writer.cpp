// Qwen4 hyper-connection, after the down projection — writer: core n's tile -> page n of ACT [32, NA*32] (n < NA)
// or page 0 of INJ [32, 32] (n == NA). CT: 0 Nt, 1 NA, accessors ACT, INJ. common RT: their addresses. CB 1.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t NA = get_compile_time_arg_val(1);
    constexpr auto aX = TensorAccessorArgs<2>();
    constexpr auto aI = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(1));
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    Noc noc;
    CircularBuffer co(1);
    co.wait_front(1);
    if (n < NA) {
        noc.async_write(co, sX, 2048, {.offset_bytes = 0}, {.page_id = n});
    } else {
        noc.async_write(co, sI, 2048, {.offset_bytes = 0}, {.page_id = 0});
    }
    noc.async_write_barrier();
    co.pop_front(1);
}
