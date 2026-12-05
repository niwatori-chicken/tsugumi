// MoE decode, final combine — writer: core n's output tile -> page n of OUT [32, H]. CT: 0 Nt, accessor OUT.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr auto aO = TensorAccessorArgs<1>();
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(0));
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    Noc noc;
    CircularBuffer co(3);
    co.wait_front(1);
    noc.async_write(co, sO, 2048, {.offset_bytes = 0}, {.page_id = n});
    noc.async_write_barrier();
    co.pop_front(1);
}
