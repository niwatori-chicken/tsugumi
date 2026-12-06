// Qwen4 hyper-connection, up projection + mixing — writer: core j's tile -> page j of A [32, Ht*32].
// CT: 0 Ht, accessor A. common RT: 0 addr A. CB 4.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr auto aO = TensorAccessorArgs<1>();
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(0));
    const uint32_t j = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (j >= Ht) {
        return;
    }
    Noc noc;
    CircularBuffer co(4);
    co.wait_front(1);
    noc.async_write(co, sO, 2048, {.offset_bytes = 0}, {.page_id = j});
    noc.async_write_barrier();
    co.pop_front(1);
}
