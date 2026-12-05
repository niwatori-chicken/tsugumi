// MoE decode, down — writer: the core's NN partial-sum tiles -> row tile g, columns cb*NN.. of P [G*32, H].
// CT: 0 NN, 1 Nt, 2 G, accessor OUT.  common RT: 0 addr OUT.  CB 2 out.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;  // compute grid width (define)
    constexpr uint32_t NN = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr auto aO = TensorAccessorArgs<3>();
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(0));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();  // row-major core index
    const uint32_t cb = core % (Nt / NN), g = core / (Nt / NN);
    if (g >= G) {
        return;
    }
    Noc noc;
    CircularBuffer co(2);
    co.wait_front(NN);
    for (uint32_t n = 0; n < NN; ++n) {
        noc.async_write(co, sO, 2048, {.offset_bytes = n * 2048}, {.page_id = g * Nt + cb * NN + n});
    }
    noc.async_write_barrier();
    co.pop_front(NN);
}
