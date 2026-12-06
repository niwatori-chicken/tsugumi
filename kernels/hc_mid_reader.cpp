// Qwen4 hyper-connection, after the down projection — reader: core n (< Nt) reads column tile n of the G partial
// sums P [G*32, Nt*32] (fp32). CT: 0 Nt, 1 G, 2 page bytes, accessor P. common RT: 0 addr P. CB 0: G tiles.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr uint32_t PB = get_compile_time_arg_val(2);
    constexpr auto aP = TensorAccessorArgs<3>();
    const auto sP = TensorAccessor(aP, get_common_arg_val<uint32_t>(0));
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    Noc noc;
    CircularBuffer cp(0);
    cp.reserve_back(G);
    for (uint32_t g = 0; g < G; ++g) {
        noc.async_read(sP, cp, PB, {.page_id = g * Nt + n}, {.offset_bytes = g * PB});
    }
    noc.async_read_barrier();
    cp.push_back(G);
}
