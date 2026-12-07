// MoE large-T prefill gather — writer: block (rt, nb)'s PT tiles -> X tiles (rt, nb*PT ..). CT: 0 RT, 1 NB, 2 NC,
// 3 PT, accessor X. common RT: 0 X. CB 2.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t RT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t PT = get_compile_time_arg_val(3);
    constexpr auto aX = TensorAccessorArgs<4>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t N = RT * NB;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer co(2);
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        const uint32_t rt = q / NB, nb = q % NB;
        co.wait_front(PT);
        for (uint32_t i = 0; i < PT; ++i) {
            noc.async_write(co, sX, 2048, {.offset_bytes = i * 2048}, {.page_id = rt * NB * PT + nb * PT + i});
        }
        noc_async_writes_flushed();
        co.pop_front(PT);
    }
    noc_async_write_barrier();
}
