// Qwen4 hyper-connection up projection + mixing (large-T prefill) — writer: the JB output tiles of each unit (as
// hc_upmix_reader.cpp) -> A [TT*32, Ht*32]. CT: 0 Ht, 1 TT, 2 NC, 3 JB, accessor A. common RT: 0 addr A. CB 3.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t JB = get_compile_time_arg_val(3);
    constexpr auto aO = TensorAccessorArgs<4>();
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t NU = (Ht / JB) * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer co(3);
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t jg = u / TT, tt = u % TT;
        for (uint32_t jl = 0; jl < JB; ++jl) {
            co.wait_front(1);
            noc.async_write(co, sO, 2048, {.offset_bytes = 0}, {.page_id = tt * Ht + jg * JB + jl});
            noc_async_writes_flushed();
            co.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
