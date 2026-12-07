// FP8 probe — writer: CB 16 -> pages 0..N-1 of OUT. CT: 0 N, 1 page bytes, accessor OUT. RT: 0 address
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr auto aO = TensorAccessorArgs<2>();
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(0));
    Noc noc;
    CircularBuffer co(16);
    for (uint32_t t = 0; t < N; ++t) {
        co.wait_front(1);
        noc.async_write(co, sO, PB, {.offset_bytes = 0}, {.page_id = t});
        noc.async_write_barrier();
        co.pop_front(1);
    }
}
