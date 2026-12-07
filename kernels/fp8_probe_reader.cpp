// FP8 probe (scripts/qwen4_fp8_probe.py) — reader: N pages (PB bytes) -> CB 0, 8 at a time.
// CT: 0 N, 1 page bytes, accessor IN. RT: 0 address
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr auto aI = TensorAccessorArgs<2>();
    const auto sI = TensorAccessor(aI, get_arg_val<uint32_t>(0));
    Noc noc;
    CircularBuffer ci(0);
    for (uint32_t b = 0; b < N; b += 8) {
        ci.reserve_back(8);
        for (uint32_t j = 0; j < 8; ++j) {
            noc.async_read(sI, ci, PB, {.page_id = b + j}, {.offset_bytes = j * PB});
        }
        noc.async_read_barrier();
        ci.push_back(8);
    }
}
