// Qwen4 large-T prefill, gated residual down projection (doc/14, GR) — reader: the core's rows of A.
//   D_s [T, Nt*32] = A_s [T, Kt*32] @ W_s,  s = stream (HC of them); A [1,HC,T,Kt*32] bf16 TILE.
// The cores of stream s form one rectangle (W_s is multicast to it by the writer); a core takes row tiles
// [r0, r0 + NR) of its stream and all Nt column tiles, so A is read once.
// CT: 0 Mt, 1 Kt, then accessor A.  RT: 0 A addr, 1 s, 2 r0, 3 NR
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr auto aA = TensorAccessorArgs<2>();
    const auto sA = TensorAccessor(aA, get_arg_val<uint32_t>(0));
    const uint32_t s = get_arg_val<uint32_t>(1), r0 = get_arg_val<uint32_t>(2), NR = get_arg_val<uint32_t>(3);
    constexpr uint32_t TB = 2048;
    Noc noc;
    CircularBuffer ca(0);
    for (uint32_t r = 0; r < NR; ++r) {  // one row tile at a time: the compute starts on row 0 early
        ca.reserve_back(Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            noc.async_read(sA, ca, TB, {.page_id = (s * Mt + r0 + r) * Kt + k}, {.offset_bytes = k * TB});
        }
        noc.async_read_barrier();
        ca.push_back(Kt);
    }
}
