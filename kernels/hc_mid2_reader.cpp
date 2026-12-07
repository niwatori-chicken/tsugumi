// Qwen4 hyper-connection, after hc_pd — reader: core n (< Nt) reads column tile n of the G partial sums P
// [G*32, Nt*32] (fp32) and the G sum-of-squares tiles SQ [G*32, 32] (bf16; groups s*GS.. are stream s). The
// constant tiles (HCKernels.const 1..13: identity, E_s, M_s, B_s; HC = 4) go to CB 7.
// CT: 0 Nt, 1 G, 2 NA, 3 INJ, 4 HC, accessors P, SQ, C (HCKernels.const: 1 identity, 2.. E_s).
// common RT: 0..2 addresses.
// CBs: 0 P (G), 1 SQ (G), 7 constants (13).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr uint32_t NA = get_compile_time_arg_val(2);
    constexpr uint32_t INJ = get_compile_time_arg_val(3);
    constexpr uint32_t HC = get_compile_time_arg_val(4);
    constexpr auto aP = TensorAccessorArgs<5>();
    constexpr auto aS = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    const auto sP = TensorAccessor(aP, get_common_arg_val<uint32_t>(0));
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(1));
    const auto sC = TensorAccessor(aC, get_common_arg_val<uint32_t>(2));
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    Noc noc;
    CircularBuffer cp(0), cs(1), ci(7);
    ci.reserve_back(13);  // const tiles 1..13 (identity, E_s, M_s, B_s)
    for (uint32_t i = 0; i < 13; ++i) {
        noc.async_read(sC, ci, 2048, {.page_id = 1 + i}, {.offset_bytes = i * 2048});
    }
    cp.reserve_back(G);
    cs.reserve_back(G);
    for (uint32_t g = 0; g < G; ++g) {
        noc.async_read(sP, cp, 4096, {.page_id = g * Nt + n}, {.offset_bytes = g * 4096});
        noc.async_read(sS, cs, 2048, {.page_id = g}, {.offset_bytes = g * 2048});
    }
    noc.async_read_barrier();
    ci.push_back(13);
    cp.push_back(G);
    cs.push_back(G);
}
