// MoE decode, final combine — reader: core n (< Nt) owns output column tile n of
//   out = sum_g P[g] + S * sigmoid(sg)      (P: the down kernel's G partial sums, S: shared expert output,
//                                              sg: the shared gate logit, column E of the router output R)
// CT: 0 Nt (tiles of H), 1 G, 2 SGT (R's tile holding the shared gate logit in its column 0), accessors P, S, R.
// common RT: their addresses.  CBs: 0 R tile, 1 S tile, 2 P tiles (G).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr uint32_t SGT = get_compile_time_arg_val(2);
    constexpr auto aP = TensorAccessorArgs<3>();
    constexpr auto aS = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    const auto sP = TensorAccessor(aP, get_common_arg_val<uint32_t>(0));
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(1));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(2));
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    Noc noc;
    CircularBuffer cr(0), cs(1), cp(2);
    cr.reserve_back(1);
    cs.reserve_back(1);
    cp.reserve_back(G);
    noc.async_read(sR, cr, 2048, {.page_id = SGT}, {.offset_bytes = 0});
    noc.async_read(sS, cs, 2048, {.page_id = n}, {.offset_bytes = 0});
    for (uint32_t g = 0; g < G; ++g) {
        noc.async_read(sP, cp, 2048, {.page_id = g * Nt + n}, {.offset_bytes = g * 2048});
    }
    noc.async_read_barrier();
    cr.push_back(1);
    cs.push_back(1);
    cp.push_back(G);
}
