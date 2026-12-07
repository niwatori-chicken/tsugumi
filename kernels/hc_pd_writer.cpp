// Qwen4 hyper-connection: injection + sum of squares + down projection (see hc_pd_reader.cpp) — writer.
//   every core: its NN partial-sum tiles -> row tile g, columns cb*NN.. of P [G*32, Nt*32] (fp32)
//   cb 0 cores: SQ tile -> page g of SQ [G*32, 32] (bf16); INJ 1: h' tiles -> pages k0.. of HN [HC*32, H] (bf16)
// CT: 0 Nt, 1 NN, 2 G, 3 Kt, 4 INJ, accessors P, SQ, HN.  common RT: their addresses.  CBs 2 (P), 8 (SQ), 9 (h').
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t NN = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr uint32_t INJ = get_compile_time_arg_val(4);
    constexpr auto aP = TensorAccessorArgs<5>();
    constexpr auto aS = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aH = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    const auto sP = TensorAccessor(aP, get_common_arg_val<uint32_t>(0));
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(1));
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(2));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    const uint32_t cb = core % (Nt / NN), g = core / (Nt / NN);
    if (g >= G) {
        return;
    }
    Noc noc;
    CircularBuffer co(2), csq(8), chw(9);
    if constexpr (INJ) {
        if (cb == 0) {
            chw.wait_front(Kt);
            for (uint32_t k = 0; k < Kt; ++k) {
                noc.async_write(chw, sH, 2048, {.offset_bytes = k * 2048}, {.page_id = g * Kt + k});
            }
        }
    }
    co.wait_front(NN);
    for (uint32_t n = 0; n < NN; ++n) {
        noc.async_write(co, sP, 4096, {.offset_bytes = n * 4096}, {.page_id = g * Nt + cb * NN + n});
    }
    if (cb == 0) {
        csq.wait_front(1);
        noc.async_write(csq, sS, 2048, {.offset_bytes = 0}, {.page_id = g});
    }
    noc.async_write_barrier();
    co.pop_front(NN);
    if (cb == 0) {
        csq.pop_front(1);
        if constexpr (INJ) chw.pop_front(Kt);
    }
}
