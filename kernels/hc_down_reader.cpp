// Qwen4 hyper-connection, down projection (split K) — reader. P[g] = A[:, Kg] @ W[Kg, :] for the K group g:
// core c owns output column tiles (c % NB)*NN.. (NB = Nt/NN) of K group g = c / NB (cores with g >= G idle).
// A [32 rows of 32-row tiles; K tile k is page k] (the stacked-stream residual [HC*32, H]: page s*Ht + j is
// K tile s*Ht + j, i.e. stream s, column tile j), W [K, Nt*32] tiles (page k*Nt + n).
// CT: 0 Kt (K tiles per group), 1 Nt, 2 NN, 3 G, 4 W tile bytes, accessors A, W. common RT: 0 addr A, 1 addr W.
// CBs: 0 A (Kt), 1 W (Kt*NN).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NN = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t WB = get_compile_time_arg_val(4);
    constexpr auto aA = TensorAccessorArgs<5>();
    constexpr auto aW = TensorAccessorArgs<aA.next_compile_time_args_offset()>();
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    constexpr uint32_t NB = Nt / NN;
    const uint32_t cb = core % NB, g = core / NB;
    if (g >= G) {
        return;
    }
    Noc noc;
    CircularBuffer ca(0), cw(1);
    const uint32_t k0 = g * Kt, c0 = cb * NN;
    cw.reserve_back(Kt * NN);
    uint32_t off = 0;
    for (uint32_t k = 0; k < Kt; ++k) {
        for (uint32_t n = 0; n < NN; ++n) {
            noc.async_read(sW, cw, WB, {.page_id = (k0 + k) * Nt + c0 + n}, {.offset_bytes = off});
            off += WB;
        }
    }
    ca.reserve_back(Kt);
    for (uint32_t k = 0; k < Kt; ++k) {
        noc.async_read(sA, ca, 2048, {.page_id = k0 + k}, {.offset_bytes = k * 2048});
    }
    noc.async_read_barrier();
    ca.push_back(Kt);
    cw.push_back(Kt * NN);
}
