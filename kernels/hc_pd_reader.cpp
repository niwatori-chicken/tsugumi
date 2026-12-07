// Qwen4 hyper-connection: the previous block's injection + the sum of squares + the down projection (split K), one
// op (doc/14 step 4) — reader. Core c owns output column tiles (c % NB)*NN.. (NB = Nt/NN) of K group g = c / NB
// (cores with g >= G idle). K tile k of the stacked residual [HC*32, H] (page k) is stream k / Ht, column tile k % Ht;
// a group never spans two streams (Kt divides Ht).
//   INJ 1: h' = h + o * INJ4[s] (o [32, H]: page j; INJ4 [HC*32, 32]: page s, the stream's weight in every column)
//   INJ 0: h' = h
//   P[g] = h'[:, Kg] @ W[Kg, :] (unnormalized: the 1/rms of every (stream, token) is applied by hc_mid2);
//   SQ[g] = sum over the group's columns of h'^2 (every column of row t).
// CT: 0 Kt, 1 Nt, 2 NN, 3 G, 4 W tile bytes, 5 INJ, 6 Ht, accessors H, W, O, INJ4, C.  common RT: 0..4 their addresses.
// C: HCKernels.const (bf16 tiles: 0 ones, 1 identity, 2.. E_s), page 0 here.
// CBs: 0 h (INJ 1) or h' (INJ 0) (Kt), 1 W (Kt*NN), 3 o (Kt), 4 INJ4 tile, 5 ones (bf16).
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
    constexpr uint32_t INJ = get_compile_time_arg_val(5);
    constexpr uint32_t Ht = get_compile_time_arg_val(6);
    constexpr auto aA = TensorAccessorArgs<7>();
    constexpr auto aW = TensorAccessorArgs<aA.next_compile_time_args_offset()>();
    constexpr auto aO = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aI = TensorAccessorArgs<aO.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(2));
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(3));
    const auto sC = TensorAccessor(aC, get_common_arg_val<uint32_t>(4));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    constexpr uint32_t NB = Nt / NN;
    const uint32_t cb = core % NB, g = core / NB;
    if (g >= G) {
        return;
    }
    Noc noc;
    CircularBuffer ca(0), cw(1), co(3), ci(4), c1(5);
    const uint32_t k0 = g * Kt, c0 = cb * NN, s = k0 / Ht, j0 = k0 % Ht;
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
    if constexpr (INJ) {
        co.reserve_back(Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            noc.async_read(sO, co, 2048, {.page_id = j0 + k}, {.offset_bytes = k * 2048});
        }
        ci.reserve_back(1);
        noc.async_read(sI, ci, 2048, {.page_id = s}, {.offset_bytes = 0});
    }
    c1.reserve_back(1);
    noc.async_read(sC, c1, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    ca.push_back(Kt);
    if constexpr (INJ) {
        co.push_back(Kt);
        ci.push_back(1);
    }
    c1.push_back(1);
    cw.push_back(Kt * NN);
}
