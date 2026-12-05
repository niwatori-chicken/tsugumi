// MoE decode, gate/up — reader. A[s] = silu(x @ Wg[u_s]) * (x @ Wu[u_s]) * w[:, u_s] for the distinct experts u_s of
// the first T rows (moe_dec_route.h), all inside a trace: the expert ids come from the top-k tile on device.
// Work unit q = (slot s, NN gate column tiles j0..): unit q goes to core q % NC. Per unit this reads the [Kt, NN]
// gate and up slices of expert u_s and builds the slot's routing weight tile (row t = weight of u_s in row t's top
// k, 0 if not chosen or t >= T).
// CT: 0 Kt, 1 Nt (tiles of 2I), 2 NN, 3 T, 4 KS (top k), 5 E, 6 NC, 7 W tile bytes, 8 DBG, accessors X, W, IDX, WTS.
// common RT: 0 addr X, 1 addr W, 2 addr IDX, 3 addr WTS.
// CBs: 0 X (Kt tiles, x's row tile, kept), 1 W, 3 weight tile, 4 meta (number of units of this core), 5 scratch.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_dec_route.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;  // compute grid width (define)
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NN = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t KS = get_compile_time_arg_val(4);
    constexpr uint32_t E = get_compile_time_arg_val(5);
    constexpr uint32_t NC = get_compile_time_arg_val(6);
    constexpr uint32_t WB = get_compile_time_arg_val(7);
    constexpr uint32_t DBG = get_compile_time_arg_val(8);  // debug: bit 0 skip W reads, bit 1 skip weight tile, bit 2 skip x
    constexpr auto aX = TensorAccessorArgs<9>();
    constexpr auto aW = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    constexpr auto aI = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(2));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(3));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();  // row-major core index
    constexpr uint32_t Ng = Nt / 2;  // gate (= up) column tiles
    constexpr uint32_t NB = Ng / NN;  // units per slot
    Noc noc;
    CircularBuffer cx(0), cw(1), cs(3), cm(4), ci(5);

    ci.reserve_back(2);
    noc.async_read(sI, ci, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sR, ci, 2048, {.page_id = 0}, {.offset_bytes = 2048});
    noc.async_read_barrier();
    volatile uint16_t* ix = reinterpret_cast<volatile uint16_t*>(ci.get_write_ptr());
    volatile uint16_t* wv = ix + 1024;
    uint16_t u[T * KS < E ? T * KS : E];
    const uint32_t U = moe_union<T, KS, E>(ix, u);
    uint16_t qs[128];
    const uint32_t mine = moe_my_units<NB, NC>(U, core, qs);
    cm.reserve_back(1);
    reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr())[0] = mine;
    cm.push_back(1);
    if (mine == 0) {
        return;
    }
    // x's row tile: issued together with the first unit's weights (one barrier for both)
    cx.reserve_back(Kt);
    for (uint32_t k = 0; k < ((DBG & 4) ? 0 : Kt); ++k) {
        noc.async_read(sX, cx, 2048, {.page_id = k}, {.offset_bytes = k * 2048});
    }
    bool first = true;
    for (uint32_t i = 0; i < mine; ++i) {
        const uint32_t q = qs[i];
        const uint32_t s = q / NB, j0 = (q % NB) * NN, e = u[s];
        cw.reserve_back(2 * NN * Kt);
        uint32_t off = 0;
        if constexpr (DBG & 8) {  // experiment: W as one page per (expert, NN columns), read at once
            noc.async_read(sW, cw, 2 * NN * Kt * WB, {.page_id = e * NB + j0 / NN}, {.offset_bytes = 0});
        }
        for (uint32_t nb = 0; nb < ((DBG & 9) ? 0 : NN); ++nb) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t col = j0 + nb + h * Ng;
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc.async_read(sW, cw, WB, {.page_id = (e * Kt + k) * Nt + col}, {.offset_bytes = off});
                    off += WB;
                }
            }
        }
        // routing weight tile of slot s (built while the weight reads are in flight)
        cs.reserve_back(1);
        volatile uint16_t* p = reinterpret_cast<volatile uint16_t*>(cs.get_write_ptr());
        for (uint32_t r = 0; r < ((DBG & 2) ? 0 : 32); ++r) {
            uint16_t v = 0;
            if (r < T) {
                for (uint32_t j = 0; j < KS; ++j) {
                    if (ix[moe_tile_off(r, j)] == e) {
                        v = wv[moe_tile_off(r, j)];
                    }
                }
            }
            for (uint32_t c = 0; c < 32; ++c) {
                p[moe_tile_off(r, c)] = v;
            }
        }
        cs.push_back(1);
        noc.async_read_barrier();
        if (first) {
            cx.push_back(Kt);
            first = false;
        }
        cw.push_back(2 * NN * Kt);
    }
}
