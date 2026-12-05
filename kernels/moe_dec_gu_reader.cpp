// MoE decode, gate/up — reader. A[s] = silu(x @ Wg[u_s]) * (x @ Wu[u_s]) * w[:, u_s] for the distinct experts u_s of
// the first T rows (moe_dec_route.h), all inside a trace: every core takes the top k of the router logits itself
// (moe_route) and lists the experts; the list goes to the writer (CB 6) and, from core 0, to the ROUTE page for the
// down kernel.
// Work unit q = (slot s, NN gate column tiles j0..): unit q goes to core q % NC. Per unit this reads the [Kt, NN]
// gate and up slices of expert u_s and builds the slot's routing weight tile (row t = weight of u_s in row t's top
// k, 0 if not chosen or t >= T).
// Define ROUTE_IN=0 (large T, where the top k of every row on every core costs more than ttnn.topk): LG is instead
// the top-k index tile (uint16) and WTS (accessor and common RT 4) the routing weight tile (bf16).
// CT: 0 Kt, 1 Nt (tiles of 2I), 2 NN, 3 T, 4 KS (top k), 5 E, 6 NC, 7 W tile bytes, 8 DBG, accessors X, W, LG, ROUTE
// [, WTS].  common RT: 0 addr X, 1 addr W, 2 addr LG (router output, logits in columns 0..E-1), 3 addr ROUTE [, 4 WTS].
// CBs: 0 X (Kt tiles, x's row tile, kept), 1 W, 3 weight tile, 4 meta (number of units of this core), 5 logits (E/32
// tiles), 6 route page to the writer (uint16: U, then the U experts).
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
    constexpr auto aL = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aL.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sL = TensorAccessor(aL, get_common_arg_val<uint32_t>(2));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(3));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();  // row-major core index
    constexpr uint32_t Ng = Nt / 2;  // gate (= up) column tiles
    constexpr uint32_t NB = Ng / NN;  // units per slot
    Noc noc;
    CircularBuffer cx(0), cw(1), cs(3), cm(4), cl(5), cr(6);

#if ROUTE_IN
    // logits first, then x's row tile (in flight during the top k; pushed with the first unit's weights)
    cl.reserve_back(E / 32);
    for (uint32_t c = 0; c < E / 32; ++c) {
        noc.async_read(sL, cl, 2048, {.page_id = c}, {.offset_bytes = c * 2048});
    }
    noc.async_read_barrier();
    cx.reserve_back(Kt);
    for (uint32_t k = 0; k < ((DBG & 4) ? 0 : Kt); ++k) {
        noc.async_read(sX, cx, 2048, {.page_id = k}, {.offset_bytes = k * 2048});
    }
    uint16_t ix[T * KS], wv[T * KS];
    moe_route<T, KS, E>(reinterpret_cast<volatile uint16_t*>(cl.get_write_ptr()), ix, wv);
#else
    // top-k ids (LG = the uint16 index tile of ttnn.topk) and weights (WTS, bf16 tile), then x's row tile
    constexpr auto aV = TensorAccessorArgs<aR.next_compile_time_args_offset()>();
    const auto sV = TensorAccessor(aV, get_common_arg_val<uint32_t>(4));
    cl.reserve_back(2);
    noc.async_read(sL, cl, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sV, cl, 2048, {.page_id = 0}, {.offset_bytes = 2048});
    noc.async_read_barrier();
    cx.reserve_back(Kt);
    for (uint32_t k = 0; k < ((DBG & 4) ? 0 : Kt); ++k) {
        noc.async_read(sX, cx, 2048, {.page_id = k}, {.offset_bytes = k * 2048});
    }
    uint16_t ix[T * KS], wv[T * KS];
    {
        volatile uint16_t* ti = reinterpret_cast<volatile uint16_t*>(cl.get_write_ptr());
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t j = 0; j < KS; ++j) {
                ix[r * KS + j] = ti[moe_tile_off(r, j)];
                wv[r * KS + j] = ti[1024 + moe_tile_off(r, j)];
            }
        }
    }
#endif
    uint16_t u[T * KS < E ? T * KS : E];
    const uint32_t U = moe_union<T, KS, E>(ix, u);
    // route page: to the writer, and from core 0 to ROUTE (the down kernel's list)
    cr.reserve_back(1);
    volatile uint16_t* rp = reinterpret_cast<volatile uint16_t*>(cr.get_write_ptr());
    rp[0] = U;
    for (uint32_t i = 0; i < U; ++i) {
        rp[1 + i] = u[i];
    }
    if (core == 0) {
        noc_async_write(cr.get_write_ptr(), sR.get_noc_addr(0), 2048);  // reserved page: explicit source address
        noc_async_write_barrier();
    }
    cr.push_back(1);
    uint16_t qs[128];
    const uint32_t mine = moe_my_units<NB, NC>(U, core, qs);
    cm.reserve_back(1);
    reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr())[0] = mine;
    cm.push_back(1);
    if (mine == 0) {
        noc.async_read_barrier();
        return;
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
                    if (ix[r * KS + j] == e) {
                        v = wv[r * KS + j];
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
