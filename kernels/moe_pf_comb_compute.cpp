// MoE large-T prefill combine — compute (see moe_pf_comb_reader.cpp): per block, dst[p] = sum_j G_j[p] * W_j[p] over
// the 4 pseudo-tiles p. With an fp32 dst the FPU multiply (ELWMUL) adds its product to dst rather than overwriting
// it (seen here: a dst reused for products summed 1 + 2 + .. + 7 of them), so the KS products just accumulate in
// dst p (zeroed by the acquire).
// CT: 0 TT, 1 NB, 2 KS, 3 NC, 4 PT (pseudo-tiles of a block, a multiple of 4).
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/tilize.h"
#ifndef PFC_TILE
#define PFC_TILE 0  // 1: the summed [32, CW] block (CB 3) tilized in place (CB 6, or out if no add); PFC_ADD: + S (CB 4)
#endif
#ifndef PFC_ADD
#define PFC_ADD 0
#endif
#ifndef PFC_NOW
#define PFC_NOW 0  // weight blocks of 1.0, pushed once (moe_pf_comb_reader.cpp)
#endif

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t TT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t KS = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t PT = get_compile_time_arg_val(4);
    constexpr uint32_t c_G = 0, c_W = 1, c_O = 2;
    constexpr uint32_t N = TT * NB;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_G, c_W, c_O);
    uint32_t tprev = 0xFFFFFFFF;
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        const uint32_t tt = q / NB;
        if (tt != tprev && !(PFC_NOW && tprev != 0xFFFFFFFF)) {
            if (tprev != 0xFFFFFFFF) {
                cb_pop_front(c_W, KS * PT);
            }
            cb_wait_front(c_W, KS * PT);
            tprev = tt;
        }
        cb_wait_front(c_G, KS * PT);
        constexpr uint32_t c_S = PFC_TILE ? 3 : c_O;  // the summed row-major block
        cb_reserve_back(c_S, PT);
        for (uint32_t p0 = 0; p0 < PT; p0 += 4) {  // 4 fp32 dst tiles at a time
            tile_regs_acquire();
            mul_tiles_init(c_G, c_W);
            for (uint32_t j = 0; j < ((PFC_DBG & 1) ? 0 : KS); ++j) {
                for (uint32_t p = 0; p < 4; ++p) {
                    // accumulates into dst (fp32 dst: ELWMUL adds)
                    mul_tiles(c_G, c_W, j * PT + p0 + p, j * PT + p0 + p, p);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t p = 0; p < 4; ++p) {
                pack_tile(p, c_S);
            }
            tile_regs_release();
        }
        cb_push_back(c_S, PT);
        cb_pop_front(c_G, KS * PT);
#if PFC_TILE
        constexpr uint32_t c_TL = PFC_ADD ? 6 : c_O;
        cb_wait_front(3, PT);
        cb_reserve_back(c_TL, PT);
        tilize_init(3, PT, c_TL);
        tilize_block(3, PT, c_TL);
        tilize_uninit(3, c_TL);
        cb_push_back(c_TL, PT);
        cb_pop_front(3, PT);
#if PFC_ADD
        cb_wait_front(6, PT);
        cb_wait_front(4, PT);
        cb_reserve_back(c_O, PT);
        add_tiles_init(6, 4);
        for (uint32_t p0 = 0; p0 < PT; p0 += 4) {
            tile_regs_acquire();
            for (uint32_t p = 0; p < 4; ++p) {
                add_tiles(6, 4, p0 + p, p0 + p, p);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t p = 0; p < 4; ++p) {
                pack_tile(p, c_O);
            }
            tile_regs_release();
        }
        cb_push_back(c_O, PT);
        cb_pop_front(6, PT);
        cb_pop_front(4, PT);
#endif
#endif
    }
    if (tprev != 0xFFFFFFFF) {
        cb_pop_front(c_W, KS * PT);
    }
}
