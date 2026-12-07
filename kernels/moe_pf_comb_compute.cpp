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
        if (tt != tprev) {
            if (tprev != 0xFFFFFFFF) {
                cb_pop_front(c_W, KS * PT);
            }
            cb_wait_front(c_W, KS * PT);
            tprev = tt;
        }
        cb_wait_front(c_G, KS * PT);
        cb_reserve_back(c_O, PT);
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
                pack_tile(p, c_O);
            }
            tile_regs_release();
        }
        cb_push_back(c_O, PT);
        cb_pop_front(c_G, KS * PT);
    }
    if (tprev != 0xFFFFFFFF) {
        cb_pop_front(c_W, KS * PT);
    }
}
