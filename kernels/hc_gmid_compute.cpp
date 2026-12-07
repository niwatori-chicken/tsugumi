// Qwen4 large-T prefill gated residual, the middle (see hc_gmid_reader.cpp) — compute. dst0 = sum_s D_s * R_s (the
// FPU's elementwise multiply accumulates into the fp32 dest); n < NA: silu -> c_A; n = NA: d -> c_G (fp32), then
// per stream c_G @ B_s (column s in every column), sigmoid, x2 -> c_J.
// CT: 0 Nt, 1 TT, 2 HC, 3 NC, 4 INJ, 5 2.0 (fp32 bits).
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

FORCE_INLINE void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t INJ = get_compile_time_arg_val(4);
    constexpr uint32_t TWO = get_compile_time_arg_val(5);
    constexpr uint32_t c_D = 0, c_R = 1, c_C = 2, c_A = 3, c_G = 4, c_J = 5;
    constexpr uint32_t NA = Nt - INJ;
    constexpr uint32_t NU = Nt * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_D, c_R, c_A);
    if constexpr (INJ) cb_wait_front(c_C, HC);
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t n = u % Nt;
        cb_wait_front(c_D, HC);
        cb_wait_front(c_R, HC);
        tile_regs_acquire();
        reconfig_data_format(c_D, c_R);
        mul_tiles_init(c_D, c_R);
        for (uint32_t s = 0; s < HC; ++s) {
            mul_tiles(c_D, c_R, s, s, 0);
        }
        if (n < NA) {
            silu_tile_init();
            silu_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, n < NA ? c_A : c_G);
        tile_regs_release();
        cb_pop_front(c_D, HC);
        cb_pop_front(c_R, HC);
        if (n >= NA) {
            cb_wait_front(c_G, 1);
            for (uint32_t s = 0; s < HC; ++s) {
                tile_regs_acquire();
                reconfig_data_format(c_C, c_G);  // (srcA = in1, srcB = in0)
                matmul_init(c_G, c_C);
                matmul_tiles(c_G, c_C, 0, s, 0);
                sigmoid_tile_init();
                sigmoid_tile(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, TWO);
                tile_regs_commit();
                tile_regs_wait();
                pack_one(0, c_J);
                tile_regs_release();
            }
            cb_pop_front(c_G, 1);
        }
    }
    if constexpr (INJ) cb_pop_front(c_C, HC);
}
