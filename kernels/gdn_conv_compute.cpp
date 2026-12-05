// GDN short conv of a T-row step — compute, per column tile (rows = tokens; selection matrices are 0/1, so the
// matmuls only move rows, exactly, in fp32 dst):
//   Hn   = Hm0 @ Hc + Hm1 @ Bp                   (conv history after the accepted rows of the previous step)
//   conv = silu(sum_j (S_j0 @ Hn + S_j1 @ B) * tap_j)
// Hn goes to the writer (new Hc) and is used as a matmul input here (packed twice).
// Gate core (index NC, NAB > 0), fp32 SFPU math on NAB tiles: u = ab + dt_bias, GE = exp(softplus(u) * coef)
// (coef = -exp(A_log); 0 on the b columns), BE = sigmoid(u). CT: 0 Ct, 1 NC, 2 NAB.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t NAB = get_compile_time_arg_val(2);
    constexpr uint32_t c_S = 0, c_H = 1, c_P = 2, c_B = 3, c_T = 4, c_N = 5, c_HO = 6, c_O = 7;
    constexpr uint32_t c_AB = 8, c_BI = 9, c_CO = 10, c_GE = 11, c_BE = 12;
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (NAB > 0 && core == NC) {
        compute_kernel_hw_startup(c_AB, c_AB, c_GE);
        cb_wait_front(c_AB, NAB);
        cb_wait_front(c_BI, NAB);
        cb_wait_front(c_CO, NAB);
        cb_reserve_back(c_GE, NAB);
        cb_reserve_back(c_BE, NAB);
        for (uint32_t i = 0; i < NAB; ++i) {
            tile_regs_acquire();
            // dst0 = dst2 = ab + bias (the bias tile is reloaded into dst1 for the second sum)
            reconfig_data_format_srca(c_AB);
            copy_init(c_AB);
            copy_tile(c_AB, i, 0);
            copy_tile(c_AB, i, 2);
            reconfig_data_format_srca(c_AB, c_BI);
            copy_init(c_BI);
            copy_tile(c_BI, i, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 1, 2);
            sigmoid_tile_init();
            sigmoid_tile(2);
            softplus_tile_init();
            softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);  // beta 1, 1/beta 1, threshold 20
            reconfig_data_format_srca(c_BI, c_CO);
            copy_init(c_CO);
            copy_tile(c_CO, i, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_GE);
            pack_tile<true>(0, c_GE, i);
            pack_tile<true>(2, c_BE, i);
            tile_regs_release();
            reconfig_data_format_srca(c_CO, c_AB);
        }
        cb_push_back(c_GE, NAB);
        cb_push_back(c_BE, NAB);
        cb_pop_front(c_AB, NAB);
        cb_pop_front(c_BI, NAB);
        cb_pop_front(c_CO, NAB);
        return;
    }
    if (core >= Ct || core >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_S, c_H, c_O);
    cb_wait_front(c_S, 10);
    for (uint32_t c = core; c < Ct; c += NC) {
        cb_wait_front(c_H, 1);
        cb_wait_front(c_P, 1);
        cb_wait_front(c_B, 1);
        cb_wait_front(c_T, 4);
        tile_regs_acquire();
        matmul_init(c_S, c_H);
        matmul_tiles(c_S, c_H, 0, 0, 0);
        matmul_tiles(c_S, c_P, 1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_N, 1);
        cb_reserve_back(c_HO, 1);
        pack_tile(0, c_N);
        pack_tile(0, c_HO);
        cb_push_back(c_N, 1);
        cb_push_back(c_HO, 1);
        tile_regs_release();
        cb_wait_front(c_N, 1);

        tile_regs_acquire();
        matmul_init(c_S, c_N);
        for (uint32_t j = 0; j < 4; ++j) {
            matmul_tiles(c_S, c_N, 2 + 2 * j, 0, j);
            matmul_tiles(c_S, c_B, 3 + 2 * j, 0, j);
        }
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_T);
        for (uint32_t j = 0; j < 4; ++j) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_T, j, j);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        add_binary_tile(0, 3, 0);
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_O, 1);
        pack_tile(0, c_O);
        cb_push_back(c_O, 1);
        tile_regs_release();
        cb_pop_front(c_H, 1);
        cb_pop_front(c_P, 1);
        cb_pop_front(c_B, 1);
        cb_pop_front(c_T, 4);
        cb_pop_front(c_N, 1);
    }
}
