// Qwen4 large-T prefill: injection + RMS statistics (see hc_pre_reader.cpp) — compute. Per tile: dst0 = H (copy),
// dst0 += INJ * O (with fp32 dest the FPU's elementwise multiply accumulates into dst), dst1 = dst0^2 (SFPU);
// dst0 -> H' (bf16), dst1 -> SQ (fp32, the packer accumulating in L1 over the unit's Ht tiles). Then
// R = rsqrt(SQ @ ones / H + eps): the row sums in every column.
// CT: 0 Ht, 1 TT, 2 HC, 3 NC, 4 INJ, 5 B, 6 1/H (fp32 bits), 7 eps (fp32 bits).
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t INJ = get_compile_time_arg_val(4);
    constexpr uint32_t B = get_compile_time_arg_val(5);
    constexpr uint32_t INVH = get_compile_time_arg_val(6);
    constexpr uint32_t EPSB = get_compile_time_arg_val(7);
    constexpr uint32_t c_H = 0, c_O = 1, c_I = 2, c_C = 3, c_HO = 4, c_SQ = 5, c_R = 6;
    constexpr uint32_t NU = HC * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_H, c_O, c_HO);
    cb_wait_front(c_C, 1);
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        if constexpr (INJ) cb_wait_front(c_I, 1);
        cb_reserve_back(c_SQ, 1);
        for (uint32_t j0 = 0; j0 < Ht; j0 += B) {
            cb_wait_front(c_H, B);
            if constexpr (INJ) cb_wait_front(c_O, B);
            for (uint32_t i = 0; i < B; ++i) {
                tile_regs_acquire();
                reconfig_data_format_srca(c_H);
                copy_tile_to_dst_init_short(c_H);
                copy_tile(c_H, i, 0);
                if constexpr (INJ) {
                    reconfig_data_format(c_I, c_O);
                    mul_tiles_init(c_I, c_O);
                    mul_tiles(c_I, c_O, 0, i, 0);
                }
                mul_binary_tile_init();
                mul_binary_tile(0, 0, 1);
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (INJ) {
                    pack_reconfig_l1_acc(0);
                    cb_reserve_back(c_HO, 1);
                    pack_reconfig_data_format(c_HO);
                    pack_tile(0, c_HO);
                    cb_push_back(c_HO, 1);
                }
                pack_reconfig_data_format(c_SQ);
                pack_reconfig_l1_acc(j0 + i > 0 ? 1 : 0);
                pack_tile<true>(1, c_SQ, 0);
                tile_regs_release();
            }
            cb_pop_front(c_H, B);
            if constexpr (INJ) cb_pop_front(c_O, B);
        }
        pack_reconfig_l1_acc(0);
        cb_push_back(c_SQ, 1);
        cb_wait_front(c_SQ, 1);
        tile_regs_acquire();
        reconfig_data_format(c_C, c_SQ);  // (srcA = in1, srcB = in0)
        matmul_init(c_SQ, c_C);
        matmul_tiles(c_SQ, c_C, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INVH);
        add_unary_tile(0, EPSB);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_R, 1);
        pack_reconfig_data_format(c_R);
        pack_tile(0, c_R);
        cb_push_back(c_R, 1);
        tile_regs_release();
        cb_pop_front(c_SQ, 1);
        if constexpr (INJ) cb_pop_front(c_I, 1);
    }
    cb_pop_front(c_C, 1);
}
