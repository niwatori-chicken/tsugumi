// MoE decode with bank-local weights, gate/up — compute: per unit, gate and up of x into dst 0 and 1, then
// silu(gate) * up * routing weight tile (copied into dst 1), packed as one tile of A.
// TT > 0 (T <= 8): x and A are [TT, 32] tiles and the matmuls use custom_mm_block (Blackhole tiny-tile matmul, one call
// per K row; LoFi); their rows land where a 32x32 tile's rows < TT are, so the 32x32 weight tile lines up in dst.
// srcA switches between W (bfp4) and the weight tile (bf16): explicit reconfig_data_format_srca.
// CT: 0 Kt, 1 TT, 2 DBG (bit 0: no SFPU / weight tile, bit 1: no matmul). The number of units comes from the reader
// through CB 4.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/experimental/custom_mm.h"

// SFPU on the rows of x's tiles only: TT > 0 -> faces 0 and 1 (VectorMode::R), 2 iterations up to TT = 4, else TT / 2
template <uint32_t TT, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void silu_rows(uint32_t d) {
    constexpr uint32_t IT = TT ? (TT <= 4 ? 2 : TT / 2) : 8;  // as deepseek_v3_b1: 2 iterations up to 4 rows
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_silu, (is_fp32_dest_acc_en, IT), d,
                         TT ? VectorMode::R : VectorMode::RC));
}
template <uint32_t TT, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_rows(uint32_t a, uint32_t b, uint32_t o) {
    constexpr uint32_t IT = TT ? (TT <= 4 ? 2 : TT / 2) : 8;  // as deepseek_v3_b1: 2 iterations up to 4 rows
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, IT, is_fp32_dest_acc_en), a, b, o,
                           TT ? VectorMode::R : VectorMode::RC)));
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t DBG = get_compile_time_arg_val(2);
    constexpr uint32_t c_X = 0, c_W = 1, c_OUT = 2, c_WS = 3, c_META = 4;
    if constexpr (TT) {
        custom_mm_block_init<false, true, false, true>(c_X, c_W, c_OUT);
    } else {
        compute_kernel_hw_startup(c_W, c_X, c_OUT);
    }
    cb_wait_front(c_META, 1);
    const uint32_t nu = read_tile_value(c_META, 0, 0);
    cb_pop_front(c_META, 1);
    if (nu == 0) {
        return;
    }
    cb_wait_front(c_X, Kt);
    for (uint32_t q = 0; q < nu; ++q) {
        cb_wait_front(c_W, 2 * Kt);
        cb_wait_front(c_WS, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(c_WS, c_W);
        if constexpr (DBG & 2) {
        } else if constexpr (TT) {
            custom_mm_block_init_short<false, true, false>(c_X, c_W, c_OUT);
            custom_mm_block<true>(c_X, c_W, 0, 0, 0, Kt);
            custom_mm_block<true>(c_X, c_W, 0, Kt, 1, Kt);
            custom_mm_block_uninit<false>();
        } else {
            matmul_init(c_X, c_W);
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(c_X, c_W, k, k, 0);
            }
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(c_X, c_W, k, Kt + k, 1);
            }
        }
        if constexpr (!(DBG & 1)) {
        silu_tile_init();
        silu_rows<TT>(0);
        mul_binary_tile_init();
        mul_rows<TT>(0, 1, 0);
        reconfig_data_format_srca(c_W, c_WS);
        copy_init(c_WS);
        copy_tile(c_WS, 0, 1);
        mul_binary_tile_init();
        mul_rows<TT>(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_OUT, 1);
        pack_tile(0, c_OUT);
        cb_push_back(c_OUT, 1);
        tile_regs_release();
        cb_pop_front(c_W, 2 * Kt);
        cb_pop_front(c_WS, 1);
    }
    cb_pop_front(c_X, Kt);
}
