// Qwen4 hyper-connection, after hc_pd — compute (core n < Nt):
//   X[t, s] = rsqrt(sum_{g in s} SQ[g] / H + eps) (SQ[g] @ M_s accumulated by the matmul: one rsqrt for all
//   streams), r_s = X @ B_s (every column), D_s = r_s * I (the diagonal); the RINV writer core (INJ ? NA : 0)
//   packs r_s to c_RW
//   d_n = sum_g D_{s(g)} @ P[g]               (one matmul chain in fp32 dst: the normalized down projection)
//   n <  NA: silu(d_n) -> ACT tile n
//   n == NA (INJ): sigmoid(d_n) -> c_T; INJ4[s] = c_T @ E_s = 2 sigmoid(d[t, s]) in every column (HC tiles)
// (The first version summed the partials with dest-reuse adds: ~60 of them, 23 us.)
// CT: 0 Nt, 1 G, 2 NA, 3 INJ, 4 HC, 5 1/H (fp32 bits), 6 eps (fp32 bits).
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

FORCE_INLINE void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr uint32_t NA = get_compile_time_arg_val(2);
    constexpr uint32_t INJ = get_compile_time_arg_val(3);
    constexpr uint32_t HC = get_compile_time_arg_val(4);
    constexpr uint32_t INVH = get_compile_time_arg_val(5);
    constexpr uint32_t EPSB = get_compile_time_arg_val(6);
    constexpr uint32_t GS = G / HC;
    constexpr uint32_t c_P = 0, c_SQ = 1, c_D = 2, c_O = 3, c_T = 4, c_RW = 6, c_C = 7, c_X = 8;
    // c_C: HCKernels.const tiles 1 identity, 2 + s E_s, 6 + s M_s (1 at [0, s]), 10 + s B_s (row s = 1)
    constexpr uint32_t C_I = 0, C_E = 1, C_M = 5, C_B = 9, NCONST = 13;
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    const bool rw = n == (INJ ? NA : 0);
    compute_kernel_hw_startup(c_SQ, c_C, c_O);
    cb_wait_front(c_C, NCONST);
    cb_wait_front(c_SQ, G);
    // X[t, s] = rsqrt(sum_{g in s} SQ[g][t] / H + eps): SQ[g] @ M_s puts the row sums in column s
    tile_regs_acquire();
    reconfig_data_format(c_C, c_SQ);
    matmul_init(c_SQ, c_C);
    for (uint32_t g = 0; g < G; ++g) {
        matmul_tiles(c_SQ, c_C, g, C_M + g / GS, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INVH);
    add_unary_tile(0, EPSB);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_one(0, c_X);
    tile_regs_release();
    cb_pop_front(c_SQ, G);
    cb_wait_front(c_X, 1);
    // r_s in every column (X @ B_s), D_s = I * r_s
    for (uint32_t s = 0; s < HC; ++s) {
        tile_regs_acquire();
        reconfig_data_format(c_C, c_X);
        matmul_init(c_X, c_C);
        matmul_tiles(c_X, c_C, 0, C_B + s, 0);
        reconfig_data_format_srca(c_C);
        copy_init(c_C);
        copy_tile(c_C, C_I, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        if (rw) pack_one(0, c_RW);
        pack_one(1, c_D);
        tile_regs_release();
    }
    cb_pop_front(c_X, 1);
    cb_wait_front(c_D, HC);
    cb_wait_front(c_P, G);
    tile_regs_acquire();
    reconfig_data_format(c_P, c_D);
    matmul_init(c_D, c_P);
    for (uint32_t g = 0; g < G; ++g) {
        matmul_tiles(c_D, c_P, g / GS, g, 0);
    }
    if (n < NA) {
        silu_tile_init();
        silu_tile(0);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_one(0, n < NA ? c_O : c_T);
    tile_regs_release();
    cb_pop_front(c_P, G);
    cb_pop_front(c_D, HC);
    if (INJ && n == NA) {
        cb_wait_front(c_T, 1);
        for (uint32_t s = 0; s < HC; ++s) {
            tile_regs_acquire();
            reconfig_data_format(c_C, c_T);
            matmul_init(c_T, c_C);
            matmul_tiles(c_T, c_C, 0, C_E + s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, c_O);
            tile_regs_release();
        }
        cb_pop_front(c_T, 1);
    }
    cb_pop_front(c_C, NCONST);
}
