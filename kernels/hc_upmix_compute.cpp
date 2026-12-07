// Qwen4 hyper-connection up projection + mixing (large-T prefill) — compute (see hc_upmix_reader.cpp): per unit and
// column j: dst[s] = ACT @ WU (column tile s*Ht + j), sigmoid, times H'_s, R_s and NW_s (dest-reuse), dst[0] =
// sum_s dst[s]; fp32 dst (HC <= 4). CT: 0 Ht, 1 TT, 2 HC, 3 NC, 4 Kt, 5 JB.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#ifndef UPMIX_DBG
#define UPMIX_DBG 0  // debug bits: 1 matmul, 2 sigmoid, 4 H' mul, 8 stream sum skipped
#endif
#ifndef UPMIX_TILES
#define UPMIX_TILES 0
#endif

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t JB = get_compile_time_arg_val(5);
    constexpr uint32_t c_X = 0, c_W = 1, c_H = 2, c_O = 3, c_N = 4, c_R = 5;
    constexpr uint32_t NU = (Ht / JB) * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_W, c_X, c_O);
    uint32_t gprev = 0xFFFFFFFF;
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t jg = u / TT;
        if (jg != gprev) {
            if (gprev != 0xFFFFFFFF) {
                cb_pop_front(c_W, JB * Kt * HC);
                cb_pop_front(c_N, JB * HC);
            }
            cb_wait_front(c_W, JB * Kt * HC);
            cb_wait_front(c_N, JB * HC);
            gprev = jg;
        }
        cb_wait_front(c_X, Kt);
        cb_wait_front(c_R, HC);
        cb_wait_front(c_H, JB * HC);
        for (uint32_t jl = 0; jl < JB; ++jl) {
            tile_regs_acquire();
            reconfig_data_format(c_W, c_X);  // srcA = WU, srcB = ACT
#if UPMIX_TILES
            matmul_init(c_X, c_W);
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t s = 0; s < HC; ++s) {
                    matmul_tiles(c_X, c_W, k, (jl * Kt + k) * HC + s, s);
                }
            }
#else  // the HC stream tiles of column j as one block row (WU slice order [jl][k][s])
            matmul_block_init(c_X, c_W, 0, HC, 1, Kt);
            for (uint32_t k = 0; k < ((UPMIX_DBG & 1) ? 0 : Kt); ++k) {
                matmul_block(c_X, c_W, k, (jl * Kt + k) * HC, 0, false, HC, 1, Kt);
            }
#endif
            sigmoid_tile_init();
            for (uint32_t s = 0; s < ((UPMIX_DBG & 2) ? 0 : HC); ++s) {
                sigmoid_tile(s);
            }
            reconfig_data_format(c_H, c_H);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_H);
            for (uint32_t s = 0; s < ((UPMIX_DBG & 4) ? 0 : HC); ++s) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_H, jl * HC + s, s);
            }
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_R);
            for (uint32_t s = 0; s < HC; ++s) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_R, s, s);
            }
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_N);
            for (uint32_t s = 0; s < HC; ++s) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_N, jl * HC + s, s);
            }
            add_binary_tile_init();
            for (uint32_t s = 1; s < ((UPMIX_DBG & 8) ? 1 : HC); ++s) {
                add_binary_tile(0, s, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(c_O, 1);
            pack_tile(0, c_O);
            cb_push_back(c_O, 1);
            tile_regs_release();
        }
        cb_pop_front(c_H, JB * HC);
        cb_pop_front(c_X, Kt);
        cb_pop_front(c_R, HC);
    }
    if (gprev != 0xFFFFFFFF) {
        cb_pop_front(c_W, JB * Kt * HC);
        cb_pop_front(c_N, JB * HC);
    }
}
