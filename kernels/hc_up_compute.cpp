// Qwen4 hyper-connection, up projection + mixing — compute (see hc_up_reader.cpp): per stream s, dst[s] = ACT @ WU
// (column tile s*Ht + j), sigmoid, times HN[s, j] and NW[s, j]; then dst[0] = sum_s dst[s]. fp32 dst (HC <= 4).
// RN 1: times RINV[s] too (HN unnormalized). CT: 0 Kt, 1 Ht, 2 HC, 3 RN.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t RN = get_compile_time_arg_val(3);
    constexpr uint32_t c_X = 0, c_W = 1, c_H = 2, c_N = 3, c_O = 4, c_R = 5;
    const uint32_t j = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (j >= Ht) {
        return;
    }
    compute_kernel_hw_startup(c_W, c_X, c_O);
    cb_wait_front(c_W, Kt * HC);
    cb_wait_front(c_X, Kt);
    cb_wait_front(c_H, HC);
    cb_wait_front(c_N, HC);
    tile_regs_acquire();
    matmul_init(c_X, c_W);
    for (uint32_t k = 0; k < Kt; ++k) {
        for (uint32_t s = 0; s < HC; ++s) {
            matmul_tiles(c_X, c_W, k, k * HC + s, s);
        }
    }
    sigmoid_tile_init();
    for (uint32_t s = 0; s < HC; ++s) {
        sigmoid_tile(s);
    }
    reconfig_data_format(c_H, c_H);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_H);
    for (uint32_t s = 0; s < HC; ++s) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_H, s, s);
    }
    if constexpr (RN) {
        cb_wait_front(c_R, HC);
        reconfig_data_format(c_R, c_R);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_R);
        for (uint32_t s = 0; s < HC; ++s) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_R, s, s);
        }
    }
    reconfig_data_format(c_N, c_N);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_N);
    for (uint32_t s = 0; s < HC; ++s) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_N, s, s);
    }
    add_binary_tile_init();
    for (uint32_t s = 1; s < HC; ++s) {
        add_binary_tile(0, s, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_O, 1);
    pack_tile(0, c_O);
    cb_push_back(c_O, 1);
    tile_regs_release();
    cb_pop_front(c_X, Kt);
    cb_pop_front(c_W, Kt * HC);
    cb_pop_front(c_H, HC);
    cb_pop_front(c_N, HC);
    if constexpr (RN) cb_pop_front(c_R, HC);
}
