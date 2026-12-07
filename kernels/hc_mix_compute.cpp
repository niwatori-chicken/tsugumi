// Qwen4 hyper-connection mixing (large-T prefill) — compute (see hc_mix_reader.cpp): per output tile, dst[s] = M_s,
// sigmoid, times HN_s and NW_s (dest-reuse), dst[0] = sum_s dst[s] in fp32 dst. CT: 0 Ht, 1 TT, 2 HC, 3 NC.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t RN = get_compile_time_arg_val(4);  // H' unnormalized: also times R_s (hc_mix_reader.cpp)
    constexpr uint32_t c_M = 0, c_H = 1, c_N = 2, c_O = 3, c_R = 4;
    constexpr uint32_t N = Ht * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_M, c_H, c_O);
    uint32_t jprev = 0xFFFFFFFF;
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        const uint32_t j = q / TT;
        if (j != jprev) {
            if (jprev != 0xFFFFFFFF) {
                cb_pop_front(c_N, HC);
            }
            cb_wait_front(c_N, HC);
            jprev = j;
        }
        cb_wait_front(c_M, HC);
        cb_wait_front(c_H, HC);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(c_M);
        for (uint32_t s = 0; s < HC; ++s) {
            copy_tile(c_M, s, s);
        }
        sigmoid_tile_init();
        for (uint32_t s = 0; s < HC; ++s) {
            sigmoid_tile(s);
        }
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_H);
        for (uint32_t s = 0; s < HC; ++s) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_H, s, s);
        }
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_N);
        for (uint32_t s = 0; s < HC; ++s) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_N, s, s);
        }
        if constexpr (RN) {
            cb_wait_front(c_R, HC);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_R);
            for (uint32_t s = 0; s < HC; ++s) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_R, s, s);
            }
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
        cb_pop_front(c_M, HC);
        cb_pop_front(c_H, HC);
        if constexpr (RN) cb_pop_front(c_R, HC);
    }
    if (jprev != 0xFFFFFFFF) {
        cb_pop_front(c_N, HC);
    }
}
