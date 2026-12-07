// Qwen4 hyper-connection: injection + sum of squares + down projection (see hc_pd_reader.cpp) — compute.
//   INJ 1: h' = o * INJ4[s] + h (fp32 dst, packed bf16 once: c_HN); INJ 0: h' = the input tiles (c_A)
//   down: NN output tiles accumulated in dst over the Kt inner tiles (fp32 partial sums, c_OUT)
//   cb 0 cores: SQ = sum_k (h'_k * h'_k) @ ones (bf16 squares; every column = the row's sum), c_SQ
//   cb 0 cores, INJ 1: h' also packed to c_HW for the writer (a CB of its own: two consumers of c_HN could race)
// CT: 0 Kt, 1 Nt, 2 NN (<= 3: + the SQ tile in a 4-tile fp32 dst), 3 G, 4 INJ.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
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
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NN = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t INJ = get_compile_time_arg_val(4);
    constexpr uint32_t c_A = 0, c_W = 1, c_OUT = 2, c_O = 3, c_I = 4, c_1 = 5, c_HN = 6, c_SQ2 = 7, c_SQ = 8, c_HW = 9;
    constexpr uint32_t c_X = INJ ? c_HN : c_A;  // h'
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    constexpr uint32_t NB = Nt / NN;
    if (core / NB >= G) {
        return;
    }
    const bool first = core % NB == 0;
    compute_kernel_hw_startup(c_W, c_A, c_OUT);  // srcA = the weights (in1), as in hc_down_compute.cpp
    cb_wait_front(c_A, Kt);
    if constexpr (INJ) {
        cb_wait_front(c_O, Kt);
        cb_wait_front(c_I, 1);
        for (uint32_t k = 0; k < Kt; ++k) {
            tile_regs_acquire();
            reconfig_data_format(c_O, c_I);
            mul_init(c_O, c_I);
            mul_tiles(c_O, c_I, k, 0, 0);
            reconfig_data_format_srcb(c_A);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_A);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_A, k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, c_HN);
            if (first) pack_one(0, c_HW);  // the copy the writer stores
            tile_regs_release();
        }
        cb_pop_front(c_O, Kt);
        cb_pop_front(c_I, 1);
        cb_wait_front(c_HN, Kt);
    }
    if (first) {
        for (uint32_t k = 0; k < Kt; ++k) {
            tile_regs_acquire();
            reconfig_data_format(c_X, c_X);
            mul_init(c_X, c_X);
            mul_tiles(c_X, c_X, k, k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, c_SQ2);
            tile_regs_release();
        }
        cb_wait_front(c_SQ2, Kt);
        cb_wait_front(c_1, 1);
    }
    cb_wait_front(c_W, Kt * NN);
    tile_regs_acquire();
    reconfig_data_format(c_W, c_X);
    matmul_init(c_X, c_W);
    for (uint32_t k = 0; k < Kt; ++k) {
        for (uint32_t n = 0; n < NN; ++n) {
            matmul_tiles(c_X, c_W, k, k * NN + n, n);
        }
    }
    if (first) {
        reconfig_data_format(c_1, c_SQ2);
        matmul_init(c_SQ2, c_1);
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_tiles(c_SQ2, c_1, k, 0, NN);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_OUT, NN);
    pack_reconfig_data_format(c_OUT);
    for (uint32_t n = 0; n < NN; ++n) {
        pack_tile(n, c_OUT);
    }
    cb_push_back(c_OUT, NN);
    if (first) {
        pack_one(NN, c_SQ);
    }
    tile_regs_release();
    cb_pop_front(c_W, Kt * NN);
    cb_pop_front(c_A, Kt);
    if (first) {
        cb_pop_front(c_SQ2, Kt);
        cb_pop_front(c_1, 1);
    }
    if constexpr (INJ) {
        cb_pop_front(c_HN, Kt);
    }
}
