// Qwen4 hyper-connection, down projection (split K) — compute: NN output tiles accumulated in dst over the group's
// Kt inner tiles, packed once. CT: 0 Kt, 1 Nt, 2 NN (<= 4 with fp32 dst), 3 G.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NN = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t c_A = 0, c_W = 1, c_OUT = 2;
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (core / (Nt / NN) >= G) {
        return;
    }
    compute_kernel_hw_startup(c_W, c_A, c_OUT);  // srcA = the weights (in1), as in moe_dec_dn_compute.cpp
    matmul_init(c_A, c_W);
    cb_wait_front(c_A, Kt);
    cb_wait_front(c_W, Kt * NN);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Kt; ++k) {
        for (uint32_t n = 0; n < NN; ++n) {
            matmul_tiles(c_A, c_W, k, k * NN + n, n);
        }
    }
    cb_pop_front(c_A, Kt);
    cb_pop_front(c_W, Kt * NN);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_OUT, NN);
    for (uint32_t n = 0; n < NN; ++n) {
        pack_tile(n, c_OUT);
    }
    cb_push_back(c_OUT, NN);
    tile_regs_release();
}
