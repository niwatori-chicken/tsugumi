// MoE decode, down — compute: NN output tiles accumulated in dst over the core's slots (count from the reader via
// CB 4; may be 0: zeros are packed) and all Kt inner tiles, then packed once. CT: 0 Kt, 1 NN (<= 4 with fp32 dst).
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NN = get_compile_time_arg_val(1);
    constexpr uint32_t c_A = 0, c_W = 1, c_OUT = 2, c_META = 4;
    compute_kernel_hw_startup(c_W, c_A, c_OUT);
    cb_wait_front(c_META, 1);
    const uint32_t U = read_tile_value(c_META, 0, 0);
    cb_pop_front(c_META, 1);
    if (U == 0xFFFFFFFFu) {  // idle core
        return;
    }
    matmul_init(c_A, c_W);
    tile_regs_acquire();
    for (uint32_t s = 0; s < U; ++s) {
        cb_wait_front(c_A, Kt);
        cb_wait_front(c_W, Kt * NN);
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t n = 0; n < NN; ++n) {
                matmul_tiles(c_A, c_W, k, k * NN + n, n);
            }
        }
        cb_pop_front(c_A, Kt);
        cb_pop_front(c_W, Kt * NN);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_OUT, NN);
    for (uint32_t n = 0; n < NN; ++n) {
        pack_tile(n, c_OUT);
    }
    cb_push_back(c_OUT, NN);
    tile_regs_release();
}
