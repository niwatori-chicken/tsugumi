// MoE decode, gate/up — compute: per unit and column tile, gate and up of x's row tile into dst 0 and 1, then
// silu(gate) * up * routing weight tile (copied into dst 1) with SFPU ops in dst, packed as one bf16 tile of A.
// srcA switches between W (bfp4, matmul in1) and the weight tile (bf16, copy): explicit reconfig_data_format_srca,
// the inits do not reprogram formats.
// CT: 0 Kt, 1 NN, 2 SKIP. The number of units comes from the reader through CB 4 (it depends on the routing).
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NN = get_compile_time_arg_val(1);
    constexpr uint32_t SKIP = get_compile_time_arg_val(2);  // debug: 1 = no matmul / SFPU (data movement only)
    constexpr uint32_t c_X = 0, c_W = 1, c_OUT = 2, c_WS = 3, c_META = 4;
    compute_kernel_hw_startup(c_W, c_X, c_OUT);
    cb_wait_front(c_META, 1);
    const uint32_t nu = read_tile_value(c_META, 0, 0);
    cb_pop_front(c_META, 1);
    if (nu == 0) {
        return;
    }
    cb_wait_front(c_X, Kt);
    for (uint32_t q = 0; q < nu; ++q) {
        cb_wait_front(c_W, 2 * NN * Kt);
        cb_wait_front(c_WS, 1);
        for (uint32_t nb = 0; nb < NN; ++nb) {
            tile_regs_acquire();
            if constexpr (!SKIP) {
            reconfig_data_format_srca(c_WS, c_W);  // formats are not switched by the inits (no sentinel build)
            matmul_init(c_X, c_W);
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(c_X, c_W, k, (nb * 2) * Kt + k, 0);
            }
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(c_X, c_W, k, (nb * 2 + 1) * Kt + k, 1);
            }
            silu_tile_init();
            silu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            reconfig_data_format_srca(c_W, c_WS);
            copy_init(c_WS);
            copy_tile(c_WS, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(c_OUT, 1);
            pack_tile(0, c_OUT);
            cb_push_back(c_OUT, 1);
            tile_regs_release();
        }
        cb_pop_front(c_W, 2 * NN * Kt);
        cb_pop_front(c_WS, 1);
    }
    cb_pop_front(c_X, Kt);
}
