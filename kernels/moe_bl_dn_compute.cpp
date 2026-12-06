// MoE decode with bank-local weights, down — compute: nn (<= 8, fp32 dst in full sync) output tiles accumulated in
// dst over all U slots and Kt inner tiles, packed once. W blocks are column-major: tile n * Kt + k.
// TT > 0: A and the output are [TT, 32] tiles, custom_mm_block (split accumulation, finalized on the last slot).
// The reader passes U (0: idle core), n0, nn through CB 4.  CT: 0 Kt, 1 TT.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/experimental/custom_mm.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t c_A = 0, c_W = 1, c_OUT = 2, c_META = 4;
    if constexpr (TT) {
        custom_mm_block_init<false, true, false, true>(c_A, c_W, c_OUT);
    } else {
        compute_kernel_hw_startup(c_W, c_A, c_OUT);
    }
    cb_wait_front(c_META, 1);
    const uint32_t U = read_tile_value(c_META, 0, 0);
    const uint32_t nn = read_tile_value(c_META, 0, 2);
    cb_pop_front(c_META, 1);
    if (U == 0) {
        return;
    }
    if constexpr (!TT) {
        matmul_init(c_A, c_W);
    }
    tile_regs_acquire();
    for (uint32_t s = 0; s < U; ++s) {
        cb_wait_front(c_A, Kt);
        for (uint32_t n = 0; n < nn; ++n) {
            cb_wait_front(c_W, Kt);
            if constexpr (TT) {
                if (s + 1 == U) {
                    custom_mm_block<true>(c_A, c_W, 0, 0, n, Kt);
                } else {
                    custom_mm_block<false>(c_A, c_W, 0, 0, n, Kt);
                }
            } else {
                for (uint32_t k = 0; k < Kt; ++k) {
                    matmul_tiles(c_A, c_W, k, k, n);
                }
            }
            cb_pop_front(c_W, Kt);
        }
        cb_pop_front(c_A, Kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_OUT, nn);
    for (uint32_t n = 0; n < nn; ++n) {
        pack_tile(n, c_OUT);
    }
    cb_push_back(c_OUT, nn);
    tile_regs_release();
}
