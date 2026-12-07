// Qwen4 indexer scores (doc/14, QSA) — compute: per chunk, tilize the 32 key rows; per row tile
// S = relu(Q K^T) (4 dim tiles), then O = (mask) + H S with H the head-sum matrix (row tl = sum of rows h*TPT + tl).
// CT: 0 TPT.  RT: 0 NU
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"

constexpr uint32_t c_Q = 0, c_KR = 1, c_K = 2, c_S = 3, c_H = 4, c_MASK = 5, c_INFO = 6, c_O = 16;

FORCE_INLINE void pack_to(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

void kernel_main() {
    constexpr uint32_t TPT = get_compile_time_arg_val(0);
    const uint32_t NU = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_Q, c_K, c_S);
    cb_wait_front(c_H, 1);
    for (uint32_t u = 0; u < NU; ++u) {
        cb_wait_front(c_INFO, 1);
        const uint32_t nloc = read_tile_value(c_INFO, 0, 0);
        const uint32_t c0 = read_tile_value(c_INFO, 0, 1);
        const uint32_t P0 = read_tile_value(c_INFO, 0, 2);
        const uint32_t nrt = read_tile_value(c_INFO, 0, 3);
        const uint32_t rt0 = read_tile_value(c_INFO, 0, 4);
        cb_pop_front(c_INFO, 1);
        if (!nloc) continue;
        cb_wait_front(c_Q, nrt * 4);
        for (uint32_t i = 0; i < nloc; ++i) {
            const uint32_t c = c0 + i;
            cb_wait_front(c_KR, 4);
            cb_reserve_back(c_K, 4);
            reconfig_data_format_srca(c_KR);
            pack_reconfig_data_format(c_K);
            tilize_init(c_KR, 4, c_K);
            tilize_block(c_KR, 4, c_K);
            tilize_uninit(c_KR, c_K);
            cb_push_back(c_K, 4);
            cb_pop_front(c_KR, 4);
            cb_wait_front(c_K, 4);
            for (uint32_t r = 0; r < nrt; ++r) {
                tile_regs_acquire();
                reconfig_data_format(c_K, c_Q);
                matmul_init(c_Q, c_K, 1);
                for (uint32_t kd = 0; kd < 4; ++kd) {
                    matmul_tiles(c_Q, c_K, r * 4 + kd, kd, 0);
                }
                relu_tile_init();
                relu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, c_S);
                tile_regs_release();
                cb_wait_front(c_S, 1);
                tile_regs_acquire();
                const uint32_t tf = (rt0 + r) * TPT;  // the reader's mask predicate
                const bool mk = (c + 1) * 32 > (P0 + tf + 1) / 4;
                if (mk) {
                    cb_wait_front(c_MASK, 1);
                    reconfig_data_format_srca(c_MASK);
                    copy_init(c_MASK);
                    copy_tile(c_MASK, 0, 0);
                }
                reconfig_data_format(c_S, c_H);
                matmul_init(c_H, c_S, 0);
                matmul_tiles(c_H, c_S, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, c_O);
                tile_regs_release();
                cb_pop_front(c_S, 1);
                if (mk) cb_pop_front(c_MASK, 1);
            }
            cb_pop_front(c_K, 4);
        }
        cb_pop_front(c_Q, nrt * 4);
    }
    cb_pop_front(c_H, 1);
}
