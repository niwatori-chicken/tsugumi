// MoE decode, final combine — compute: sigmoid of the router tile holding the shared gate (column 0), then
// S * bcast_cols(sigmoid) + P[0] + ... + P[G-1] in fp32 dst. CT: 0 Nt, 1 G.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr uint32_t c_R = 0, c_S = 1, c_P = 2, c_O = 3, c_SG = 4;
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    compute_kernel_hw_startup(c_R, c_R, c_O);
    cb_wait_front(c_R, 1);
    tile_regs_acquire();
    copy_init(c_R);
    copy_tile(c_R, 0, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_SG, 1);
    pack_tile(0, c_SG);
    cb_push_back(c_SG, 1);
    tile_regs_release();
    cb_wait_front(c_SG, 1);
    cb_wait_front(c_S, 1);
    cb_wait_front(c_P, G);
    tile_regs_acquire();
    mul_bcast_cols_init(c_S, c_SG);
    mul_tiles_bcast_cols(c_S, c_SG, 0, 0, 0);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_P);
    for (uint32_t g = 0; g < G; ++g) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_P, g, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_O, 1);
    pack_tile(0, c_O);
    cb_push_back(c_O, 1);
    tile_regs_release();
}
