// Qwen4 hyper-connection, after the down projection — compute: d_n = sum_g P[g] (column tile n), then
//   n <  NA: silu(d_n)       (the low-rank activations, input of the up projection)
//   n == NA: sigmoid(d_n)    (the injection logits of the streams; the caller's expansion mask carries the 2x)
// in fp32 dst. CT: 0 Nt, 1 G, 2 NA.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr uint32_t NA = get_compile_time_arg_val(2);
    constexpr uint32_t c_P = 0, c_O = 1;
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    compute_kernel_hw_startup(c_P, c_P, c_O);
    cb_wait_front(c_P, G);
    tile_regs_acquire();
    copy_init(c_P);
    copy_tile(c_P, 0, 0);
    if constexpr (G > 1) {
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_P);
        for (uint32_t g = 1; g < G; ++g) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_P, g, 0);
        }
    }
    if (n < NA) {
        silu_tile_init();
        silu_tile(0);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_O, 1);
    pack_tile(0, c_O);
    cb_push_back(c_O, 1);
    tile_regs_release();
    cb_pop_front(c_P, G);
}
