// FP8 probe — compute: FP8 e4m3 (CB 0, unpacked to fp32 dest) -> bf16 tiles (CB 16).
// MODE 0: CB 0 holds tiles (copy_tile);  MODE 1: CB 0 holds 32 row-major rows of 8 tiles' width (tilize_block)
// MODE 2: CB 0 holds bf16 tiles, CB 16 is FP8 (pack to FP8)
// MODE 3: as 1, the hardware started up on bf16 CBs (1 -> 17) and a bf16 copy done first;
// MODE 6: as 3, the unpacker reconfigured to the FP8 CB before tilize_init
// MODE 5: as 0 (copy_tile of FP8 tiles) after the same bf16 start
// CT: 0 N (tiles), 1 MODE
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t c_in = 0, c_out = 16;
    if constexpr (MODE >= 3) {
        compute_kernel_hw_startup(1, 17);
    } else {
        compute_kernel_hw_startup(c_in, c_out);
    }
    if constexpr (MODE == 0 || MODE == 2 || MODE == 5) {
        if constexpr (MODE == 5) {
            reconfig_data_format_srca(1);
            copy_init(1);
            tile_regs_acquire();
            copy_tile(1, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
            reconfig_data_format_srca(c_in);
            pack_reconfig_data_format(c_out);
        }
        copy_init(c_in);
        for (uint32_t b = 0; b < N; b += 8) {
            cb_wait_front(c_in, 8);
            for (uint32_t j = 0; j < 8; ++j) {
                tile_regs_acquire();
                copy_tile(c_in, j, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(c_out, 1);
                pack_tile(0, c_out);
                cb_push_back(c_out, 1);
                tile_regs_release();
            }
            cb_pop_front(c_in, 8);
        }
    } else {
        if constexpr (MODE >= 3) {
            reconfig_data_format_srca(1);
            copy_init(1);
            tile_regs_acquire();
            copy_tile(1, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
        if constexpr (MODE == 6) {
            reconfig_data_format_srca(c_in);
            pack_reconfig_data_format(c_out);
        }
        tilize_init(c_in, 8, c_out);
        for (uint32_t b = 0; b < N; b += 8) {
            cb_wait_front(c_in, 8);
            cb_reserve_back(c_out, 8);
            tilize_block(c_in, 8, c_out);
            cb_push_back(c_out, 8);
            cb_pop_front(c_in, 8);
        }
        tilize_uninit(c_in, c_out);
    }
}
