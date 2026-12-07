// Grouped (MoE) GEMM — compute: per unit, blocks of RT row tiles x CT column tiles with matmul_block (each unpacked
// W tile serves RT rows), the unit's W slice ([Kt][NN] tiles) held in CB 1, RT row tiles of X in CB 0 (always RT,
// so the CBs wrap evenly: the last group of a unit computes rows beyond it and the writer drops them).
// Output order per row group: for nb (step CT): for r < RT: for c < CT: tile (r, nb + c).
// CT: 0 Kt, 1 NN, 2 CT, 3 RT (RT * CT <= 4 with fp32 dest).  RT: 0 n units, then 4 values per unit (nr = slot 2)
// ROWMAJ=1 (RT = 1): the CT tiles of a block are packed untilized ([32, CT*32] row-major; the writer writes rows).
// FUSE=1 (gate/up, RT = 1, CT = 4): a block's columns are (gate j, gate j+1, up j, up j+1) (moe_gemm_reader.cpp);
// silu(gate) * up in fp32 dest, 2 tiles packed per block (the SiLU product op and the gate / up tensors go away).
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#ifndef FUSE
#define FUSE 0
#endif
#ifndef GATH
#define GATH 0
#endif
#ifndef WSCALE
#define WSCALE 0  // FUSE + GATH: silu(gate) * up times the row's routing weight (tile in CB 7 per row tile)
#endif
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NN = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t RT = get_compile_time_arg_val(3);
    constexpr uint32_t SKIP = get_compile_time_arg_val(4);  // debug: 1 = no matmul (data movement only)
#if SCHED  // the schedule in CB 3 (moe_gemm_reader.cpp): n units, then (e, r0, nr, n0) per unit
    cb_wait_front(3, 1);
    const uint32_t nu = read_tile_value(3, 0, 0);
#else
    const uint32_t nu = get_arg_val<uint32_t>(0);
#endif
    constexpr uint32_t c_X = 0, c_W = 1, c_OUT = 2;
    compute_kernel_hw_startup(c_W, c_X, c_OUT);  // srcA = in1 (W) format, srcB = in0 (X)
    matmul_block_init(c_X, c_W, 0, CT, RT, Kt);
#if ROWMAJ
    static_assert(RT == 1, "row-major output: one row tile per block");
    pack_untilize_dest_init<CT>(c_OUT);
#endif
    for (uint32_t u = 0; u < nu; ++u) {
#if SCHED
        const uint32_t nr = read_tile_value(3, 0, 3 + 4 * u);
#else
        const uint32_t nr = get_arg_val<uint32_t>(3 + 4 * u);
#endif
        cb_wait_front(c_W, Kt * NN);
        for (uint32_t g = 0; g < nr; g += RT) {
#if GATH  // the row tile's rows (CB 6, row-major) -> tiles in c_X (moe_gemm_reader.cpp)
            cb_wait_front(6, Kt);
#if WSCALE
            cb_wait_front(7, 1);
#endif
            cb_reserve_back(c_X, Kt);
            reconfig_data_format_srca(c_W, 6);  // unpack bf16 rows (srcA was set up for the bfp4 W)
            tilize_init(6, Kt, c_X);
            tilize_block(6, Kt, c_X);
            tilize_uninit(6, c_X);
            cb_push_back(c_X, Kt);
            cb_pop_front(6, Kt);
            reconfig_data_format(c_W, c_X);  // srcA = W (bfp4) again (the tilize unpacked bf16 rows into srcA)
            pack_reconfig_data_format(c_OUT);
            matmul_block_init(c_X, c_W, 0, CT, RT, Kt);
#endif
            cb_wait_front(c_X, RT * Kt);
            for (uint32_t nb = 0; nb < NN; nb += CT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < (SKIP ? 0 : Kt); ++k) {
                    matmul_block(c_X, c_W, k, k * NN + nb, 0, false, CT, RT, Kt);
                }
#if FUSE
                silu_tile_init();
                silu_tile(0);
                silu_tile(1);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 3, 1);
#if WSCALE
                reconfig_data_format_srca(c_W, 7);
                copy_tile_to_dst_init_short(7);
                copy_tile(7, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 2, 1);
                reconfig_data_format_srca(7, c_W);
#endif
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(c_OUT, 2);
                pack_tile(0, c_OUT);
                pack_tile(1, c_OUT);
                cb_push_back(c_OUT, 2);
                tile_regs_release();
                matmul_block_init(c_X, c_W, 0, CT, RT, Kt);
                continue;
#endif
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(c_OUT, RT * CT);
#if ROWMAJ
                pack_untilize_dest<CT>(c_OUT);
#else
                for (uint32_t j = 0; j < RT * CT; ++j) {
                    pack_tile(j, c_OUT);
                }
#endif
                cb_push_back(c_OUT, RT * CT);
                tile_regs_release();
            }
            cb_pop_front(c_X, RT * Kt);
#if WSCALE
            cb_pop_front(7, 1);
#endif
        }
        cb_pop_front(c_W, Kt * NN);
    }
}
