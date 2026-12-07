// Qwen4 large-T prefill, gated residual down projection — compute: for each column tile n (W_s[:, n], Kt tiles
// from the writer's multicast), the core's NR output tiles (row r: sum over k of A[r, k] W[k, n]), fp32.
// (matmul_block with rt_dim > 1, ct_dim = 1 gave wrong rows: matmul_tiles.)  CT: 0 Kt, 1 Nt.  RT: 0 NR
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t c_A = 0, c_W = 1, c_O = 16;

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    const uint32_t NR = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_W, c_A, c_O);  // matmul: in1 (W) unpacks to srcA, in0 (A) to srcB
    matmul_init(c_A, c_W, 0);
    for (uint32_t r = 0; r < NR; ++r) cb_wait_front(c_A, (r + 1) * Kt);  // (the rows arrive one by one)
    for (uint32_t n = 0; n < Nt; ++n) {
        cb_wait_front(c_W, Kt);
        for (uint32_t r = 0; r < NR; ++r) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(c_A, c_W, r * Kt + k, k, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(c_O, 1);
            pack_tile(0, c_O);
            cb_push_back(c_O, 1);
            tile_regs_release();
        }
        cb_pop_front(c_W, Kt);
    }
    if (NR) cb_pop_front(c_A, NR * Kt);
}
