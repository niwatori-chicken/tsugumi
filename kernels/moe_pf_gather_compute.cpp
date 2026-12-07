// MoE large-T prefill gather — compute: tilize each [32, CW] row-major block (PT tiles). CT: 0 RT, 1 NB, 2 NC, 3 PT.
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t RT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t PT = get_compile_time_arg_val(3);
    constexpr uint32_t c_I = 0, c_O = 2;
    constexpr uint32_t N = RT * NB;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    compute_kernel_hw_startup(c_I, c_O);
    tilize_init(c_I, PT, c_O);
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        cb_wait_front(c_I, PT);
        cb_reserve_back(c_O, PT);
        tilize_block(c_I, PT, c_O);
        cb_push_back(c_O, PT);
        cb_pop_front(c_I, PT);
    }
    tilize_uninit(c_I, c_O);
}
