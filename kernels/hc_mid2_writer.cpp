// Qwen4 hyper-connection, after hc_pd — writer: core n < NA: page n of ACT [32, NA*32]; the injection core
// (INJ 1, n == NA): pages 0..HC-1 of INJ4 [HC*32, 32]; the RINV core (INJ ? NA : 0): pages 0..HC-1 of RINV
// [HC*32, 32] (fp32). CT: 0 Nt, 1 NA, 2 INJ, 3 HC, accessors ACT, INJ4, RINV.  common RT: their addresses.
// CBs 3 (ACT / INJ4 tiles), 6 (RINV).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t NA = get_compile_time_arg_val(1);
    constexpr uint32_t INJ = get_compile_time_arg_val(2);
    constexpr uint32_t HC = get_compile_time_arg_val(3);
    constexpr auto aX = TensorAccessorArgs<4>();
    constexpr auto aI = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aI.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(1));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(2));
    const uint32_t n = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (n >= Nt) {
        return;
    }
    Noc noc;
    CircularBuffer co(3), cr(6);
    if (n < NA) {
        co.wait_front(1);
        noc.async_write(co, sX, 2048, {.offset_bytes = 0}, {.page_id = n});
    } else {
        co.wait_front(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_write(co, sI, 2048, {.offset_bytes = s * 2048}, {.page_id = s});
        }
    }
    const bool rw = n == (INJ ? NA : 0);
    if (rw) {
        cr.wait_front(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_write(cr, sR, 4096, {.offset_bytes = s * 4096}, {.page_id = s});
        }
    }
    noc.async_write_barrier();
    co.pop_front(n < NA ? 1 : HC);
    if (rw) cr.pop_front(HC);
}
