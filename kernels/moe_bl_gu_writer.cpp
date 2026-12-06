// MoE decode with bank-local weights, gate/up — writer: unit (s, j) of this core (same enumeration as the reader)
// -> tile (s, j) of A [Umax*32, I]. The expert list comes from the reader (CB 6 page: U, then the U experts).
// CT: 0 NJ, 1 NB, 2 M, 3 tile bytes of A (a [TT, 32] tile at the start of each 2 KB page when TT < 32), accessor A.  common RT: 0 addr A.  CBs: 2 out, 6 route page.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_bl.h"

constexpr uint8_t ROLES[] = {ROLES_INIT};

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t NJ = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t M = get_compile_time_arg_val(2);
    constexpr uint32_t AB = get_compile_time_arg_val(3);
    constexpr auto aA = TensorAccessorArgs<4>();
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    const uint32_t role = ROLES[core];
    if (role == 0) {
        return;
    }
    const uint32_t b = (role - 1) / M, m = (role - 1) % M;
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    Noc noc;
    CircularBuffer co(2), ci(6);
    ci.wait_front(1);
    const uint16_t* rp = reinterpret_cast<const uint16_t*>(ci.get_read_ptr());
    moe_bl::gu_units<NB, NJ, M>(rp + 1, rp[0], b, m, [&](uint32_t s, uint32_t j, uint32_t) {
        co.wait_front(1);
        noc.async_write(co, sA, AB, {.offset_bytes = 0}, {.page_id = s * NJ + j});
        noc_async_writes_flushed();  // the page may be reused once its data has left (no round trip per tile)
        co.pop_front(1);
    });
    noc_async_write_barrier();
    ci.pop_front(1);
}
