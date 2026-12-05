// MoE decode, gate/up — writer: unit q (slot s, columns j0..j0+NN-1) -> tiles (s, j0 + nb) of A [Umax*32, I].
// The expert list comes from the reader (CB 6 page: U, then the U experts).
// CT: 0 Ng (tiles of I), 1 NN, 2 T, 3 KS, 4 E, 5 NC, accessor A.  common RT: 0 addr A.
// CBs: 2 out, 6 route page.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_dec_route.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;  // compute grid width (define)
    constexpr uint32_t Ng = get_compile_time_arg_val(0);
    constexpr uint32_t NN = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr uint32_t KS = get_compile_time_arg_val(3);
    constexpr uint32_t E = get_compile_time_arg_val(4);
    constexpr uint32_t NC = get_compile_time_arg_val(5);
    constexpr auto aA = TensorAccessorArgs<6>();
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();  // row-major core index
    constexpr uint32_t NB = Ng / NN;
    Noc noc;
    CircularBuffer co(2), ci(6);
    ci.wait_front(1);
    const uint32_t U = reinterpret_cast<volatile uint16_t*>(ci.get_read_ptr())[0];
    ci.pop_front(1);
    uint16_t qs[128];
    const uint32_t mine = moe_my_units<NB, NC>(U, core, qs);
    for (uint32_t i = 0; i < mine; ++i) {
        const uint32_t q = qs[i];
        const uint32_t s = q / NB, j0 = (q % NB) * NN;
        for (uint32_t nb = 0; nb < NN; ++nb) {
            co.wait_front(1);
            noc.async_write(co, sA, 2048, {.offset_bytes = 0}, {.page_id = s * Ng + j0 + nb});
            noc.async_write_barrier();
            co.pop_front(1);
        }
    }
}
