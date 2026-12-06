// MoE decode with bank-local weights, down — writer: the core's nn output tiles -> columns n0.. of OUT [32, H]
// (n0, nn as the reader: moe_bl::Cols chunk of the core's bank, split over its M cores).
// TT > 0: the compute packs [TT, 32] tiles; each goes to rows < TT of a zeroed output tile.
// CT: 0 Nt, 1 NB, 2 M, 3 TT, accessor OUT.  common RT: 0 OUT.  CB 2 out.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_bl.h"

constexpr uint8_t ROLES[] = {ROLES_INIT};

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t M = get_compile_time_arg_val(2);
    constexpr uint32_t TT = get_compile_time_arg_val(3);
    constexpr auto aO = TensorAccessorArgs<4>();
    using C = moe_bl::Cols<NB, Nt>;
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    const uint32_t role = ROLES[core];
    if (role == 0) {
        return;
    }
    const uint32_t b = (role - 1) / M, m = (role - 1) % M;
    const uint32_t n0 = C::c0(b) + C::w(b) * m / M, nn = C::c0(b) + C::w(b) * (m + 1) / M - n0;
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(0));
    Noc noc;
    CircularBuffer co(2);
    co.wait_front(nn);
    if constexpr (TT) {
        for (uint32_t n = 0; n < nn; ++n) {  // zero the tile first (rows >= TT)
            const uint64_t d = sO.get_noc_addr(n0 + n);
            for (uint32_t o = 0; o < 2048; o += MEM_ZEROS_SIZE) {
                noc_async_write(MEM_ZEROS_BASE, d + o, MEM_ZEROS_SIZE);
            }
        }
        noc_async_write_barrier();
        const uint32_t l1 = co.get_read_ptr();
        for (uint32_t n = 0; n < nn; ++n) {
            const uint64_t d = sO.get_noc_addr(n0 + n);
            noc_async_write(l1 + n * TT * 64, d, TT * 32);
            noc_async_write(l1 + n * TT * 64 + TT * 32, d + 512, TT * 32);
        }
    } else {
        for (uint32_t n = 0; n < nn; ++n) {
            noc.async_write(co, sO, 2048, {.offset_bytes = n * 2048}, {.page_id = n0 + n});
        }
    }
    noc.async_write_barrier();
    co.pop_front(nn);
}
