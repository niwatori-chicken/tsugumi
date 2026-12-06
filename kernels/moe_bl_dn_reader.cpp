// MoE decode with bank-local weights (moe_bl.h), down — reader. out = sum_s A[s] @ Wd[u_s]: core m of bank b (ROLES
// define, as the gate/up kernel) owns output column tiles n0 .. n0 + nn of bank b's chunk and, for every slot s,
// streams the slot's A rows and the [Kt, nn] column-major slice of Wd[u_s] (one contiguous run in bank b, one block
// per column); the compute keeps the nn sums in dst over all slots. No partial sums between cores.
// A: [TT, 32] tiles (TT > 0: the gate/up kernel wrote them at the start of A's 2 KB pages) or whole tiles.
// CT: 0 Kt (tiles of I), 1 Nt (tiles of H), 2 T, 3 NB, 4 M, 5 WB, 6 NBUF, 7 MAXF, 8 TT, accessors A, ROUTE.
// common RT: 0 A, 1 W (bank-local base), 2 ROUTE (page 0: uint16 U, then the U experts).
// CBs: 0 A (2 slots of Kt tiles), 1 W (NBUF blocks of Kt tiles), 4 meta (U, n0, nn; U = 0: idle), 5 route page.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_bl.h"

constexpr uint8_t ROLES[] = {ROLES_INIT};

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr uint32_t NB = get_compile_time_arg_val(3);
    constexpr uint32_t M = get_compile_time_arg_val(4);
    constexpr uint32_t WB = get_compile_time_arg_val(5);
    constexpr uint32_t NBUF = get_compile_time_arg_val(6);
    constexpr uint32_t MAXF = get_compile_time_arg_val(7);
    constexpr auto aA = TensorAccessorArgs<9>();
    constexpr auto aI = TensorAccessorArgs<aA.next_compile_time_args_offset()>();
    using C = moe_bl::Cols<NB, Nt>;
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    CircularBuffer ca(0), cw(1), cm(4), ci(5);
    const uint32_t role = ROLES[core];
    cm.reserve_back(1);
    volatile uint32_t* meta = reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr());
    if (role == 0) {
        meta[0] = 0;
        cm.push_back(1);
        return;
    }
    const uint32_t b = (role - 1) / M, m = (role - 1) % M;
    const uint32_t n0 = C::c0(b) + C::w(b) * m / M, nn = C::c0(b) + C::w(b) * (m + 1) / M - n0;
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    const uint32_t wbase = get_common_arg_val<uint32_t>(1);
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(2));
    Noc noc;
    constexpr uint32_t TT = get_compile_time_arg_val(8);
    constexpr uint32_t AB = TT ? TT * 64 : 2048;  // bytes of an A tile
    ci.reserve_back(1);
    noc.async_read(sI, ci, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    volatile uint16_t* rp = reinterpret_cast<volatile uint16_t*>(ci.get_write_ptr());
    const uint32_t U = rp[0];
    meta[0] = U;
    meta[1] = n0;
    meta[2] = nn;
    cm.push_back(1);
    moe_bl::Ring<Kt, NBUF, MAXF> ring(cw, WB);
    constexpr uint32_t ATRID = 15;
    for (uint32_t s = 0; s < U; ++s) {
        const uint32_t e = rp[1 + s];
        const uint32_t addr = wbase + (e * C::WMAX + n0 - C::c0(b)) * Kt * WB;
        for (uint32_t n = 0; n < nn; ++n) {
            ring.issue(b, addr + n * Kt * WB);
        }
        ca.reserve_back(Kt);
        const uint32_t a0 = ca.get_write_ptr();
        noc_async_read_set_trid(ATRID);
        for (uint32_t k = 0; k < Kt; ++k) {
            noc_async_read(sA.get_noc_addr(s * Kt + k), a0 + k * AB, AB);
        }
        noc_async_read_barrier_with_trid(ATRID);
        ca.push_back(Kt);
    }
    ring.flush();
}
