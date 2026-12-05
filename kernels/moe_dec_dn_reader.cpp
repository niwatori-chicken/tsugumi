// MoE decode, down — reader. out = sum_s A[s] @ Wd[u_s] (A already holds the routing weights): core c owns output
// column tiles (c % (Nt/NN))*NN.. for the slots s = g mod G, g = c / (Nt/NN) (cores with g >= G idle), and streams,
// for each of its slots, the slot's Kt row tiles of A and the [Kt, NN] slice of Wd[u_s]; the compute accumulates
// them in dst, and group g's partial sum goes to row tile g of P [G*32, H] (the caller sums the G row tiles).
// CT: 0 Kt (tiles of I), 1 Nt (tiles of H), 2 NN, 3 T, 4 KS, 5 E, 6 W tile bytes, 7 DBG, 8 G, accessors A, W, ROUTE.
// common RT: 0 addr A, 1 addr W, 2 addr ROUTE (page 0, uint16: U, then the U experts; written by the gate/up kernel).  CBs: 0 A, 1 W, 4 meta (number of slots of this core, 0xFFFFFFFF: idle), 5 scratch.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_dec_route.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;  // compute grid width (define)
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NN = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t KS = get_compile_time_arg_val(4);
    constexpr uint32_t E = get_compile_time_arg_val(5);
    constexpr uint32_t WB = get_compile_time_arg_val(6);
    constexpr uint32_t DBG = get_compile_time_arg_val(7);  // debug: bit 0 skip A reads, bit 1 skip W reads
    constexpr uint32_t G = get_compile_time_arg_val(8);  // slot groups: core group g sums the slots s = g mod G
    constexpr auto aA = TensorAccessorArgs<9>();
    constexpr auto aW = TensorAccessorArgs<aA.next_compile_time_args_offset()>();
    constexpr auto aI = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sI = TensorAccessor(aI, get_common_arg_val<uint32_t>(2));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();  // row-major core index
    Noc noc;
    CircularBuffer ca(0), cw(1), cm(4), ci(5);
    constexpr uint32_t NBC = Nt / NN;  // column blocks
    const uint32_t cb = core % NBC, g = core / NBC;
    if (g >= G) {
        cm.reserve_back(1);
        reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr())[0] = 0xFFFFFFFFu;  // idle core
        cm.push_back(1);
        return;
    }
    ci.reserve_back(1);
    noc.async_read(sI, ci, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    volatile uint16_t* rp = reinterpret_cast<volatile uint16_t*>(ci.get_write_ptr());
    const uint32_t U = rp[0];
    volatile uint16_t* u = rp + 1;
    cm.reserve_back(1);
    reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr())[0] = U > g ? (U - g + G - 1) / G : 0;
    cm.push_back(1);
    const uint32_t c0 = cb * NN;
    for (uint32_t s = g; s < U; s += G) {
        const uint32_t e = u[s];
        cw.reserve_back(Kt * NN);
        uint32_t off = 0;
        for (uint32_t k = 0; k < ((DBG & 2) ? 0 : Kt); ++k) {
            for (uint32_t n = 0; n < NN; ++n) {
                noc.async_read(sW, cw, WB, {.page_id = (e * Kt + k) * Nt + c0 + n}, {.offset_bytes = off});
                off += WB;
            }
        }
        ca.reserve_back(Kt);
        for (uint32_t k = 0; k < ((DBG & 1) ? 0 : Kt); ++k) {
            noc.async_read(sA, ca, 2048, {.page_id = s * Kt + k}, {.offset_bytes = k * 2048});
        }
        noc.async_read_barrier();
        ca.push_back(Kt);
        cw.push_back(Kt * NN);
    }
}
