// Qwen4 large-T prefill, gated residual down projection — writer: W_s column tiles by multicast, and the output.
// The CB holds all Nt columns of W_s (reserved at once, so slot n is at the same address on every core). Column n
// is sent by core n of the stream's rectangle (Nt senders read DRAM in parallel): every other core reserves, then
// increments READY on that sender; the sender waits for all, reads W_s[:, n] (Kt tiles) into slot n, multicasts it
// to the same address of the others and sets their VALID_n (same NOC and VC: the data arrives first).
// The columns are then pushed in order as their VALID arrives; column n's output tiles are written after column n+1
// is pushed.
// Semaphores: 0 READY (on each sender), 1 + n VALID_n.
// CT: 0 Mt, 1 Kt, 2 Nt, 3 WTB (W tile bytes), then accessors W, D.
// RT: 0 W addr, 1 D addr, 2 s, 3 r0, 4 NR, 5 my index i in the rectangle, 6..9 rectangle noc x0 y0 x1 y1,
//     10 ndest (cores of the rectangle - 1), 11 + 2n, 12 + 2n: noc x, y of column n's sender
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t WTB = get_compile_time_arg_val(3);
    constexpr auto aW = TensorAccessorArgs<4>();
    constexpr auto aD = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    const auto sW = TensorAccessor(aW, get_arg_val<uint32_t>(0));
    const auto sD = TensorAccessor(aD, get_arg_val<uint32_t>(1));
    const uint32_t s = get_arg_val<uint32_t>(2), r0 = get_arg_val<uint32_t>(3), NR = get_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(5);
    const uint32_t x0 = get_arg_val<uint32_t>(6), y0 = get_arg_val<uint32_t>(7);
    const uint32_t x1 = get_arg_val<uint32_t>(8), y1 = get_arg_val<uint32_t>(9);
    const uint32_t ndest = get_arg_val<uint32_t>(10);
    constexpr uint32_t OTB = 4096;  // fp32 output tiles
    constexpr uint32_t CB = Kt * WTB;  // bytes of one column
    Noc noc;
    CircularBuffer cw(1), co(16);
    const uint32_t ready_a = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_a);
    // NOC 1 numbers the coordinates the other way round: its multicast rectangle starts at the far corner
    auto mc = [&](uint32_t addr) -> uint64_t {
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                              : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    };
    cw.reserve_back(Nt * Kt);
    const uint32_t base = cw.get_write_ptr();
    for (uint32_t n = 0; n < Nt; ++n) {  // I am ready for every column
        if (n != me) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(11 + 2 * n), get_arg_val<uint32_t>(12 + 2 * n),
                                           ready_a), 1);
        }
    }
    if (me < Nt) {  // my column
        const uint32_t wp = base + me * CB;
        for (uint32_t k = 0; k < Kt; ++k) {
            noc_async_read(sW.get_noc_addr((s * Kt + k) * Nt + me), wp + k * WTB, WTB);
        }
        noc_async_read_barrier();
        const uint32_t valid_a = get_semaphore(1 + me);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_a) = 1;
        if (ndest) {
            noc_semaphore_wait(ready, ndest);
            noc_async_write_multicast(wp, mc(wp), CB, ndest);
            noc_semaphore_set_multicast(valid_a, mc(valid_a), ndest);
        }
    }
    for (uint32_t n = 0; n <= Nt; ++n) {
        if (n < Nt) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1 + n)), 1);
            cw.push_back(Kt);
        }
        if (n > 0) {
            for (uint32_t r = 0; r < NR; ++r) {
                co.wait_front(1);
                noc.async_write(co, sD, OTB, {.offset_bytes = 0}, {.page_id = (s * Mt + r0 + r) * Nt + (n - 1)});
                noc.async_write_barrier();
                co.pop_front(1);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
