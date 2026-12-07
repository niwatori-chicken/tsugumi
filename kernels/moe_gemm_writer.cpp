// Grouped (MoE) GEMM — writer: per unit and row group (RT row tiles computed, the first rr <= RT of them real), per
// column block nb (step CT) the rr * CT tiles (r, nb + c) in the compute's order, one barrier per block.
// SPLIT: columns >= Nt/2 go to a second tensor Y2 (gate | up halves of one matmul into two [R, N/2] tensors).
// CT: 0 Nt, 1 NN, 2 CT, 3 RT, 4 DBG (1: skip the writes), 5 SPLIT, 6 U (unit slots per core), accessors Y, Y2.
// RT: 0 addr Y, 1 n units, then U x (e, r0, nr, n0), then addr Y2
// ROWMAJ=1 (RT = 1, no SPLIT): Y is row-major [R, Nt*32] (page = row); a block is [32, CT*32] row-major (compute
// pack_untilize): 32 row writes of CT*64 bytes.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#ifndef FUSE
#define FUSE 0
#endif

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t NN = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t RT = get_compile_time_arg_val(3);
    constexpr uint32_t DBG = get_compile_time_arg_val(4);
    constexpr uint32_t SPLIT = get_compile_time_arg_val(5);
    constexpr uint32_t U = get_compile_time_arg_val(6);
    constexpr auto aY = TensorAccessorArgs<7>();
    constexpr auto aY2 = TensorAccessorArgs<aY.next_compile_time_args_offset()>();
#if SCHED  // (see moe_gemm_reader.cpp) common RT: addr Y, addr Y2; the schedule from CB 3
    const auto sY = TensorAccessor(aY, get_common_arg_val<uint32_t>(0));
    const auto sY2 = TensorAccessor(aY2, get_common_arg_val<uint32_t>(1));
    CircularBuffer cs(3);
    cs.wait_front(1);
    volatile tt_l1_ptr uint32_t* SP = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs.get_read_ptr());
    const uint32_t nu = SP[0];
    auto ua = [&](uint32_t u, uint32_t f) -> uint32_t { return SP[1 + 4 * u + f]; };
#else
    const auto sY = TensorAccessor(aY, get_arg_val<uint32_t>(0));
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const auto sY2 = TensorAccessor(aY2, get_arg_val<uint32_t>(2 + 4 * U));
    auto ua = [&](uint32_t u, uint32_t f) -> uint32_t { return get_arg_val<uint32_t>(2 + 4 * u + f); };
#endif
    constexpr uint32_t Nh = SPLIT ? Nt / 2 : Nt;  // row stride (tiles) of the output tensor(s)
    constexpr uint32_t TB = 2048;
    Noc noc;
    CircularBuffer co(2);
    for (uint32_t u = 0; u < nu; ++u) {
        const uint32_t r0 = ua(u, 1);
        const uint32_t nr = ua(u, 2);
        const uint32_t n0 = ua(u, 3);
        for (uint32_t g = 0; g < nr; g += RT) {
            const uint32_t rr = nr - g < RT ? nr - g : RT;
            for (uint32_t nb = 0; nb < NN; nb += CT) {
#if FUSE  // 2 tiles (columns n0 + nb / 2 + c) of the SiLU product per block, Y [R, Nt/2 * 32]
                co.wait_front(2);
                for (uint32_t c = 0; c < 2; ++c) {
                    noc.async_write(co, sY, TB, {.offset_bytes = c * TB},
                                    {.page_id = (r0 + g) * (Nt / 2) + n0 + nb / 2 + c});
                }
                noc.async_write_barrier();
                co.pop_front(2);
                continue;
#endif
                co.wait_front(RT * CT);
#if ROWMAJ
                {
                    const uint32_t l1 = co.get_read_ptr(), row0 = (r0 + g) * 32;
                    for (uint32_t r = 0; r < (DBG ? 0 : 32); ++r) {
                        noc_async_write(l1 + r * CT * 64, sY.get_noc_addr(row0 + r, (n0 + nb) * 64), CT * 64);
                    }
                    noc.async_write_barrier();
                    co.pop_front(RT * CT);
                    continue;
                }
#endif
                uint32_t j = 0;
                for (uint32_t r = 0; r < (DBG ? 0 : rr); ++r) {
                    for (uint32_t c = 0; c < CT; ++c, ++j) {
                        const uint32_t col = n0 + nb + c;
                        const uint32_t row = r0 + g + r;
                        if (SPLIT && col >= Nh) {
                            noc.async_write(co, sY2, TB, {.offset_bytes = j * TB}, {.page_id = row * Nh + col - Nh});
                        } else {
                            noc.async_write(co, sY, TB, {.offset_bytes = j * TB}, {.page_id = row * Nh + col});
                        }
                    }
                }
                noc.async_write_barrier();
                co.pop_front(RT * CT);
            }
        }
    }
}
