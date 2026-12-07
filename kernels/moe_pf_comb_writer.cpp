// MoE large-T prefill combine — writer: block (tt, nb) [32, 128] row-major -> rows tt*32.. of OUT (row-major [T, H],
// page = row) at byte offset nb*CWB. CT: 0 TT, 1 NB, 2 NC, 3 CWB, accessor OUT. common RT: 0 OUT. CB 2.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#ifndef PFC_TILE
#define PFC_TILE 0  // 1: OUT is TILE [T, H]: a block is CWB / 64 tiles (tt, nb * CWB / 64 + i)
#endif

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t TT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t CWB = get_compile_time_arg_val(3);
    constexpr auto aO = TensorAccessorArgs<4>();
    const auto sO = TensorAccessor(aO, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t N = TT * NB;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    CircularBuffer co(2);
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        const uint32_t tt = q / NB, nb = q % NB;
        co.wait_front(CWB / 64);
        const uint32_t l1 = co.get_read_ptr();
#if PFC_TILE
        for (uint32_t i = 0; i < CWB / 64; ++i) {
            noc_async_write(l1 + i * 2048, sO.get_noc_addr((tt * NB + nb) * (CWB / 64) + i), 2048);
        }
#else
        for (uint32_t r = 0; r < 32; ++r) {
            noc_async_write(l1 + r * CWB, sO.get_noc_addr(tt * 32 + r, nb * CWB), CWB);
        }
#endif
        noc_async_writes_flushed();
        co.pop_front(CWB / 64);
    }
    noc_async_write_barrier();
}
