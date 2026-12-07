// MoE large-T prefill, gather of the expert-sorted rows (tsugumi/moe.py _routed_c): X[r] = h[src[r]] (src = T: a zero
// row), X tiled [R, H] for the grouped GEMM. Replaces concat + embedding + reshape (~1.2 ms a layer at T=2048).
// Work: blocks (rt, nb) = 32 rows x CW columns, rt-major, a contiguous range per core: 32 row reads of CWB bytes
// from the row-major h into a [32, CW] row-major block, tilized by the compute.
// CT: 0 RT (row tiles of X), 1 NB (column blocks of H), 2 NC, 3 CWB (bytes of a block row), 4 T, accessors HR
// (row-major [T, H], page = row), SRC (row-major uint32 [RT, 32], page = a row tile's sources).
// common RT: 0 HR, 1 SRC.  CBs: 0 rows (2 blocks), 5 sources (32 words).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t RT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t CWB = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t PT = CWB / 64;  // tiles of a block
    constexpr auto aH = TensorAccessorArgs<5>();
    constexpr auto aS = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(0));
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t N = RT * NB;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    CircularBuffer cin(0);
    const uint32_t sb = CircularBuffer(5).get_write_ptr();
    volatile uint32_t* src = reinterpret_cast<volatile uint32_t*>(sb);
    uint32_t rprev = 0xFFFFFFFF;
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        const uint32_t rt = q / NB, nb = q % NB;
        if (rt != rprev) {
            noc_async_read(sS.get_noc_addr(rt), sb, 128);
            noc_async_read_barrier();
            rprev = rt;
        }
        cin.reserve_back(PT);
        const uint32_t l1 = cin.get_write_ptr();
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t s = src[r];
            if (s >= T) {
                volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(l1 + r * CWB);
                for (uint32_t i = 0; i < CWB / 4; ++i) {
                    z[i] = 0;
                }
            } else {
                noc_async_read(sH.get_noc_addr(s, nb * CWB), l1 + r * CWB, CWB);
            }
        }
        noc_async_read_barrier();
        cin.push_back(PT);
    }
}
