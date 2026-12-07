// lm_head top-k input of a T-row step: the T valid rows of every lm_head chunk packed into few row tiles. Chunk c
// (C of them: [32, >= S*WT tiles] L1 interleaved, rows < T valid) is split into S column parts of WT tiles; virtual
// chunk v = c*S + h goes to rows v*T .. v*T+T-1 of Y [RT*32, WT*32] (DRAM interleaved): output tile (rt, k) gathers
// column tile h*WT + k of the 32/T virtual chunks of row tile rt (rows < T sit in faces 0 and 1 of a tile: two reads
// of T*32 bytes each). Rows past the last virtual chunk stay zero. ttnn.topk over Y takes ~90 us instead of ~520 us
// over the stacked chunks [1, C, 32, W] (doc/14, scripts/bench_topk_shapes.py).
// CT: 0 T (divides 16), 1 S, 2 C, 3 WT, 4 RT, 5 NC (cores), accessors O (any chunk: all alike), Y.
// common RT: 0 Y, 1 .. C the chunk addresses.  CB 0: 2 scratch tiles (bf16).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr uint32_t WT = get_compile_time_arg_val(3);
    constexpr uint32_t RT = get_compile_time_arg_val(4);
    constexpr uint32_t NC = get_compile_time_arg_val(5);
    constexpr uint32_t VPT = 32 / T;  // virtual chunks per row tile
    static_assert(16 % T == 0, "rows < T within faces 0 and 1");
    constexpr auto aO = TensorAccessorArgs<6>();
    constexpr auto aY = TensorAccessorArgs<aO.next_compile_time_args_offset()>();
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (core >= RT * WT) {
        return;
    }
    const auto sY = TensorAccessor(aY, get_common_arg_val<uint32_t>(0));
    const uint32_t buf = CircularBuffer(0).get_write_ptr();
    if constexpr (S * C * T < RT * 32) {
        volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(buf);
        for (uint32_t w = 0; w < 1024; ++w) {
            z[w] = 0;
        }
    }
    uint32_t n = 0;
    for (uint32_t q = core; q < RT * WT; q += NC, ++n) {
        const uint32_t rt = q / WT, k = q % WT;
        const uint32_t l1 = buf + (n & 1) * 2048;
        if (n >= 2) {
            noc_async_writes_flushed();  // the write of tile n - 2 has left this buffer
        }
        for (uint32_t j = 0; j < VPT; ++j) {
            const uint32_t v = rt * VPT + j;
            if (v >= S * C) {
                break;
            }
            const uint32_t c = v / S, h = v % S;
            const uint64_t src = TensorAccessor(aO, get_common_arg_val<uint32_t>(1 + c)).get_noc_addr(h * WT + k);
            const uint32_t r0 = j * T;
            const uint32_t dst = l1 + (r0 / 16) * 1024 + (r0 % 16) * 32;
            noc_async_read(src, dst, T * 32);
            noc_async_read(src + 512, dst + 512, T * 32);
        }
        noc_async_read_barrier();
        noc_async_write(l1, sY.get_noc_addr(q), 2048);
    }
    noc_async_write_barrier();
}
