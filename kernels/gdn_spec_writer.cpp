// Fused GDN — writer: state snapshot after every token (slot r0 + t), then the output tiles.
// CT args: 0 HPC, 1 NSLOT (rows of this core, or 1 = final state only), 2 NV, 3 PART (several cores per head: write
//          only rows [r0, r1) of the output tiles), 4 VS (cores per head, column split: this core's state tiles
//          (i, j0 + j) and output tiles j0 + j, j < 4 / VS), then TensorAccessorArgs for S, O.
// RT args: 0 S addr, 1 O addr, 2 first head, 3 r0 (first row / snapshot slot of this core), 4 r1 (end of its output
//          rows), 5 j0, 6 / 7 the partner core's NoC x / y (VS 2: its c_PR gets this core's partial norm sum c_PX,
//          then its semaphore 0 is incremented)

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_Sout = 16, c_Oout = 17, c_PX = 21, c_PR = 22;

template <typename Acc>
FORCE_INLINE void write_tiles(Noc& noc, const Acc& acc, uint32_t cb_id, uint32_t first, uint32_t n) {
    CircularBuffer cb(cb_id);
    const uint32_t tsz = get_tile_size(cb_id);
    for (uint32_t i = 0; i < n; ++i) {
        cb.wait_front(1);
        noc.async_write(cb, acc, tsz, {.offset_bytes = 0}, {.page_id = first + i});
        noc.async_writes_flushed();
        cb.pop_front(1);
    }
}

// rows [r0, r1) of n bf16 tiles: per 16-row block, the two faces' runs of (rows x 32 bytes)
template <typename Acc>
FORCE_INLINE void write_rows(Noc& noc, const Acc& acc, uint32_t cb_id, uint32_t first, uint32_t n, uint32_t r0,
                             uint32_t r1) {
    CircularBuffer cb(cb_id);
    for (uint32_t i = 0; i < n; ++i) {
        cb.wait_front(1);
        for (uint32_t b = 0; b < 2; ++b) {
            const uint32_t lo = r0 > b * 16 ? r0 : b * 16;
            const uint32_t hi = r1 < b * 16 + 16 ? r1 : b * 16 + 16;
            if (lo >= hi) {
                continue;
            }
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t off = (((b * 2 + f) * 256) + (lo & 15) * 16) * 2;
                noc.async_write(cb, acc, (hi - lo) * 32, {.offset_bytes = off},
                                {.page_id = first + i, .offset_bytes = off});
            }
        }
        noc.async_writes_flushed();
        cb.pop_front(1);
    }
}

void kernel_main() {
    constexpr uint32_t HPC = get_compile_time_arg_val(0);
    constexpr uint32_t T = get_compile_time_arg_val(1);
    constexpr uint32_t NV = get_compile_time_arg_val(2);
    constexpr uint32_t PART = get_compile_time_arg_val(3);
    constexpr uint32_t VS = get_compile_time_arg_val(4);
    constexpr uint32_t NJ = 4 / VS;
    constexpr auto aS = TensorAccessorArgs<5>();
    constexpr auto aO = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    const auto sS = TensorAccessor(aS, get_arg_val<uint32_t>(0));
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(1));
    const uint32_t h0 = get_arg_val<uint32_t>(2);
    const uint32_t r0 = get_arg_val<uint32_t>(3);
    const uint32_t r1 = get_arg_val<uint32_t>(4);
    const uint32_t j0 = get_arg_val<uint32_t>(5);
    const uint32_t sb = T == 1 ? 0 : r0;  // final-state-only (prefill): slot 0
    Noc noc;
    // the partner's c_PR: the same L1 address as here (same CB layout; a 1-tile CB, written once per head)
    const uint32_t pr_addr = CircularBuffer(c_PR).get_write_ptr();
    for (uint32_t hh = 0; hh < HPC; ++hh) {
        const uint32_t h = h0 + hh;
        // one token's snapshot (4 x NJ tiles) at a time, one flush each (c_Sout holds two tokens: the compute
        // packs the next while these go out)
        CircularBuffer cs(c_Sout);
        const uint32_t ssz = get_tile_size(c_Sout);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t base = ((sb + t) * NV + h) * 16;
            cs.wait_front(4 * NJ);
            for (uint32_t i = 0; i < 4; ++i) {
                for (uint32_t j = 0; j < NJ; ++j) {
                    noc.async_write(cs, sS, ssz, {.offset_bytes = (i * NJ + j) * ssz},
                                    {.page_id = base + i * 4 + j0 + j});
                }
            }
            noc.async_writes_flushed();
            cs.pop_front(4 * NJ);
        }
        if constexpr (VS > 1) {
            CircularBuffer cx(c_PX);
            cx.wait_front(1);
            const uint32_t px = get_arg_val<uint32_t>(6), py = get_arg_val<uint32_t>(7);
            noc_async_write(cx.get_read_ptr(), get_noc_addr(px, py, pr_addr), get_tile_size(c_PX));
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(0)), 1);
            cx.pop_front(1);
            write_tiles(noc, sO, c_Oout, h * 4 + j0, NJ);
        } else if constexpr (PART) {
            write_rows(noc, sO, c_Oout, h * 4, 4, r0, r1);
        } else {
            write_tiles(noc, sO, c_Oout, h * 4, 4);
        }
    }
    noc.async_write_barrier();
}
