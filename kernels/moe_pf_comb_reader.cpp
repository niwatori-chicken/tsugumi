// MoE large-T prefill, combine of the routed experts (tsugumi/moe.py _routed_c): out[t] = sum_j w[t, j] * Y[pos[t, j]]
// with Y the down GEMM's output in row-major [R, H] (rows sorted by expert). Replaces untilize + embedding + reshape
// + multiply + sum (~1.8 ms a layer at T=2048, doc/14).
// Work: blocks (tt, nb) = 32 tokens x CW columns (CW = 4 tiles = 128), tt-major, a contiguous range per core. A block
// of slot j is [32, CW] row-major = 4 pseudo-tiles of [8, CW] (2 KB each): 32 row reads of CW*2 bytes. Elementwise
// ops do not care about the layout, so the compute multiplies and adds them as tiles.
// Per row tile tt the reader reads the table (pos, weight bits) of its 32 tokens and builds the KS weight blocks
// (every element of row r = w[r, j]), held until tt changes.
// CT: 0 TT (row tiles of T), 1 NB (column blocks of H), 2 KS, 3 NC, 4 CWB (bytes of a block row), accessors Y (row-major, page = row), TBL
// (row-major uint32 [T, 2 KS]: pos then bf16 weight bits). common RT: 0 Y, 1 TBL.
// CBs: 0 gathered rows (2 x KS x 4 tiles), 1 weights (KS x 4 tiles), 5 table scratch (32 x 2KS words).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#ifndef PFC_ADD
#define PFC_ADD 0  // 1 (with PFC_TILE): also read the PT tiles of S (TILE [T, H], accessor after TBL, common RT 2)
#endif
#ifndef PFC_NOW
#define PFC_NOW 0  // 1: the rows are already weighted (moe_gemm WSCALE): weight blocks of 1.0, built once
#endif

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t TT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t KS = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t CWB = get_compile_time_arg_val(4);  // bytes of a block row
    constexpr uint32_t PT = CWB / 64;  // 2 KB pseudo-tiles of a slot's block (32 rows)
    constexpr auto aY = TensorAccessorArgs<5>();
    constexpr auto aT = TensorAccessorArgs<aY.next_compile_time_args_offset()>();
    const auto sY = TensorAccessor(aY, get_common_arg_val<uint32_t>(0));
    const auto sT = TensorAccessor(aT, get_common_arg_val<uint32_t>(1));
#if PFC_ADD
    constexpr auto aA = TensorAccessorArgs<aT.next_compile_time_args_offset()>();
    const auto sA = TensorAccessor(aA, get_common_arg_val<uint32_t>(2));
    CircularBuffer ca(4);
#endif
    constexpr uint32_t N = TT * NB;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    CircularBuffer cg(0), cw(1);
    const uint32_t tb = CircularBuffer(5).get_write_ptr();
    volatile uint32_t* tbl = reinterpret_cast<volatile uint32_t*>(tb);
    uint32_t tprev = 0xFFFFFFFF;
    for (uint32_t q = c * N / NC; q < (c + 1) * N / NC; ++q) {
        const uint32_t tt = q / NB, nb = q % NB;
        if (tt != tprev) {
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_read(sT.get_noc_addr(tt * 32 + r), tb + r * 8 * KS, 8 * KS);
            }
            noc_async_read_barrier();
            if (PFC_NOW && tprev != 0xFFFFFFFF) {
                tprev = tt;
                goto rows;
            }
            cw.reserve_back(KS * PT);  // the compute released the previous row tile's blocks
            volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(cw.get_write_ptr());
            for (uint32_t j = 0; j < ((PFC_DBG & 2) ? 0 : KS); ++j) {
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t b = PFC_NOW ? 0x3F80 : tbl[r * 2 * KS + KS + j] & 0xFFFF;
                    const uint32_t v = b | (b << 16);
                    volatile uint32_t* row = w + j * PT * 512 + r * (CWB / 4);  // block j: PT * 2 KB
                    for (uint32_t i = 0; i < CWB / 4; ++i) {
                        row[i] = v;
                    }
                }
            }
            cw.push_back(KS * PT);
            tprev = tt;
        }
    rows:
        cg.reserve_back(KS * PT);
        const uint32_t l1 = cg.get_write_ptr();
        for (uint32_t j = 0; j < ((PFC_DBG & 4) ? 0 : KS); ++j) {
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_read(sY.get_noc_addr(tbl[r * 2 * KS + j], nb * CWB), l1 + j * PT * 2048 + r * CWB, CWB);
            }
        }
#if PFC_ADD
        ca.reserve_back(PT);
        for (uint32_t i = 0; i < PT; ++i) {
            noc_async_read(sA.get_noc_addr(tt * NB * PT + nb * PT + i), ca.get_write_ptr() + i * 2048, 2048);
        }
#endif
        noc_async_read_barrier();
        cg.push_back(KS * PT);
#if PFC_ADD
        ca.push_back(PT);
#endif
    }
}
