// Qwen4 indexer (doc/14, QSA) — gather the raw indexer keys of rows base..base+T-1 (base = POS[0] rounded down to a
// multiple of 4: the blocks completed by a T-row step, T % 4 == 0) from the paged bf16 row cache into one bf16
// tile row OUT [1, 1, 32, HD] (row r = position base + r; rows >= T zero). One core.
//   CACHE : row-major, page = RPP rows of HD bf16: page of p = PT[p / BS] * (BS / RPP) + (p % BS) / RPP
// CT: 0 T, 1 HDT, 2 BS, 3 RPP, 4 POSB, 5 PTB, then accessors POS, PT, CACHE, OUT.  RT: 0..3 addresses
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t HDT = get_compile_time_arg_val(1);
    constexpr uint32_t BS = get_compile_time_arg_val(2);
    constexpr uint32_t RPP = get_compile_time_arg_val(3);
    constexpr uint32_t POSB = get_compile_time_arg_val(4);
    constexpr uint32_t PTB = get_compile_time_arg_val(5);
    constexpr auto aP = TensorAccessorArgs<6>();
    constexpr auto aT = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aT.next_compile_time_args_offset()>();
    constexpr auto aO = TensorAccessorArgs<aC.next_compile_time_args_offset()>();
    const auto sP = TensorAccessor(aP, get_arg_val<uint32_t>(0));
    const auto sT = TensorAccessor(aT, get_arg_val<uint32_t>(1));
    const auto sC = TensorAccessor(aC, get_arg_val<uint32_t>(2));
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(3));
    constexpr uint32_t HD = HDT * 32, ROWB = HD * 2;
    Noc noc;
    CircularBuffer cpos(0), cpt(1), crow(2), ctl(3);
    cpos.reserve_back(1);
    cpt.reserve_back(1);
    crow.reserve_back(1);
    ctl.reserve_back(HDT);
    noc.async_read(sP, cpos, POSB, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sT, cpt, PTB, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    volatile tt_l1_ptr int32_t* PT = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpt.get_write_ptr());
    const uint32_t base = (uint32_t)reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpos.get_write_ptr())[0] & ~3u;
    const uint32_t rbase = crow.get_write_ptr(), tbase = ctl.get_write_ptr();
    for (uint32_t r = 0; r < T; ++r) {
        const uint32_t p = base + r;
        noc.async_read(sC, crow, ROWB, {.page_id = (uint32_t)PT[p / BS] * (BS / RPP) + (p % BS) / RPP,
                                        .offset_bytes = (p % RPP) * ROWB}, {.offset_bytes = r * ROWB});
    }
    volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbase);
    for (uint32_t i = 0; i < HDT * 512; ++i) tw[i] = 0;
    noc.async_read_barrier();
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t d = 0; d < HDT; ++d) {
            for (uint32_t f = 0; f < 2; ++f) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    tbase + d * 2048 + (((r >> 4) * 2 + f) * 256 + (r & 15) * 16) * 2);
                volatile tt_l1_ptr uint32_t* src =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbase + r * ROWB + (d * 32 + f * 16) * 2);
                for (uint32_t w = 0; w < 8; ++w) dst[w] = src[w];
            }
        }
    }
    for (uint32_t d = 0; d < HDT; ++d) {
        noc.async_write(ctl, sO, 2048, {.offset_bytes = d * 2048}, {.page_id = d});
    }
    noc.async_write_barrier();
}
