// GDN short conv of a T-row step (T-row / batched modes) — reader. Column tile c of the qkv channels is handled by
// core c % NC: reads the selection matrices once (m_hist: 2 tiles, m_shift[0..3]: 2 tiles each), then per column tile
// the conv history Hc, the previous block Bp, this block B (= in-projection output y, column tile c) and the 4 taps
// (full tiles). After reading, B is written to Bp (the previous block of the next step).
// With NAB > 0 the last core (index NC, not one of the NC conv cores) instead reads the a/b logits (NAB tiles of Y from
// column tile ABT) and the full-tile dt_bias / -exp(A_log) rows for the gates (see the compute kernel).
// CT: 0 Ct (qkv column tiles), 1 NC (conv cores), 2 ABT, 3 NAB, accessors HM, SH, HC, BP, Y, TAPS, BIAS, COEF.
// common RT: their addresses.
// CBs: 0 selection (10 tiles), 1 Hc, 2 Bp, 3 B, 4 taps (4 tiles); 8 a/b logits, 9 bias, 10 coef (fp32).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t ABT = get_compile_time_arg_val(2);
    constexpr uint32_t NAB = get_compile_time_arg_val(3);
    constexpr auto aHM = TensorAccessorArgs<4>();
    constexpr auto aSH = TensorAccessorArgs<aHM.next_compile_time_args_offset()>();
    constexpr auto aHC = TensorAccessorArgs<aSH.next_compile_time_args_offset()>();
    constexpr auto aBP = TensorAccessorArgs<aHC.next_compile_time_args_offset()>();
    constexpr auto aY = TensorAccessorArgs<aBP.next_compile_time_args_offset()>();
    constexpr auto aTP = TensorAccessorArgs<aY.next_compile_time_args_offset()>();
    const auto sHM = TensorAccessor(aHM, get_common_arg_val<uint32_t>(0));
    const auto sSH = TensorAccessor(aSH, get_common_arg_val<uint32_t>(1));
    const auto sHC = TensorAccessor(aHC, get_common_arg_val<uint32_t>(2));
    const auto sBP = TensorAccessor(aBP, get_common_arg_val<uint32_t>(3));
    const auto sY = TensorAccessor(aY, get_common_arg_val<uint32_t>(4));
    constexpr auto aBI = TensorAccessorArgs<aTP.next_compile_time_args_offset()>();
    constexpr auto aCO = TensorAccessorArgs<aBI.next_compile_time_args_offset()>();
    const auto sTP = TensorAccessor(aTP, get_common_arg_val<uint32_t>(5));
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    Noc noc;
    if (NAB > 0 && core == NC) {  // gates
        const auto sBI = TensorAccessor(aBI, get_common_arg_val<uint32_t>(6));
        const auto sCO = TensorAccessor(aCO, get_common_arg_val<uint32_t>(7));
        CircularBuffer ca(8), cbi(9), cco(10);
        ca.reserve_back(NAB);
        cbi.reserve_back(NAB);
        cco.reserve_back(NAB);
        for (uint32_t i = 0; i < NAB; ++i) {
            noc.async_read(sY, ca, 2048, {.page_id = ABT + i}, {.offset_bytes = i * 2048});
            noc.async_read(sBI, cbi, 4096, {.page_id = i}, {.offset_bytes = i * 4096});
            noc.async_read(sCO, cco, 4096, {.page_id = i}, {.offset_bytes = i * 4096});
        }
        noc.async_read_barrier();
        ca.push_back(NAB);
        cbi.push_back(NAB);
        cco.push_back(NAB);
        return;
    }
    if (core >= Ct || core >= NC) {
        return;
    }
    CircularBuffer cs(0), ch(1), cp(2), cb(3), ct(4);
    cs.reserve_back(10);
    noc.async_read(sHM, cs, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sHM, cs, 2048, {.page_id = 1}, {.offset_bytes = 2048});
    for (uint32_t i = 0; i < 8; ++i) {
        noc.async_read(sSH, cs, 2048, {.page_id = i}, {.offset_bytes = (2 + i) * 2048});
    }
    for (uint32_t c = core; c < Ct; c += NC) {
        ch.reserve_back(1);
        cp.reserve_back(1);
        cb.reserve_back(1);
        ct.reserve_back(4);
        noc.async_read(sHC, ch, 2048, {.page_id = c}, {.offset_bytes = 0});
        noc.async_read(sBP, cp, 2048, {.page_id = c}, {.offset_bytes = 0});
        noc.async_read(sY, cb, 2048, {.page_id = c}, {.offset_bytes = 0});
        for (uint32_t j = 0; j < 4; ++j) {
            noc.async_read(sTP, ct, 2048, {.page_id = j * Ct + c}, {.offset_bytes = j * 2048});
        }
        noc.async_read_barrier();
        if (c == core) {
            cs.push_back(10);
        }
        // Bp <- B (old Bp already read). Explicit addresses: a CircularBuffer source means its read pointer, and
        // this page is reserved, not pushed
        noc_async_write(cb.get_write_ptr(), sBP.get_noc_addr(c), 2048);
        noc_async_write_barrier();
        ch.push_back(1);
        cp.push_back(1);
        cb.push_back(1);
        ct.push_back(4);
    }
}
