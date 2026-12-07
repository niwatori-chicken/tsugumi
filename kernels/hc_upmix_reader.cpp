// Qwen4 hyper-connection, up projection + mixing for the large-T prefill (tsugumi/qwen4/hc.py HCKernels.upmix):
// A [T, H] = sum_s sigmoid((ACT @ WU)[:, stream s]) * H'_s * NW_s * R_s, without writing M = ACT @ WU [T, HC*H]
// (hc_mix read it back: 64 MB of DRAM traffic, doc/14).
// Work units u = jg * TT + tt (a row tile tt x JB column tiles jg*JB..), a contiguous range per core: the WU slice of
// the group (JB columns x Kt x HC tiles) and its NW tiles are read when the group changes, ACT's row tile and R once
// per unit, H' per (unit, column).
// CT: 0 Ht, 1 TT, 2 HC, 3 NC, 4 Kt, 5 JB, 6 WB (bytes of a WU tile), accessors ACT, WU, H, NW, R; common RT: addresses.
// CBs: 0 ACT (2*Kt), 1 WU slice (JB*Kt*HC, order [jl][k][s]), 2 H' (2*JB*HC, a unit's [jl][s] at a time), 3 out, 4 NW (JB*HC, [jl][s]), 5 R (HC).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t JB = get_compile_time_arg_val(5);
    constexpr uint32_t WB = get_compile_time_arg_val(6);
    constexpr auto aX = TensorAccessorArgs<7>();
    constexpr auto aW = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    constexpr auto aH = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aN = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aN.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(2));
    const auto sN = TensorAccessor(aN, get_common_arg_val<uint32_t>(3));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(4));
    constexpr uint32_t NU = (Ht / JB) * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    Noc noc;
    CircularBuffer cx(0), cw(1), ch(2), cn(4), cr(5);
    uint32_t gprev = 0xFFFFFFFF;
    for (uint32_t u = c * NU / NC; u < (c + 1) * NU / NC; ++u) {
        const uint32_t jg = u / TT, tt = u % TT;
        if (jg != gprev) {
            cw.reserve_back(JB * Kt * HC);
            cn.reserve_back(JB * HC);
            for (uint32_t jl = 0; jl < JB; ++jl) {
                const uint32_t j = jg * JB + jl;
                for (uint32_t k = 0; k < Kt; ++k) {
                    for (uint32_t s = 0; s < HC; ++s) {
                        noc.async_read(sW, cw, WB, {.page_id = k * HC * Ht + s * Ht + j},
                                       {.offset_bytes = ((jl * Kt + k) * HC + s) * WB});
                    }
                }
                for (uint32_t s = 0; s < HC; ++s) {
                    noc.async_read(sN, cn, 2048, {.page_id = s * Ht + j}, {.offset_bytes = (jl * HC + s) * 2048});
                }
            }
        }
        cx.reserve_back(Kt);
        cr.reserve_back(HC);
        ch.reserve_back(JB * HC);  // the unit's H' tiles in one batch ([jl][s])
        for (uint32_t k = 0; k < Kt; ++k) {
            noc.async_read(sX, cx, 2048, {.page_id = tt * Kt + k}, {.offset_bytes = k * 2048});
        }
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_read(sR, cr, 2048, {.page_id = s * TT + tt}, {.offset_bytes = s * 2048});
        }
        for (uint32_t jl = 0; jl < JB; ++jl) {
            for (uint32_t s = 0; s < HC; ++s) {
                noc.async_read(sH, ch, 2048, {.page_id = (s * TT + tt) * Ht + jg * JB + jl},
                               {.offset_bytes = (jl * HC + s) * 2048});
            }
        }
        noc.async_read_barrier();
        if (jg != gprev) {
            cw.push_back(JB * Kt * HC);
            cn.push_back(JB * HC);
            gprev = jg;
        }
        cx.push_back(Kt);
        cr.push_back(HC);
        ch.push_back(JB * HC);
    }
}
