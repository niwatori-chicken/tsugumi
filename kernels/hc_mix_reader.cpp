// Qwen4 hyper-connection mixing for the large-T prefill (tsugumi/qwen4/hc.py HCKernels.mix): A [T, H] =
// sum_s sigmoid(M[:, stream s]) * HN_s * NW_s, with M = ACT @ WU [T, HC*H] (column tile s*Ht + j), HN [HC, T, H]
// (the normalized streams), NW [HC*32, H] (row block s = stream s's weight, rows alike). Replaces 4 slices + concat +
// 2 multiplies + a reduction (~1 ms at T=2048, doc/14).
// Core c owns output tiles q in [c*N/NC, (c+1)*N/NC), N = Ht*TT, column-major (q = j*TT + tt): NW is read only when
// the column j changes. CT: 0 Ht, 1 TT (row tiles), 2 HC, 3 NC, accessors M, HN, NW. common RT: their addresses.
// CBs: 0 M (2*HC), 1 HN (2*HC), 2 NW (HC), 4 R (2*HC).
// RN 1: HN is the unnormalized H' (hc_pre) and R [1, HC, T, 32] (page s * TT + tt, 1/rms in every column) scales it.
// CT 4 RN, accessor R after NW; common RT 3: its address.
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
    constexpr uint32_t RN = get_compile_time_arg_val(4);
    constexpr auto aM = TensorAccessorArgs<5>();
    constexpr auto aH = TensorAccessorArgs<aM.next_compile_time_args_offset()>();
    constexpr auto aN = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    const auto sM = TensorAccessor(aM, get_common_arg_val<uint32_t>(0));
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(1));
    const auto sN = TensorAccessor(aN, get_common_arg_val<uint32_t>(2));
    constexpr auto aR = TensorAccessorArgs<aN.next_compile_time_args_offset()>();
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(3));
    constexpr uint32_t N = Ht * TT;
    const uint32_t c = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (c >= NC) {
        return;
    }
    const uint32_t q0 = c * N / NC, q1 = (c + 1) * N / NC;
    Noc noc;
    CircularBuffer cm(0), ch(1), cn(2), cr(4);
    uint32_t jprev = 0xFFFFFFFF;
    for (uint32_t q = q0; q < q1; ++q) {
        const uint32_t j = q / TT, tt = q % TT;
        if (j != jprev) {
            cn.reserve_back(HC);
            for (uint32_t s = 0; s < HC; ++s) {
                noc.async_read(sN, cn, 2048, {.page_id = s * Ht + j}, {.offset_bytes = s * 2048});
            }
        }
        cm.reserve_back(HC);
        ch.reserve_back(HC);
        if constexpr (RN) cr.reserve_back(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_read(sM, cm, 2048, {.page_id = tt * HC * Ht + s * Ht + j}, {.offset_bytes = s * 2048});
            noc.async_read(sH, ch, 2048, {.page_id = (s * TT + tt) * Ht + j}, {.offset_bytes = s * 2048});
            if constexpr (RN) noc.async_read(sR, cr, 2048, {.page_id = s * TT + tt}, {.offset_bytes = s * 2048});
        }
        noc.async_read_barrier();
        if (j != jprev) {
            cn.push_back(HC);
            jprev = j;
        }
        cm.push_back(HC);
        ch.push_back(HC);
        if constexpr (RN) cr.push_back(HC);
    }
}
