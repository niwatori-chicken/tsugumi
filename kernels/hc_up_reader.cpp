// Qwen4 hyper-connection, up projection + mixing — reader. Core j (< Ht) owns output column tile j of
//   a = sum_s sigmoid(ACT @ WU[:, s*Ht + j]) * HN[s, j] * NW[s, j]
// ACT [32, Kt*32] (pages k), WU [Kt*32, HC*Ht*32] tiles (page k*(HC*Ht) + n), HN / NW: the stacked-stream
// [HC*32, Ht*32] tensors (page s*Ht + j); NW holds (1 + w) / HC.
// RN 1 (hc_pd / hc_mid2 path): HN is the unnormalized h' and RINV [HC*32, 32] (fp32, page s: stream s's 1/rms in
// every column) is multiplied in too.
// CT: 0 Kt, 1 Ht, 2 HC, 3 WU tile bytes, 4 RN, accessors ACT, WU, HN, NW, RINV. common RT: their addresses.
// CBs: 0 ACT (Kt), 1 WU (Kt*HC, k-major), 2 HN (HC), 3 NW (HC), 5 RINV (HC).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t WB = get_compile_time_arg_val(3);
    constexpr uint32_t RN = get_compile_time_arg_val(4);
    constexpr auto aX = TensorAccessorArgs<5>();
    constexpr auto aW = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    constexpr auto aH = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    constexpr auto aN = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aN.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const auto sW = TensorAccessor(aW, get_common_arg_val<uint32_t>(1));
    const auto sH = TensorAccessor(aH, get_common_arg_val<uint32_t>(2));
    const auto sN = TensorAccessor(aN, get_common_arg_val<uint32_t>(3));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(4));
    const uint32_t j = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (j >= Ht) {
        return;
    }
    Noc noc;
    CircularBuffer cx(0), cw(1), ch(2), cn(3), cr(5);
    constexpr uint32_t Nt = HC * Ht;
    cw.reserve_back(Kt * HC);
    uint32_t off = 0;
    for (uint32_t k = 0; k < Kt; ++k) {
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_read(sW, cw, WB, {.page_id = k * Nt + s * Ht + j}, {.offset_bytes = off});
            off += WB;
        }
    }
    cx.reserve_back(Kt);
    for (uint32_t k = 0; k < Kt; ++k) {
        noc.async_read(sX, cx, 2048, {.page_id = k}, {.offset_bytes = k * 2048});
    }
    ch.reserve_back(HC);
    cn.reserve_back(HC);
    for (uint32_t s = 0; s < HC; ++s) {
        noc.async_read(sH, ch, 2048, {.page_id = s * Ht + j}, {.offset_bytes = s * 2048});
        noc.async_read(sN, cn, 2048, {.page_id = s * Ht + j}, {.offset_bytes = s * 2048});
    }
    if constexpr (RN) {
        cr.reserve_back(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            noc.async_read(sR, cr, 4096, {.page_id = s}, {.offset_bytes = s * 4096});
        }
    }
    noc.async_read_barrier();
    cw.push_back(Kt * HC);
    cx.push_back(Kt);
    ch.push_back(HC);
    cn.push_back(HC);
    if constexpr (RN) cr.push_back(HC);
}
