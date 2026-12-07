// Interleaved MoE expert stacks -> the bank-local layout of moe_bl.h (one-off at load time).
// KIND 0 (gate/up, src [E*Kt, 2*NJ] tiles): item (e, j) = gate column j then up column j, Kt tiles each, written as
//        one contiguous run to bank (e*NJ + j) % NB at tile (e*NJ + j) / NB * 2Kt.
// KIND 1 (down, src [E*Kt, Nt] tiles): item (e, b) = columns c0(b).. of expert e, column-major (k inner), to bank b at
//        tile e * WMAX * Kt.
// CT: 0 KIND, 1 Kt, 2 NJ or Nt, 3 NB, 4 WB (tile bytes), accessor SRC.  RT: 0 src, 1 dst, 2 first item, 3 stride,
// 4 end item, 5 E0: the source holds experts E0.. (expert e is source expert e - E0; the shared expert, appended as
// expert E, comes from its own [Kt, ..] source with E0 = E).  CB 0: one item's tiles.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_bl.h"

void kernel_main() {
    constexpr uint32_t KIND = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t NB = get_compile_time_arg_val(3);
    constexpr uint32_t WB = get_compile_time_arg_val(4);
    constexpr auto aS = TensorAccessorArgs<5>();
    const auto sS = TensorAccessor(aS, get_arg_val<uint32_t>(0));
    const uint32_t dst = get_arg_val<uint32_t>(1);
    const uint32_t it0 = get_arg_val<uint32_t>(2), stride = get_arg_val<uint32_t>(3), nit = get_arg_val<uint32_t>(4);
    const uint32_t E0 = get_arg_val<uint32_t>(5);
    using C = moe_bl::Cols<NB, N>;
    Noc noc;
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();
    for (uint32_t it = it0; it < nit; it += stride) {
        uint32_t n = 0, bank, addr;
        if constexpr (KIND == 0) {  // it = e * NJ + j
            const uint32_t e = it / N, j = it % N;
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc.async_read(sS, cb, WB, {.page_id = ((e - E0) * Kt + k) * (2 * N) + h * N + j}, {.offset_bytes = n * WB});
                    ++n;
                }
            }
            bank = it % NB;
            addr = dst + it / NB * (2 * Kt) * WB;
        } else {  // it = e * NB + b
            const uint32_t e = it / NB, b = it % NB;
            for (uint32_t c = C::c0(b); c < C::c0(b) + C::w(b); ++c) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc.async_read(sS, cb, WB, {.page_id = ((e - E0) * Kt + k) * N + c}, {.offset_bytes = n * WB});
                    ++n;
                }
            }
            bank = b;
            addr = dst + e * C::WMAX * Kt * WB;
        }
        noc.async_read_barrier();
        for (uint32_t o = 0; o < n * WB; o += 8192) {
            const uint32_t len = n * WB - o < 8192 ? n * WB - o : 8192;
            noc_async_write(l1 + o, get_noc_addr_from_bank_id<true>(bank, addr + o), len);
        }
        noc_async_write_barrier();
    }
}
