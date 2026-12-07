// Grouped (MoE) GEMM, large-T prefill — reader. Y[rows of expert e] = X[rows] @ W[e] for a host-built schedule.
// X [1,1,R,K] bf16 TILE (rows sorted by expert, each expert's rows padded to whole row tiles),
// W [1,1,E*K,N] bfp4 TILE (expert e in rows e*K..), Y [1,1,R,N] bf16 TILE.
// A unit (e, r0, nr, n0) = row tiles r0..r0+nr-1 of expert e, output column tiles n0..n0+NN-1: the [K, NN] slice of
// W[e] is read into L1 once and every row tile of the unit is multiplied by it.
// CT: 0 Kt, 1 Nt, 2 NN, 3 U (units per core, padded), 4 W tile bytes, 5 RT (row tiles per block), 6 WPAGE (1: W
// is a row-major tensor with one page per (expert, column slice), see MoEGemm.relayout), 7 DBG, 8 LAYOUT (0: W
// interleaved; 1 / 2: the bank-local gate/up / down layout of moe_bl.h, W = its per-bank base), 9 NB (DRAM banks),
// accessors X, W.
// RT: 0 addr X, 1 addr W, 2 n units, then U x (e, r0, nr, n0), then the row tiles of X
// SCHED=1: no per-core args (building them cost ~0.8 ms of host time a launch, doc/14). common RT: addr X, addr W,
// addr S, row tiles of X; S uint32 row-major [cores, SW], page c = core c (c = y * GRID_X + x): n units, then the
// units. The reader puts its page in CB 3 (compute and writer read it there).
// GATH=1 (SCHED, RT = 1): X is not a tensor: row r of row tile rt is h[SRC[rt][r]] (SRC[rt][r] >= GATH_T: zero), read
// as whole rows (Kt * 64 B) from the row-major h into CB 6 ([32, Kt*32] row-major; the compute tilizes it into CB 0).
// common RT 4, 5: addr HR (row-major [GATH_T, Kt*32], page = row), addr SRC (row-major uint32 [Rt, 32]); accessors
// HR, SRC after S. Replaces the gather kernel (writing and reading X: ~0.6 ms a layer, doc/14). The token is the low
// 16 bits of a SRC word; WSCALE=1: the high 16 bits are the row's routing weight (bf16, moe_route*.cpp), put in a
// tile of CB 7 (every element of row r = w_r) per row tile for the compute to scale silu(gate) * up.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_bl.h"
#ifndef FUSE
#define FUSE 0
#endif
#ifndef GATH
#define GATH 0
#endif
#ifndef WSCALE
#define WSCALE 0
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NN = get_compile_time_arg_val(2);
    constexpr uint32_t WB = get_compile_time_arg_val(4);
    constexpr uint32_t RT = get_compile_time_arg_val(5);
    constexpr uint32_t WPAGE = get_compile_time_arg_val(6);
    constexpr uint32_t DBG = get_compile_time_arg_val(7);  // debug: bit 0 skip X reads, bit 1 skip W reads
    constexpr uint32_t LAYOUT = get_compile_time_arg_val(8);
    constexpr uint32_t NB = get_compile_time_arg_val(9);
    constexpr auto aX = TensorAccessorArgs<10>();
    constexpr auto aW = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
#if SCHED
    constexpr auto aS = TensorAccessorArgs<aW.next_compile_time_args_offset()>();
    const uint32_t ax = get_common_arg_val<uint32_t>(0), wbase = get_common_arg_val<uint32_t>(1);
    const auto sS = TensorAccessor(aS, get_common_arg_val<uint32_t>(2));
    const uint32_t Rt = get_common_arg_val<uint32_t>(3);
    Noc noc;
    CircularBuffer cs(3);
    cs.reserve_back(1);
    noc.async_read(sS, cs, SW * 4, {.page_id = (uint32_t)(get_absolute_logical_y() * GRID_X + get_absolute_logical_x())},
                   {.offset_bytes = 0});
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* SP = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs.get_write_ptr());
    cs.push_back(1);
    const uint32_t nu = SP[0];
    auto ua = [&](uint32_t u, uint32_t f) -> uint32_t { return SP[1 + 4 * u + f]; };
#if GATH
    constexpr auto aHR = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    constexpr auto aSR = TensorAccessorArgs<aHR.next_compile_time_args_offset()>();
    const auto sHR = TensorAccessor(aHR, get_common_arg_val<uint32_t>(4));
    const auto sSR = TensorAccessor(aSR, get_common_arg_val<uint32_t>(5));
    CircularBuffer cxr(6);
    const uint32_t srcb = CircularBuffer(4).get_write_ptr();
    volatile tt_l1_ptr uint32_t* SRCV = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcb);
#endif
#else
    const uint32_t ax = get_arg_val<uint32_t>(0), wbase = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    const uint32_t Rt = get_arg_val<uint32_t>(3 + 4 * get_compile_time_arg_val(3));  // row tiles of X
    auto ua = [&](uint32_t u, uint32_t f) -> uint32_t { return get_arg_val<uint32_t>(3 + 4 * u + f); };
    Noc noc;
#endif
    const auto sX = TensorAccessor(aX, ax);
    const auto sW = TensorAccessor(aW, wbase);
    constexpr uint32_t XB = 2048;
    CircularBuffer cx(0), cw(1);
    for (uint32_t u = 0; u < nu; ++u) {
        const uint32_t e = ua(u, 0);
        const uint32_t r0 = ua(u, 1);
        const uint32_t nr = ua(u, 2);
        const uint32_t n0 = ua(u, 3);
        cw.reserve_back(Kt * NN);
        if constexpr (DBG & 2) {
        } else if constexpr (LAYOUT) {
            const uint32_t l1 = cw.get_write_ptr();
            uint32_t off = 0;
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t i = 0; i < NN; ++i) {
                    // FUSE (gate/up): column i of the slice = (gate, gate, up, up) of columns n0 + 2 (i / 4) + i % 2
                    const uint32_t n = FUSE ? ((i & 2) ? Nt / 2 : 0) + n0 + (i >> 2) * 2 + (i & 1) : n0 + i;
                    uint32_t bank, tile;
                    if constexpr (LAYOUT == 1) {  // unit (e, j) = gate column j, then up column j
                        constexpr uint32_t NJ = Nt / 2;
                        const uint32_t it = e * NJ + n % NJ;
                        bank = it % NB;
                        tile = it / NB * (2 * Kt) + (n / NJ) * Kt + k;
                    } else {  // column chunk of bank b, column-major
                        using C = moe_bl::Cols<NB, Nt>;
                        bank = C::bank(n);
                        tile = (e * C::WMAX + n - C::c0(bank)) * Kt + k;
                    }
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + tile * WB), l1 + off, WB);
                    off += WB;
                }
            }
        } else if constexpr (WPAGE) {  // W pre-arranged: one page per (expert, column slice) holding its [Kt][NN] tiles
            noc.async_read(sW, cw, Kt * NN * WB, {.page_id = e * (Nt / NN) + n0 / NN}, {.offset_bytes = 0});
        } else {
            uint32_t off = 0;
            for (uint32_t k = 0; k < Kt; ++k) {
                const uint32_t base = (e * Kt + k) * Nt + n0;
                for (uint32_t n = 0; n < NN; ++n) {
                    noc.async_read(sW, cw, WB, {.page_id = base + n}, {.offset_bytes = off});
                    off += WB;
                }
            }
        }
        noc.async_read_barrier();
        cw.push_back(Kt * NN);
#if GATH
        for (uint32_t g = 0; g < nr; ++g) {
            noc_async_read(sSR.get_noc_addr(r0 + g), srcb, 128);
            noc.async_read_barrier();
#if WSCALE
            {
                CircularBuffer cwt(7);
                cwt.reserve_back(1);
                volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cwt.get_write_ptr());
                for (uint32_t r = 0; r < 32; ++r) {  // row r: row r % 16 of faces 2 (r / 16) and 2 (r / 16) + 1
                    const uint32_t b = SRCV[r] >> 16;
                    const uint32_t v = b | (b << 16);
                    volatile tt_l1_ptr uint32_t* f = wt + (r >> 4) * 256 + (r & 15) * 8;
                    for (uint32_t i = 0; i < 8; ++i) {
                        f[i] = v;
                        f[128 + i] = v;
                    }
                }
                cwt.push_back(1);
            }
#endif
            cxr.reserve_back(Kt);
            const uint32_t l1 = cxr.get_write_ptr();
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t sr = SRCV[r] & 0xFFFF;
                if (sr >= GATH_T) {
                    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + r * Kt * 64);
                    for (uint32_t i = 0; i < Kt * 16; ++i) z[i] = 0;
                } else {
                    noc_async_read(sHR.get_noc_addr(sr), l1 + r * Kt * 64, Kt * 64);
                }
            }
            noc.async_read_barrier();
            cxr.push_back(Kt);
        }
        continue;
#endif
        for (uint32_t g = 0; g < nr; g += RT) {
            cx.reserve_back(RT * Kt);  // always RT row tiles (rows past the tensor: its last row tile)
            for (uint32_t r = 0; r < ((DBG & 1) ? 0 : RT); ++r) {
                const uint32_t row = r0 + g + r < Rt ? r0 + g + r : Rt - 1;
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc.async_read(sX, cx, XB, {.page_id = row * Kt + k}, {.offset_bytes = (r * Kt + k) * XB});
                }
            }
            noc.async_read_barrier();
            cx.push_back(RT * Kt);
        }
    }
}
