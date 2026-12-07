// MoE decode with bank-local weights (moe_bl.h), gate/up — reader. A[s] = silu(x @ Wg[u_s]) * (x @ Wu[u_s]) * w[:, u_s]
// for the distinct experts u_s of the first T rows. Only the cores with a role (ROLES define: 1 + b * M + m for core m
// of bank b, 0 idle) work; each streams the units (s, j) of its bank (moe_bl::gu_units) in blocks of BLK tiles.
// The working cores share the top k of the router logits (moe_route_row: rows dealt round robin, results exchanged
// through CB 7 and semaphore 0) and list the experts; the list goes to the writer (CB 6) and, from the core of role 1,
// to the ROUTE page for the down kernel.
// SHARED_IN=1 (ROUTE_IN only): the shared expert is expert E of the weights and always the last slot; its routing
// weight is sigmoid(logit column E) of each row (CB 5 holds E/32 + 1 tiles).
// ROUTE_IN=0 (large T): LG is the top-k index tile (uint16) and WTS (accessor and common RT 4) the weight tile (bf16).
// CT: 0 Kt, 1 NJ (tiles of I), 2 T, 3 KS, 4 E, 5 NB, 6 M, 7 WB, 8 BLK, 9 NBUF, 10 MAXF, 11 TT (x as [TT, 32] tiles:
// rows < TT of each x tile, faces 0 and 1; 0 = whole tiles), accessors X, LG, ROUTE [, WTS].
// common RT: 0 X, 1 W (bank-local base), 2 LG, 3 ROUTE [, 4 WTS].
// CBs: 0 X (Kt tiles, kept), 1 W (NBUF * BLK tiles), 3 weight tile (2 pages), 4 meta (units of this core), 5 logits,
// 6 route page to the writer (uint16: U, then the U experts).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "moe_dec_route.h"
#include "moe_bl.h"

constexpr uint8_t ROLES[] = {ROLES_INIT};

// x's Kt row tiles into CB 0: whole tiles, or (TT > 0) rows < TT of faces 0 and 1 as [TT, 32] tiles
template <uint32_t Kt, uint32_t TT, typename A>
inline void read_x(Noc& noc, const A& sX, CircularBuffer& cx) {
    cx.reserve_back(Kt);
    const uint32_t l1 = cx.get_write_ptr();
    for (uint32_t k = 0; k < Kt; ++k) {
        const uint64_t src = sX.get_noc_addr(k);
        if constexpr (TT) {
            noc_async_read(src, l1 + k * TT * 64, TT * 32);
            noc_async_read(src + 512, l1 + k * TT * 64 + TT * 32, TT * 32);
        } else {
            noc_async_read(src, l1 + k * 2048, 2048);
        }
    }
}

void kernel_main() {
    constexpr uint32_t GX = GRID_X;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NJ = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr uint32_t KS = get_compile_time_arg_val(3);
    constexpr uint32_t E = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr uint32_t M = get_compile_time_arg_val(6);
    constexpr uint32_t WB = get_compile_time_arg_val(7);
    constexpr uint32_t BLK = get_compile_time_arg_val(8);
    constexpr uint32_t NBUF = get_compile_time_arg_val(9);
    constexpr uint32_t MAXF = get_compile_time_arg_val(10);
    constexpr uint32_t TT = get_compile_time_arg_val(11);
    constexpr uint32_t UT = 2 * Kt;  // tiles per unit
    static_assert(UT % BLK == 0, "blocks split units evenly");
    constexpr auto aX = TensorAccessorArgs<12>();
    constexpr auto aL = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    constexpr auto aR = TensorAccessorArgs<aL.next_compile_time_args_offset()>();
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    CircularBuffer cx(0), cw(1), cs(3), cm(4), cl(5), cr(6);
    const uint32_t role = ROLES[core];
    if (role == 0) {
        cm.reserve_back(1);
        reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr())[0] = 0;
        cm.push_back(1);
        return;
    }
    const uint32_t b = (role - 1) / M, m = (role - 1) % M;
    const auto sX = TensorAccessor(aX, get_common_arg_val<uint32_t>(0));
    const uint32_t wbase = get_common_arg_val<uint32_t>(1);
    const auto sL = TensorAccessor(aL, get_common_arg_val<uint32_t>(2));
    const auto sR = TensorAccessor(aR, get_common_arg_val<uint32_t>(3));
    Noc noc;
    // routing-weight tile pages: zero once (rows >= T stay zero), x's row tile in flight during the top k
    const uint32_t wt0 = cs.get_write_ptr();
    moe_bl::zero_l1(wt0, 2 * 2048);
#if ROUTE_IN
    constexpr uint32_t NLT = E / 32 + SHARED_IN;
    cl.reserve_back(NLT);
    for (uint32_t c = 0; c < NLT; ++c) {
        noc.async_read(sL, cl, 2048, {.page_id = c}, {.offset_bytes = c * 2048});
    }
    noc.async_read_barrier();
    read_x<Kt, TT>(noc, sX, cx);
    uint16_t ix[T * KS], wv[T * KS];
    {
        // rows r = role - 1, role - 1 + NW, .. are this core's; each goes (KS ids, KS weights) to row r of every
        // working core's exchange page (CB 7, same address on all), then a semaphore increment per row; every core
        // waits for all T rows
        constexpr uint32_t NW = NB * M;
        constexpr uint8_t NOCXY[] = {ROLE_NOC};
        volatile uint16_t* lgp = reinterpret_cast<volatile uint16_t*>(cl.get_write_ptr());
        const uint32_t xb = CircularBuffer(7).get_write_ptr();
        const uint32_t sem = get_semaphore(0);
        uint32_t nr = 0;
        for (uint32_t r = role - 1; r < T; r += NW) {
            volatile uint16_t* row = reinterpret_cast<volatile uint16_t*>(xb + r * 4 * KS);
            moe_route_row<KS, E>(lgp, r, row, row + KS);
            for (uint32_t w = 0; w < NW; ++w) {
                noc_async_write(xb + r * 4 * KS, get_noc_addr(NOCXY[2 * w], NOCXY[2 * w + 1], xb + r * 4 * KS), 4 * KS);
            }
            ++nr;
        }
        if (nr) {
            noc_async_write_barrier();
            for (uint32_t w = 0; w < NW; ++w) {
                noc_semaphore_inc(get_noc_addr(NOCXY[2 * w], NOCXY[2 * w + 1], sem), nr);
            }
        }
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), T);
        volatile uint16_t* xr = reinterpret_cast<volatile uint16_t*>(xb);
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t j = 0; j < KS; ++j) {
                ix[r * KS + j] = xr[r * 2 * KS + j];
                wv[r * KS + j] = xr[r * 2 * KS + KS + j];
            }
        }
    }
#else
    constexpr auto aV = TensorAccessorArgs<aR.next_compile_time_args_offset()>();
    const auto sV = TensorAccessor(aV, get_common_arg_val<uint32_t>(4));
    cl.reserve_back(2);
    noc.async_read(sL, cl, 2048, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sV, cl, 2048, {.page_id = 0}, {.offset_bytes = 2048});
    noc.async_read_barrier();
    read_x<Kt, TT>(noc, sX, cx);
    uint16_t ix[T * KS], wv[T * KS];
    {
        volatile uint16_t* ti = reinterpret_cast<volatile uint16_t*>(cl.get_write_ptr());
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t j = 0; j < KS; ++j) {
                ix[r * KS + j] = ti[moe_tile_off(r, j)];
                wv[r * KS + j] = ti[1024 + moe_tile_off(r, j)];
            }
        }
    }
#endif
    uint16_t u[(T * KS < E ? T * KS : E) + SHARED_IN];
#if SHARED_IN
    uint16_t sw[T];
    uint32_t U = moe_union<T, KS, E>(ix, u);
    {
        volatile uint16_t* lgp = reinterpret_cast<volatile uint16_t*>(cl.get_write_ptr()) + (E / 32) * 1024;
        for (uint32_t r = 0; r < T; ++r) {
            sw[r] = moe_sigmoid_bf16(lgp[moe_tile_off(r, E % 32)]);
        }
        u[U++] = E;
    }
#else
    const uint32_t U = moe_union<T, KS, E>(ix, u);
#endif
    cr.reserve_back(1);
    volatile uint16_t* rp = reinterpret_cast<volatile uint16_t*>(cr.get_write_ptr());
    rp[0] = U;
    for (uint32_t i = 0; i < U; ++i) {
        rp[1 + i] = u[i];
    }
    if (role == 1) {
        noc_async_write(cr.get_write_ptr(), sR.get_noc_addr(0), 2048);  // reserved page: explicit source address
        noc_async_write_barrier();
    }
    cr.push_back(1);
    const uint32_t mine = moe_bl::gu_units<NB, NJ, M>(u, U, b, m, [](uint32_t, uint32_t, uint32_t) {});
    cm.reserve_back(1);
    reinterpret_cast<volatile uint32_t*>(cm.get_write_ptr())[0] = mine;
    cm.push_back(1);
    noc.async_read_barrier();  // x, zeroed weight tiles
    cx.push_back(Kt);
    if (mine == 0) {
        return;
    }
    moe_bl::Ring<BLK, NBUF, MAXF> ring(cw, WB);
    moe_bl::gu_units<NB, NJ, M>(u, U, b, m, [&](uint32_t s, uint32_t j, uint32_t e) {
        const uint32_t addr = wbase + (e * NJ + j) / NB * UT * WB;
        for (uint32_t g = 0; g < UT / BLK; ++g) {
#if MOEBL_NOREAD
            ring.issue(b, 0xFFFFFFFF);
#else
            ring.issue(b, addr + g * BLK * WB);
#endif
        }
        // routing weight tile of this unit (rows < T; the rest stays zero)
        cs.reserve_back(1);
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(cs.get_write_ptr());
        for (uint32_t r = 0; r < T; ++r) {
            uint32_t v = 0;
            for (uint32_t i = 0; i < KS; ++i) {
                if (ix[r * KS + i] == e) {
                    v = wv[r * KS + i];
                }
            }
#if SHARED_IN
            if (e == E) {
                v = sw[r];
            }
#endif
            v |= v << 16;
            // face 0 / 1 (rows < 16) or 2 / 3: 16 bf16 = 8 words per face row
            const uint32_t f = (r < 16 ? 0 : 256) + (r % 16) * 8;
            for (uint32_t c = 0; c < 8; ++c) {
                p[f + c] = v;
                p[f + 128 + c] = v;
            }
        }
        cs.push_back(1);
    });
    ring.flush();
}
