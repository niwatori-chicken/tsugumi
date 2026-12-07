// Fused GDN (post-conv) — reader. One value head h per loop iteration.
//   X  : conv output  [1,1,32,qkv_dim] bf16 tiles; q/k of key head kh=h/rep at kh*4+j / KOFF+kh*4+j, v at VOFF+h*4+j
//   Y  : in-proj output [1,1,32,Np] bf16; z of head h at ZOFF+h*4+j
//   GE : [1,1,32,2*NV] fp32; col h = exp(g) of head h (row = token)
//   BE : [1,1,32,2*NV] fp32; col NV+h = beta of head h
//   C  : constants fp32 tiles: 0 ones, 1 ones/128, 2 eps, 3..6 norm weight rows, 7.. E_t (T tiles)
//   S  : state snapshots [1,slots*NV,128,128] fp32 (slot-major); lane u reads slot IDX[u]
//   IDX: uint32 row-major tensor, element u = slot to read lane u's state from
// Lanes (batched decode): the T rows are T/SEG independent sequences of SEG rows each (lane u = rows u*SEG..);
// each lane starts from its own state. SEG == T: one sequence (the original kernel).
// Lane groups: a core serves the TG rows r0 .. r0+TG-1 (whole lanes; several cores per head split the lanes).
// Column split (VS > 1 cores per head): this core reads the state tiles (i, j0 + j) and v / z tiles j0 + j, j < NJ
// = 4 / VS, and after its head the partner core's partial norm sum (written into c_PR by the partner's writer,
// semaphore 0 counts the arrivals).
// CT: 0 T, 1 HPC, 2 rep, 3 KOFF, 4 VOFF, 5 ZOFF, 6 NV, 7 NC (const tiles), 8 SEG, 9 TG, 10 VS, then accessors X, Y,
//     GE, BE, C, S, IDX
// RT: 0..6 addrs X, Y, GE, BE, C, S, IDX; 7 first head; 8 r0 (first row of the core's lanes); 9 j0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_SIN = 19, c_Q = 2, c_K = 3, c_V = 5, c_B = 6, c_G = 7, c_C = 8, c_Z = 12, c_SCR = 20, c_PR = 22;

// the NJ column tiles j0.. of a head's 4x4 state tiles (page base + i * 4 + j0 + j -> CB tile i * NJ + j)
template <uint32_t NJ, typename Acc>
FORCE_INLINE void read_state(Noc& noc, const Acc& acc, uint32_t base, uint32_t j0) {
    CircularBuffer cb(c_SIN);
    const uint32_t tsz = get_tile_size(c_SIN);
    cb.reserve_back(4 * NJ);
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < NJ; ++j) {
            noc.async_read(acc, cb, tsz, {.page_id = base + i * 4 + j0 + j}, {.offset_bytes = (i * NJ + j) * tsz});
        }
    }
    noc.async_read_barrier();
    cb.push_back(4 * NJ);
}

template <typename Acc>
FORCE_INLINE void read_tiles(Noc& noc, const Acc& acc, uint32_t cb_id, uint32_t first, uint32_t n) {
    CircularBuffer cb(cb_id);
    const uint32_t tsz = get_tile_size(cb_id);
    cb.reserve_back(n);
    for (uint32_t i = 0; i < n; ++i) {
        noc.async_read(acc, cb, tsz, {.page_id = first + i}, {.offset_bytes = i * tsz});
    }
    noc.async_read_barrier();
    cb.push_back(n);
}

FORCE_INLINE uint32_t elem_off(uint32_t r, uint32_t c) {  // element index inside a 32x32 tile (4 faces)
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t HPC = get_compile_time_arg_val(1);
    constexpr uint32_t REP = get_compile_time_arg_val(2);
    constexpr uint32_t KOFF = get_compile_time_arg_val(3);
    constexpr uint32_t VOFF = get_compile_time_arg_val(4);
    constexpr uint32_t ZOFF = get_compile_time_arg_val(5);
    constexpr uint32_t NV = get_compile_time_arg_val(6);
    constexpr uint32_t NC = get_compile_time_arg_val(7);
    constexpr uint32_t SEG = get_compile_time_arg_val(8);
    constexpr uint32_t TG = get_compile_time_arg_val(9);
    constexpr uint32_t VS = get_compile_time_arg_val(10);
    constexpr uint32_t NJ = 4 / VS;
    constexpr uint32_t NU = TG / SEG;  // lanes of this core
    constexpr auto aX = TensorAccessorArgs<11>();
    constexpr auto aY = TensorAccessorArgs<aX.next_compile_time_args_offset()>();
    constexpr auto aGB = TensorAccessorArgs<aY.next_compile_time_args_offset()>();
    constexpr auto aBE = TensorAccessorArgs<aGB.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aBE.next_compile_time_args_offset()>();
    constexpr auto aS = TensorAccessorArgs<aC.next_compile_time_args_offset()>();
    constexpr auto aI = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    const auto sX = TensorAccessor(aX, get_arg_val<uint32_t>(0));
    const auto sY = TensorAccessor(aY, get_arg_val<uint32_t>(1));
    const auto sGB = TensorAccessor(aGB, get_arg_val<uint32_t>(2));
    const auto sBE = TensorAccessor(aBE, get_arg_val<uint32_t>(3));
    const auto sC = TensorAccessor(aC, get_arg_val<uint32_t>(4));
    const auto sS = TensorAccessor(aS, get_arg_val<uint32_t>(5));
    const auto sI = TensorAccessor(aI, get_arg_val<uint32_t>(6));
    const uint32_t h0 = get_arg_val<uint32_t>(7);
    const uint32_t r0 = get_arg_val<uint32_t>(8);
    const uint32_t j0 = get_arg_val<uint32_t>(9);
    const uint32_t u0 = r0 / SEG;

    Noc noc;
    CircularBuffer scr(c_SCR);
    scr.reserve_back(2);  // private scratch, never pushed
    const uint32_t scr_addr = scr.get_write_ptr();
    const uint32_t tsz32 = get_tile_size(c_SCR);
    // constants, and only this core's row selectors E_t (t = r0 .. r0+TG-1): every core reads them from the
    // same DRAM pages, so reading all T of them on 96 cores costs more than the recurrence it saves. All the
    // reads go out before one barrier (each barrier is a DRAM round trip)
    CircularBuffer cc(c_C);
    const uint32_t csz = get_tile_size(c_C);
    cc.reserve_back(NC - T + TG);
    for (uint32_t i = 0; i < NC - T; ++i) {
        noc.async_read(sC, cc, csz, {.page_id = i}, {.offset_bytes = i * csz});
    }
    for (uint32_t i = 0; i < TG; ++i) {
        noc.async_read(sC, cc, csz, {.page_id = NC - T + r0 + i}, {.offset_bytes = (NC - T + i) * csz});
    }
    // slot index (state after the last committed token of the previous step)
    noc.async_read(sI, scr, 64, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    cc.push_back(NC - T + TG);
    uint32_t slots[NU];
    for (uint32_t u = 0; u < NU; ++u) {
        slots[u] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr)[u0 + u];
    }

    CircularBuffer ck(c_K), cq(c_Q), cv(c_V), cz(c_Z), cs(c_SIN);
    const uint32_t bsz = get_tile_size(c_K), ssz = get_tile_size(c_SIN);
    for (uint32_t hh = 0; hh < HPC; ++hh) {
        const uint32_t h = h0 + hh;
        const uint32_t kh = h / REP;
        // 1. k and q (the compute starts with their norms)
        ck.reserve_back(4);
        cq.reserve_back(4);
        for (uint32_t j = 0; j < 4; ++j) {
            noc.async_read(sX, ck, bsz, {.page_id = KOFF + kh * 4 + j}, {.offset_bytes = j * bsz});
            noc.async_read(sX, cq, bsz, {.page_id = kh * 4 + j}, {.offset_bytes = j * bsz});
        }
        noc.async_read_barrier();
        ck.push_back(4);
        cq.push_back(4);
        // 2. v, the state, z, and the gate / beta scalars
        cv.reserve_back(NJ);
        cz.reserve_back(NJ);
        cs.reserve_back(4 * NJ);
        for (uint32_t j = 0; j < NJ; ++j) {
            noc.async_read(sX, cv, bsz, {.page_id = VOFF + h * 4 + j0 + j}, {.offset_bytes = j * bsz});
            noc.async_read(sY, cz, bsz, {.page_id = ZOFF + h * 4 + j0 + j}, {.offset_bytes = j * bsz});
        }
        const uint32_t sbase = (slots[0] * NV + h) * 16;
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t j = 0; j < NJ; ++j) {
                noc.async_read(sS, cs, ssz, {.page_id = sbase + i * 4 + j0 + j}, {.offset_bytes = (i * NJ + j) * ssz});
            }
        }
        const uint32_t gtile = h / 32, btile = (NV + h) / 32;
        noc.async_read(sGB, scr, tsz32, {.page_id = gtile}, {.offset_bytes = 0});
        noc.async_read(sBE, scr, tsz32, {.page_id = btile}, {.offset_bytes = tsz32});
        noc.async_read_barrier();
        cv.push_back(NJ);
        cs.push_back(4 * NJ);

        // exp(g) and beta scalars -> G_t tiles (full) and B tile (row t)
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
        {
            CircularBuffer cg(c_G);
            cg.reserve_back(TG);
            volatile tt_l1_ptr uint32_t* gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cg.get_write_ptr());
            for (uint32_t t = 0; t < TG; ++t) {
                const uint32_t v = sp[elem_off(r0 + t, h % 32)];
                for (uint32_t e = 0; e < 1024; ++e) {
                    gp[t * 1024 + e] = v;
                }
            }
            cg.push_back(TG);
        }
        {
            CircularBuffer cb(c_B);
            cb.reserve_back(1);
            volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
            for (uint32_t e = 0; e < 1024; ++e) {
                bp[e] = 0;
            }
            for (uint32_t t = r0; t < r0 + TG; ++t) {
                const uint32_t vv = sp[1024 + elem_off(t, (NV + h) % 32)];  // second scratch tile
                for (uint32_t c = 0; c < 32; ++c) {
                    bp[elem_off(t, c)] = vv;
                }
            }
            cb.push_back(1);
        }
        cz.push_back(NJ);
        // the other lanes' states: c_SIN holds one state; compute frees it after the lane's first token
        for (uint32_t u = 1; u < NU; ++u) {
            read_state<NJ>(noc, sS, (slots[u] * NV + h) * 16, j0);
        }
        if constexpr (VS > 1) {  // the partner's partial norm sum lands in c_PR
            CircularBuffer cr(c_PR);
            cr.reserve_back(1);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), hh + 1);
            cr.push_back(1);
        }
    }
}
