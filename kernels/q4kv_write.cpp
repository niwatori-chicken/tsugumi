// Qwen4 row-major caches (doc/14, QSA) — write rows of T sources (bf16 tiles) into a paged row-major cache:
// the FP8 KV cache (rounded to e4m3) or the indexer's bf16 caches (raw keys per token, compressed keys per block).
// Run twice per program: as the reader (KIND 0) and as the writer (KIND 1), each with its own CBs and tensors
// (e.g. K and V); a program may also run KIND 0 only.
//   SRC   : bf16 TILE. LAYOUT 0 (decode KV): [1, T, NKV, HD], tile row t = row t, row g = head g;
//           LAYOUT 1: [1, NKV, TT*32, HD] (TT = ceil(T / 32)), tile row g*TT + t/32, row t%32 (rows t < T)
//   POS   : int32 row-major. Position of row t: POSMODE 0: POS[t];  1: POS[0] + t;  2: POS[0] / 4 + t (blocks)
//   PT    : int32 row-major [1, nblocks] page table (physical block of positions [k*BS, k*BS + BS))
//   CACHE : row-major, page = RPP rows of one head (ROWB = HD * ELB bytes each):
//           page of (position p, head g) = (PT[p / BS] * NKV + g) * (BS / RPP) + (p % BS) / RPP, row p % RPP
// ELB 1: FP8 e4m3 (round to nearest even, clamped to +-448; below 2^-6 to 0 or 2^-6: the unpacker reads e4m3
// subnormals as zero);  ELB 2: bf16 as is. Tile rows are dealt round robin: core i takes i, i + NC, ...
// CT: 0 KIND, 1 LAYOUT, 2 POSMODE, 3 T, 4 NKV, 5 HDT, 6 BS, 7 POSB, 8 PTB, 9 RPP, 10 ELB,
//     then accessors SRC, POS, PT, CACHE
// RT: 0..3 addresses SRC, POS, PT, CACHE; 4 core index i, 5 NC
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

FORCE_INLINE uint32_t to_e4m3(uint32_t b) {
    const uint32_t s = (b >> 8) & 0x80;
    const uint32_t e = (b >> 7) & 0xff;
    if (e >= 121) {  // |v| >= 2^-6: normal e4m3, exponent e - 120
        uint32_t E = e - 120, mm = (b >> 4) & 7;
        const uint32_t rem = b & 15;
        if (rem > 8 || (rem == 8 && (mm & 1))) {
            if (++mm == 8) {
                mm = 0;
                ++E;
            }
        }
        if (E > 15 || (E == 15 && mm == 7)) return s | 0x7e;  // 448
        return s | (E << 3) | mm;
    }
    return e == 120 ? (s | 0x08) : 0;
}

void kernel_main() {
    constexpr uint32_t KIND = get_compile_time_arg_val(0);
    constexpr uint32_t LAYOUT = get_compile_time_arg_val(1);
    constexpr uint32_t POSMODE = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t NKV = get_compile_time_arg_val(4);
    constexpr uint32_t HDT = get_compile_time_arg_val(5);
    constexpr uint32_t BS = get_compile_time_arg_val(6);
    constexpr uint32_t POSB = get_compile_time_arg_val(7);
    constexpr uint32_t PTB = get_compile_time_arg_val(8);
    constexpr uint32_t RPP = get_compile_time_arg_val(9);
    constexpr uint32_t ELB = get_compile_time_arg_val(10);
    constexpr auto aS = TensorAccessorArgs<11>();
    constexpr auto aP = TensorAccessorArgs<aS.next_compile_time_args_offset()>();
    constexpr auto aT = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aT.next_compile_time_args_offset()>();
    const auto sS = TensorAccessor(aS, get_arg_val<uint32_t>(0));
    const auto sP = TensorAccessor(aP, get_arg_val<uint32_t>(1));
    const auto sT = TensorAccessor(aT, get_arg_val<uint32_t>(2));
    const auto sC = TensorAccessor(aC, get_arg_val<uint32_t>(3));
    const uint32_t ci = get_arg_val<uint32_t>(4);
    const uint32_t NC = get_arg_val<uint32_t>(5);
    constexpr uint32_t HD = HDT * 32;
    constexpr uint32_t ROWB = HD * ELB;
    constexpr uint32_t TT = (T + 31) / 32;
    constexpr uint32_t NR = LAYOUT == 0 ? T : NKV * TT;  // source tile rows
    constexpr uint32_t cb0 = KIND * 4;                  // CBs: tiles, POS, PT, row buffer
    if (ci >= NR) return;

    Noc noc;
    CircularBuffer ctl(cb0), cpos(cb0 + 1), cpt(cb0 + 2), crow(cb0 + 3);
    cpos.reserve_back(1);
    cpt.reserve_back(1);
    noc.async_read(sP, cpos, POSB, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(sT, cpt, PTB, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    volatile tt_l1_ptr int32_t* POS = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpos.get_write_ptr());
    volatile tt_l1_ptr int32_t* PT = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpt.get_write_ptr());
    ctl.reserve_back(HDT);
    crow.reserve_back(1);
    const uint32_t tbase = ctl.get_write_ptr(), rbase = crow.get_write_ptr();

    for (uint32_t R = ci; R < NR; R += NC) {
        for (uint32_t d = 0; d < HDT; ++d) {
            noc.async_read(sS, ctl, 2048, {.page_id = R * HDT + d}, {.offset_bytes = d * 2048});
        }
        noc.async_read_barrier();
        noc.async_write_barrier();  // the row buffer is reused
        uint32_t nrow;
        if constexpr (LAYOUT == 0) {
            nrow = NKV;
        } else {
            const uint32_t t0 = (R % TT) * 32;
            nrow = T - t0 < 32 ? T - t0 : 32;
        }
        for (uint32_t i = 0; i < nrow; ++i) {
            uint32_t t, g;
            if constexpr (LAYOUT == 0) {
                t = R;
                g = i;
            } else {
                g = R / TT;
                t = (R % TT) * 32 + i;
            }
            uint32_t p;
            if constexpr (POSMODE == 0) {
                p = (uint32_t)POS[t];
            } else if constexpr (POSMODE == 1) {
                p = (uint32_t)POS[0] + t;
            } else {
                p = (uint32_t)POS[0] / 4 + t;
            }
            const uint32_t obase = rbase + i * ROWB;
            for (uint32_t d = 0; d < HDT; ++d) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t soff = tbase + d * 2048 + (((i >> 4) * 2 + f) * 256 + (i & 15) * 16) * 2;
                    if constexpr (ELB == 1) {
                        volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(soff);
                        volatile tt_l1_ptr uint8_t* o =
                            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(obase) + d * 32 + f * 16;
                        for (uint32_t c = 0; c < 16; ++c) o[c] = (uint8_t)to_e4m3(src[c]);
                    } else {
                        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(soff);
                        volatile tt_l1_ptr uint32_t* o =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(obase + (d * 32 + f * 16) * 2);
                        for (uint32_t c = 0; c < 8; ++c) o[c] = src[c];
                    }
                }
            }
            const uint32_t page = ((uint32_t)PT[p / BS] * NKV + g) * (BS / RPP) + (p % BS) / RPP;
            noc.async_write(crow, sC, ROWB, {.offset_bytes = i * ROWB}, {.page_id = page, .offset_bytes = (p % RPP) * ROWB});
        }
    }
    noc.async_write_barrier();
}
