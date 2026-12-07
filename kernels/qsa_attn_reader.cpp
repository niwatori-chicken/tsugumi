// Qwen4 attention over the row-major FP8 KV cache (doc/14, QSA "method D") — reader. Based on gqa_attn_reader.cpp.
// A unit (g, s, qt): kv head g, split s, query tile qt (QMODE 1). A core runs NU units.
// Q rows of the group are folded: row r = h' * T + t (QMODE 0) or tile r = head h' of the group (QMODE 1).
//   Q   : pre-scaled by 1/sqrt(HD).  QMODE 0: [1, T, NH(pad 32), HD] bf16 TILE (page t*HDT + d), gathered here;
//         QMODE 1: [1, NH, T, HD] (page (h * TT + qt) * HDT + d, TT = T / 32), query tile qt = tokens qt*32..
//         QMODE 2 (prefill, 4 queries per unit, GH = 8): Q as QMODE 1; the unit qt = tokens 4qt..4qt+3, one row
//         tile: row r = h' * 4 + t, read as 128 B face-row runs (4 rows of a face)
//   SC  : bf16 tile, ones in row 0 of each face (reduce scaler);  CF : 2 fp32 tiles (-1e30, 0)
//   Kc/Vc : uint8 row-major FP8 e4m3 caches, page = 4 tokens (one block) x HD of one kv head (q4kv_write.cpp):
//           page of (block b, g) = (PT[4b / BS] * NKV + g) * (BS / 4) + (4b % BS) / 4
//   PT  : int32 row-major [1, nblocks] page table;  POS : int32 [T] (POS[0]: position of row 0, rows consecutive)
//   IDX (SEL 1): uint32 row-major [T, NSEL] (ttnn topk_large_indices): row t = the blocks query t selected,
//         unordered; entries >= nvis(t) = (pos(t) + 1) / 4 (not yet complete) are ignored.
// Keys go to compute in chunks of C = CT*32 (CT*8 blocks) as FP8 rows (HDT CB pages of 1024 B per 32 keys) in
// c_KR / c_VR, compute tilizes them.
//   SEL 0 (dense, causal): chunk c = positions [c*C, c*C + C); N = P0 + T (QMODE 0) / P0 + qt*32 + 32 (QMODE 1),
//         split s takes chunks [s*nch/S, (s+1)*nch/S); mask tiles only where the chunk reaches past the first row.
//   SEL 1: the union of the unit's queries' selected blocks and their tail blocks (block nvis(t), when it holds
//         tokens <= pos(t)), ascending, 8 per 32 keys; split s takes union chunks [s*nch/S, (s+1)*nch/S).
//         Membership: MB bytes per block (bit q = query q of the unit), built in windows of MEMB bytes; the
//         union's blocks of a window in first-appearance order in LST (c_LST: min(W, Q*NSEL + Q) entries).
//         Every chunk is masked: key p of block b for query t if bit t of b and p <= pos(t).
// Mask tiles: QMODE 1: CT tiles shared by the RT head tiles (rows = queries); QMODE 0: RT * CT.
//   CNT (CNTW 1, SEL decode): per kv head g a uint32 [8] tensor; split 0 writes nch - T (mod 2^32) there, so that
//         the GQA combine (given it as POS, C = 1) reads only the min(S, nch) non-empty splits.
// CT: 0 T, 1 RT, 2 CT, 3 S, 4 BS, 5 NKV, 6 POSB, 7 GH, 8 HDT, 9 QMODE, 10 PTB, 11 SEL, 12 MB, 13 MEMB, 14 NSEL,
//     15 CNTW, 16 PTW, then accessors Q, Kc, Vc, POS, SC, CF, PT, IDX, CNT
//   PTW: bytes of the page table held in L1 (PTB: all of it). Less (prefill at long max_seq, where the CBs are near
//         the L1 limit): an aligned window of PTW / 4 entries, re-read when a block falls outside it (the dense path
//         walks the blocks in order; SEL walks one membership window at a time, inside one page-table window)
// RT: 0..7 addrs, 8 R0 (QMODE 0: first Q row), 9 NU, then per unit: g, s, qt; then (CNTW) the CNT address per g
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#ifndef QSA_DBG
#define QSA_DBG 0  // debug (prefill timing): 1 no mask building (SEL), 2 no K / V reads (SEL)
#endif

constexpr uint32_t c_Q = 0, c_MASK = 3, c_SC = 4, c_INFO = 5, c_CONST = 19, c_SCR = 20, c_PT = 21, c_KR = 22,
                   c_VR = 23, c_IDX = 24, c_MEMB = 25, c_LST = 26;
constexpr uint16_t NEG = 0xC6EA;  // bf16 -29952: masked logit

FORCE_INLINE uint32_t face_row(uint32_t r, uint32_t c) {  // element offset of (r, c), c % 16 == 0
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16;
}

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t RT = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t S = get_compile_time_arg_val(3);
    constexpr uint32_t BS = get_compile_time_arg_val(4);
    constexpr uint32_t NKV = get_compile_time_arg_val(5);
    constexpr uint32_t POSB = get_compile_time_arg_val(6);
    constexpr uint32_t GH = get_compile_time_arg_val(7);
    constexpr uint32_t HDT = get_compile_time_arg_val(8);
    constexpr uint32_t QMODE = get_compile_time_arg_val(9);
    constexpr uint32_t PTB = get_compile_time_arg_val(10);
    constexpr uint32_t SEL = get_compile_time_arg_val(11);
    constexpr uint32_t MB = get_compile_time_arg_val(12);
    constexpr uint32_t MEMB = get_compile_time_arg_val(13);
    constexpr uint32_t NSEL = get_compile_time_arg_val(14);
    constexpr uint32_t CNTW = get_compile_time_arg_val(15);
    constexpr uint32_t PTW = get_compile_time_arg_val(16);
    constexpr auto aQ = TensorAccessorArgs<17>();
    constexpr auto aK = TensorAccessorArgs<aQ.next_compile_time_args_offset()>();
    constexpr auto aV = TensorAccessorArgs<aK.next_compile_time_args_offset()>();
    constexpr auto aP = TensorAccessorArgs<aV.next_compile_time_args_offset()>();
    constexpr auto aSC = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aCF = TensorAccessorArgs<aSC.next_compile_time_args_offset()>();
    constexpr auto aPT = TensorAccessorArgs<aCF.next_compile_time_args_offset()>();
    constexpr auto aIX = TensorAccessorArgs<aPT.next_compile_time_args_offset()>();
    constexpr auto aCN = TensorAccessorArgs<aIX.next_compile_time_args_offset()>();
    const auto sQ = TensorAccessor(aQ, get_arg_val<uint32_t>(0));
    const auto sK = TensorAccessor(aK, get_arg_val<uint32_t>(1));
    const auto sV = TensorAccessor(aV, get_arg_val<uint32_t>(2));
    const auto sP = TensorAccessor(aP, get_arg_val<uint32_t>(3));
    const auto sSC = TensorAccessor(aSC, get_arg_val<uint32_t>(4));
    const auto sCF = TensorAccessor(aCF, get_arg_val<uint32_t>(5));
    const auto sPT = TensorAccessor(aPT, get_arg_val<uint32_t>(6));
    const auto sIX = TensorAccessor(aIX, get_arg_val<uint32_t>(7));
    const uint32_t R0 = get_arg_val<uint32_t>(8);
    const uint32_t NU = get_arg_val<uint32_t>(9);

    constexpr uint32_t TB = 2048;  // bf16 tile bytes
    constexpr uint32_t HD = HDT * 32;
    constexpr uint32_t KVB = 4 * HD;  // one cache page: 4 tokens
    constexpr uint32_t C = CT * 32;
    constexpr uint32_t SPC = CT * 8;  // blocks per chunk
    constexpr uint32_t TT = T / 32;
    constexpr uint32_t MT = QMODE == 0 ? RT * CT : CT;  // mask tiles per chunk
    constexpr uint32_t Q = QMODE == 1 ? 32 : (QMODE == 2 ? 4 : T);  // queries per unit
    static_assert(QMODE != 2 || (RT == 1 && GH == 8), "QMODE 2: one row tile of 4 queries x 8 heads");
    constexpr uint32_t W = MEMB / MB;                   // blocks per membership window
    Noc noc;

    CircularBuffer scr(c_SCR), sc(c_SC), cst(c_CONST), cq(c_Q), info(c_INFO), cpt(c_PT);
    scr.reserve_back(HDT);
    const uint32_t sbase = scr.get_write_ptr();
    noc.async_read(sP, scr, POSB, {.page_id = 0}, {.offset_bytes = 0});
    sc.reserve_back(1);
    noc.async_read(sSC, sc, TB, {.page_id = 0}, {.offset_bytes = 0});
    cst.reserve_back(1);
    noc.async_read(sCF, cst, 4096, {.page_id = 0}, {.offset_bytes = 0});
    cpt.reserve_back(1);
    noc.async_read(sPT, cpt, PTW, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    const uint32_t P0 = (uint32_t)(reinterpret_cast<volatile tt_l1_ptr int32_t*>(sbase)[0]);
    volatile tt_l1_ptr int32_t* PT = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cpt.get_write_ptr());
    sc.push_back(1);
    cst.push_back(1);
    CircularBuffer ckr(c_KR), cvr(c_VR), cm(c_MASK), cix(c_IDX), cmb(c_MEMB);
    volatile tt_l1_ptr uint32_t* IX = nullptr;
    volatile tt_l1_ptr uint8_t* MBR = nullptr;
    CircularBuffer clst(c_LST);
    volatile tt_l1_ptr uint32_t* LST = nullptr;
    if constexpr (SEL) {
        cix.reserve_back(1);
        cmb.reserve_back(1);
        clst.reserve_back(1);
        IX = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cix.get_write_ptr());
        MBR = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(cmb.get_write_ptr());
        LST = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(clst.get_write_ptr());
        volatile tt_l1_ptr uint32_t* mz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MBR);
        for (uint32_t i = 0; i < MEMB / 4; ++i) mz[i] = 0;
    }
    uint32_t pt_lo = 0;  // first page-table entry in the L1 window
    auto page_of = [&](uint32_t b, uint32_t g) -> uint32_t {
        const uint32_t p = b * 4;
        const uint32_t e = p / BS;
        if constexpr (PTW < PTB) {
            constexpr uint32_t PTE = PTW / 4;
            if (e - pt_lo >= PTE) {  // unsigned: also e < pt_lo
                pt_lo = e / PTE * PTE;
                const uint32_t n = PTB - pt_lo * 4 < PTW ? PTB - pt_lo * 4 : PTW;
                noc.async_read(sPT, cpt, n, {.page_id = 0, .offset_bytes = pt_lo * 4}, {.offset_bytes = 0});
                noc.async_read_barrier();
            }
        }
        return ((uint32_t)PT[e - pt_lo] * NKV + g) * (BS / 4) + (p % BS) / 4;
    };
    // query of a mask row: QMODE 1: row rr of every head tile; QMODE 0: row r = h' * T + t (r >= GH*T: none)
    auto row_query = [&](uint32_t rt, uint32_t rr) -> int32_t {
        if constexpr (QMODE == 1) {
            return (int32_t)rr;
        } else if constexpr (QMODE == 2) {
            return (int32_t)(rr & 3);
        } else {
            const uint32_t r = rt * 32 + rr;
            return r < GH * T ? (int32_t)(r % T) : -1;
        }
    };

    for (uint32_t u = 0; u < NU; ++u) {
        const uint32_t g = get_arg_val<uint32_t>(10 + 3 * u);
        const uint32_t s = get_arg_val<uint32_t>(11 + 3 * u);
        const uint32_t qt = get_arg_val<uint32_t>(12 + 3 * u);
        const uint32_t q0 = QMODE == 1 ? qt * 32 : (QMODE == 2 ? qt * 4 : 0);  // first query (IDX row / position) of the unit
        const uint32_t Pq = P0 + q0;                    // position of the unit's first query
        uint32_t c0, c1;
        // ---- SEL: the union of the queries' blocks ----
        // Per window of W blocks: walk the selection lists, set the query bits in MBR (all zero between uses) and
        // append each block seen for the first time to LST (first-appearance order: the same on every split);
        // afterwards clear only those entries. Work ~ Q * NSEL per window, independent of the context length.
        uint32_t nb_hi = 0, nwin = 0, built = ~0u, nl = 0;
        auto mset = [&](uint32_t i, uint32_t bit) -> bool {  // returns true if the entry was empty
            if constexpr (MB == 1) {
                const uint8_t v = MBR[i];
                MBR[i] = v | (uint8_t)bit;
                return v == 0;
            } else {
                volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MBR);
                const uint32_t v = mw[i];
                mw[i] = v | bit;
                return v == 0;
            }
        };
        auto clear = [&]() {
            for (uint32_t k = 0; k < nl; ++k) {
                if constexpr (MB == 1) {
                    MBR[LST[k]] = 0;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MBR)[LST[k]] = 0;
                }
            }
            nl = 0;
            built = ~0u;
        };
        auto build = [&](uint32_t w) {  // union of window w -> MBR bits, LST[0..nl)
            if (built == w) return;
            clear();
            built = w;
            const uint32_t base = w * W;
            const uint32_t n = (nb_hi - base) < W ? nb_hi - base : W;
            for (uint32_t q = 0; q < Q; ++q) {
                const uint32_t pos = Pq + q, nvis = (pos + 1) / 4;
                const uint32_t bit = 1u << q;
                volatile tt_l1_ptr uint32_t* row = IX + q * NSEL;
                for (uint32_t j = 0; j < NSEL; ++j) {
                    const uint32_t b = row[j];
                    if (b < nvis && b - base < n) {
                        if (mset(b - base, bit)) LST[nl++] = b - base;
                    }
                }
                if (nvis * 4 <= pos && nvis - base < n) {  // tail: the incomplete block holding tokens <= pos
                    if (mset(nvis - base, bit)) LST[nl++] = nvis - base;
                }
            }
        };
        auto memb = [&](uint32_t i) -> uint32_t {
            if constexpr (MB == 1) {
                return MBR[i];
            } else {
                return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MBR)[i];
            }
        };
        if constexpr (SEL) {
            for (uint32_t q = 0; q < Q; ++q) {
                noc.async_read(sIX, cix, NSEL * 4, {.page_id = q0 + q}, {.offset_bytes = q * NSEL * 4});
            }
            noc.async_read_barrier();
            nb_hi = (Pq + Q) / 4 + 1;  // blocks [0, nb_hi) hold every visible / tail block
            nwin = (nb_hi + W - 1) / W;
            uint32_t U = 0;
            for (uint32_t w = 0; w < nwin; ++w) {
                build(w);
                U += nl;
            }
            const uint32_t nch = (U + SPC - 1) / SPC;
            if constexpr (CNTW) {
                if (s == 0) {
                    const auto sCN = TensorAccessor(aCN, get_arg_val<uint32_t>(10 + 3 * NU + g));
                    volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sbase);
                    for (uint32_t i = 0; i < 8; ++i) cw[i] = nch - T;
                    noc.async_write(scr, sCN, 32, {.offset_bytes = 0}, {.page_id = 0});
                    noc.async_write_barrier();
                }
            }
            const uint32_t base_n = nch / S, rem = nch % S;
            c0 = s * base_n + (s < rem ? s : rem);
            c1 = c0 + base_n + (s < rem ? 1 : 0);
        } else {
            const uint32_t N = QMODE == 0 ? P0 + T : Pq + Q;
            const uint32_t nch = (N + C - 1) / C;
            const uint32_t base_n = nch / S, rem = nch % S;
            c0 = s * base_n + (s < rem ? s : rem);
            c1 = c0 + base_n + (s < rem ? 1 : 0);
        }
        info.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
            w[0] = c1 - c0;
            w[1] = c0;
            w[2] = SEL ? 0 : Pq;  // compute masks chunks reaching past w[2] + 1: every chunk in SEL mode
        }
        info.push_back(1);
        const bool active = c1 > c0;  // idle splits skip Q entirely (compute does not wait for it)
        if (active) {
            cq.reserve_back(RT * HDT);
            if constexpr (QMODE == 1) {
                for (uint32_t r = 0; r < RT; ++r) {
                    for (uint32_t d = 0; d < HDT; ++d) {
                        noc.async_read(sQ, cq, TB, {.page_id = ((g * GH + r) * TT + qt) * HDT + d},
                                       {.offset_bytes = (r * HDT + d) * TB});
                    }
                }
                noc.async_read_barrier();
            } else if constexpr (QMODE == 2) {
                const uint32_t qbase = cq.get_write_ptr();
                const uint32_t qtile = q0 / 32, so = (q0 & 15) * 32;  // 4 rows of a face: 128 B at row q0 % 16
                const uint32_t sf = ((q0 & 31) >> 4) * 2;
                for (uint32_t h = 0; h < GH; ++h) {
                    for (uint32_t d = 0; d < HDT; ++d) {
                        const uint32_t page = ((g * GH + h) * TT + qtile) * HDT + d;
                        for (uint32_t f = 0; f < 2; ++f) {
                            noc_async_read(sQ.get_noc_addr(page, (sf + f) * 512 + so),
                                           qbase + d * TB + ((h >> 2) * 2 + f) * 512 + (h & 3) * 128, 128);
                        }
                    }
                }
                noc.async_read_barrier();
            } else {
                const uint32_t qbase = cq.get_write_ptr();
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t d = 0; d < HDT; ++d) {
                        noc.async_read(sQ, scr, TB, {.page_id = (R0 + t) * HDT + d}, {.offset_bytes = d * TB});
                    }
                    noc.async_read_barrier();
                    for (uint32_t h = 0; h < GH; ++h) {
                        const uint32_t r = h * T + t;
                        const uint32_t rt = r >> 5, rr = r & 31;
                        const uint32_t srow = g * GH + h;
                        for (uint32_t d = 0; d < HDT; ++d) {
                            for (uint32_t f = 0; f < 2; ++f) {
                                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                    qbase + (rt * HDT + d) * TB + (((rr >> 4) * 2 + f) * 256 + (rr & 15) * 16) * 2);
                                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                    sbase + d * TB + (((srow >> 4) * 2 + f) * 256 + (srow & 15) * 16) * 2);
                                for (uint32_t w = 0; w < 8; ++w) dst[w] = src[w];
                            }
                        }
                    }
                }
            }
            cq.push_back(RT * HDT);
        }
        if (!active) {
            if constexpr (SEL) clear();
            continue;
        }

        if constexpr (SEL) {
            // ---- emit the union chunks [c0, c1) ----
            uint32_t blk[SPC], bm[SPC];
            uint32_t ns = 0, ord = 0;
            auto emit = [&]() {
                ckr.reserve_back(CT * HDT);
                for (uint32_t i = 0; i < ((QSA_DBG & 2) ? 0 : SPC); ++i) {  // empty slots: block blk[0] (masked)
                    noc.async_read(sK, ckr, KVB, {.page_id = page_of(blk[i < ns ? i : 0], g)}, {.offset_bytes = i * KVB});
                }
                noc.async_read_barrier();
                ckr.push_back(CT * HDT);
                cm.reserve_back(MT);
                volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cm.get_write_ptr());
                constexpr uint32_t ALLOW = 0, BLOCK = ((uint32_t)NEG << 16) | NEG;
                if constexpr (QMODE == 2) {
                    // one row tile, row r = h' * 4 + q: rows q, q+4, ..., q+28 are the same. Compute the 4 queries'
                    // rows and store each value pair to its 8 rows (4 per face, top and bottom faces)
                    for (uint32_t j = 0; j < ((QSA_DBG & 1) ? 0 : CT); ++j) {
                        volatile tt_l1_ptr uint32_t* mt = m + j * 512;
                        for (uint32_t q = 0; q < 4; ++q) {
                            const uint32_t pos = Pq + q;
                            for (uint32_t k = 0; k < 8; ++k) {
                                const uint32_t sl = j * 8 + k;
                                uint32_t lo = BLOCK, hi = BLOCK;
                                if (sl < ns && ((bm[sl] >> q) & 1)) {
                                    const uint32_t p = blk[sl] * 4;
                                    lo = (p <= pos ? 0 : NEG) | ((p + 1 <= pos ? 0u : (uint32_t)NEG) << 16);
                                    hi = (p + 2 <= pos ? 0 : NEG) | ((p + 3 <= pos ? 0u : (uint32_t)NEG) << 16);
                                }
                                const uint32_t c = 4 * k;
                                volatile tt_l1_ptr uint32_t* d = mt + (((c >> 4) * 256 + q * 16 + (c & 15)) >> 1);
                                for (uint32_t i = 0; i < 4; ++i) {  // rows q + 4i (32 words apart), +256: rows +16
                                    d[32 * i] = lo;
                                    d[32 * i + 1] = hi;
                                    d[32 * i + 256] = lo;
                                    d[32 * i + 257] = hi;
                                }
                            }
                        }
                    }
                } else
                for (uint32_t rt = 0; rt < ((QSA_DBG & 1) ? 0 : (QMODE == 1 ? 1 : RT)); ++rt) {
                    for (uint32_t rr = 0; rr < 32; ++rr) {
                        const int32_t q = row_query(rt, rr);
                        const uint32_t pos = Pq + (uint32_t)(q < 0 ? 0 : q);
                        for (uint32_t j = 0; j < CT; ++j) {
                            volatile tt_l1_ptr uint32_t* mt = m + (rt * CT + j) * 512;
                            for (uint32_t k = 0; k < 8; ++k) {  // block slot j*8+k: columns 4k..4k+3
                                const uint32_t sl = j * 8 + k;
                                uint32_t lo = BLOCK, hi = BLOCK;  // columns (4k, 4k+1), (4k+2, 4k+3)
                                if (sl < ns && (q < 0 || ((bm[sl] >> q) & 1))) {
                                    const uint32_t p = blk[sl] * 4;
                                    if (q < 0) {
                                        lo = hi = ALLOW;
                                    } else {
                                        const uint32_t a0 = p <= pos, a1 = p + 1 <= pos, a2 = p + 2 <= pos,
                                                       a3 = p + 3 <= pos;
                                        lo = (a0 ? 0 : NEG) | ((a1 ? 0u : (uint32_t)NEG) << 16);
                                        hi = (a2 ? 0 : NEG) | ((a3 ? 0u : (uint32_t)NEG) << 16);
                                    }
                                }
                                const uint32_t c = 4 * k;
                                const uint32_t off = (face_row(rr, c) + (c & 15)) >> 1;  // uint32 index
                                mt[off] = lo;
                                mt[off + 1] = hi;
                            }
                        }
                    }
                }
                cm.push_back(MT);
                cvr.reserve_back(CT * HDT);
                for (uint32_t i = 0; i < ((QSA_DBG & 2) ? 0 : SPC); ++i) {
                    noc.async_read(sV, cvr, KVB, {.page_id = page_of(blk[i < ns ? i : 0], g)}, {.offset_bytes = i * KVB});
                }
                noc.async_read_barrier();
                cvr.push_back(CT * HDT);
                ns = 0;
            };
            const uint32_t u0 = c0 * SPC, u1 = c1 * SPC;
            for (uint32_t w = 0; w < nwin && ord < u1; ++w) {
                build(w);  // (the last window of the counting pass is still built)
                const uint32_t base = w * W;
                if (ord + nl <= u0) {  // the whole window precedes this split's chunks
                    ord += nl;
                    continue;
                }
                for (uint32_t k = 0; k < nl && ord < u1; ++k, ++ord) {
                    if (ord >= u0) {
                        blk[ns] = base + LST[k];
                        bm[ns] = memb(LST[k]);
                        if (++ns == SPC) emit();
                    }
                }
            }
            if (ns) emit();
            clear();
            continue;
        }

        // ---- dense: K/V chunks as FP8 rows (+ causal mask tiles for chunks reaching past Pq) ----
        for (uint32_t c = c0; c < c1; ++c) {
            const uint32_t base = c * C;
            ckr.reserve_back(CT * HDT);
            for (uint32_t b = 0; b < C / 4; ++b) {
                noc.async_read(sK, ckr, KVB, {.page_id = page_of(base / 4 + b, g)}, {.offset_bytes = b * KVB});
            }
            noc.async_read_barrier();
            ckr.push_back(CT * HDT);
            if (base + C > Pq + 1) {
                cm.reserve_back(MT);
                volatile tt_l1_ptr uint16_t* m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
                for (uint32_t rt = 0; rt < (QMODE == 1 ? 1 : RT); ++rt) {
                    for (uint32_t rr = 0; rr < 32; ++rr) {
                        const int32_t q = row_query(rt, rr);
                        const uint32_t lim = q < 0 ? (P0 + T - 1) : Pq + (uint32_t)q;
                        for (uint32_t j = 0; j < CT; ++j) {
                            volatile tt_l1_ptr uint16_t* mt = m + (rt * CT + j) * 1024;
                            const uint32_t kb = base + j * 32;
                            for (uint32_t col = 0; col < 32; ++col) {
                                mt[face_row(rr, col & 16) + (col & 15)] = (kb + col <= lim) ? (uint16_t)0 : NEG;
                            }
                        }
                    }
                }
                cm.push_back(MT);
            }
            cvr.reserve_back(CT * HDT);
            for (uint32_t b = 0; b < C / 4; ++b) {
                noc.async_read(sV, cvr, KVB, {.page_id = page_of(base / 4 + b, g)}, {.offset_bytes = b * KVB});
            }
            noc.async_read_barrier();
            cvr.push_back(CT * HDT);
        }
    }
}
