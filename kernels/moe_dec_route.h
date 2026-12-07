// MoE decode (T-row trace) helpers shared by kernels/moe_dec_*.cpp: the routing (top-k expert ids and weights of
// the first T rows) is computed from the router logits tile (moe_route) and the experts in use are listed in ascending order, the same list on
// every core and kernel, so the work can be split without any host round trip.
#pragma once
#include <stdint.h>

// element (r, c) of a 32x32 tile (four 16x16 faces, row-major inside a face)
inline uint32_t moe_tile_off(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15) << 4) + (c & 15);
}

// ix: the top-k ids of rows < T, flat (row t: ix[t*KS ..]). Writes the distinct experts, ascending, to u; returns
// how many.
template <uint32_t T, uint32_t KS, uint32_t E>
inline uint32_t moe_union(const uint16_t* ix, uint16_t* u) {
    uint32_t bits[(E + 31) / 32];
    for (uint32_t i = 0; i < (E + 31) / 32; ++i) {
        bits[i] = 0;
    }
    for (uint32_t i = 0; i < T * KS; ++i) {
        const uint32_t e = ix[i];
        if (e < E) {
            bits[e >> 5] |= 1u << (e & 31);
        }
    }
    uint32_t n = 0;
    for (uint32_t w = 0; w < (E + 31) / 32; ++w) {
        uint32_t b = bits[w];
        while (b) {
            const uint32_t i = __builtin_ctz(b);
            u[n++] = (w << 5) + i;
            b &= b - 1;
        }
    }
    return n;
}

// ---- top-k + softmax of the router logits on the RISC-V (rv32im: no FPU, so fixed point) ----

// sortable key of a bf16 value (larger value -> larger key)
inline uint32_t moe_key(uint16_t b) { return (b & 0x8000) ? (uint32_t)(~b & 0xFFFF) : (uint32_t)(b | 0x8000); }

// bf16 -> Q16 fixed point (|x| clamped to 2^14)
inline int32_t moe_q16(uint16_t b) {
    const int32_t e = (b >> 7) & 0xFF;
    if (e == 0) {
        return 0;
    }
    const int32_t m = (b & 0x7F) | 0x80;
    const int32_t s = e - 118;  // value = m * 2^(e-134) -> Q16: m * 2^(e-118)
    const int32_t v = s >= 22 ? (1 << 30) : s >= 0 ? (m << s) : s > -9 ? (m >> -s) : 0;
    return (b & 0x8000) ? -v : v;
}

// exp(d) for d <= 0 (Q16) -> Q30
inline uint32_t moe_exp_q30(int32_t d) {
    const int64_t y = ((int64_t)d * 94548) >> 16;  // d * log2(e), Q16, floor
    const int32_t n = (int32_t)(y >> 16);  // integer part (<= 0)
    if (n < -31) {
        return 0;
    }
    const uint32_t f = (uint32_t)(y & 0xFFFF);  // fraction in [0, 1), Q16
    // 2^f = sum_k (ln2 f)^k / k!  (Q30 coefficients, Horner; error < 2e-6; p < 2^31: 32x32 -> 64-bit products)
    uint32_t p = 16377;
    p = 165394 + (uint32_t)(((uint64_t)p * f) >> 16);
    p = 1431680 + (uint32_t)(((uint64_t)p * f) >> 16);
    p = 10327387 + (uint32_t)(((uint64_t)p * f) >> 16);
    p = 59597083 + (uint32_t)(((uint64_t)p * f) >> 16);
    p = 257941248 + (uint32_t)(((uint64_t)p * f) >> 16);
    p = 744261118 + (uint32_t)(((uint64_t)p * f) >> 16);
    p = 1073741824 + (uint32_t)(((uint64_t)p * f) >> 16);
    return p >> -n;
}

// floor(2^60 / b) for 2^30 <= b < 2^34 (long division, no 64-bit divide): the reciprocal of a softmax sum, Q30
inline uint32_t moe_recip_q30(uint64_t b) {
    uint64_t a = 1ull << 30;
    uint32_t q = 0;
    for (uint32_t i = 0; i <= 30; ++i) {
        q <<= 1;
        if (a >= b) {
            a -= b;
            q |= 1;
        }
        a <<= 1;
    }
    return q;
}

// Q30 (<= 1.0) -> bf16 (round half up)
inline uint16_t moe_q30_bf16(uint32_t w) {
    if (w == 0) {
        return 0;
    }
    const int32_t msb = 31 - __builtin_clz(w);
    int32_t ex = 127 + msb - 30;
    uint32_t m;
    if (msb >= 8) {
        m = (w >> (msb - 7)) + ((w >> (msb - 8)) & 1);
        if (m == 256) {
            m = 128;
            ++ex;
        }
    } else {
        m = w << (7 - msb);
    }
    return (uint16_t)((ex << 7) | (m & 0x7F));
}

// sigmoid of a bf16 logit -> bf16 (fixed point: 1 / (1 + e^-|x|), mirrored for x < 0)
inline uint16_t moe_sigmoid_bf16(uint16_t b) {
    const int32_t x = moe_q16(b);
    const uint32_t e = moe_exp_q30(x < 0 ? x : -x);  // e^-|x|, Q30
    const uint32_t inv = moe_recip_q30((1ull << 30) + e);  // 1 / (1 + e^-|x|), Q30
    return moe_q30_bf16(x >= 0 ? inv : (uint32_t)(((uint64_t)e * inv) >> 30));
}

// lg: the E/32 bf16 tiles of row tile 0 of the router logits, consecutive. For rows r < T: the KS largest logits
// (descending; ties: lower id first) -> ix[r*KS + j], softmax over them (== softmax over all, renormalized on the
// top k) -> wt[r*KS + j] (bf16 bits).
template <uint32_t T, uint32_t KS, uint32_t E>
inline void moe_route(volatile uint16_t* lg, uint16_t* ix, uint16_t* wt);

// one row r of moe_route: ids -> ix[0..KS), weights -> wt[0..KS)
template <uint32_t KS, uint32_t E, typename P>
inline void moe_route_row(volatile uint16_t* lg, uint32_t r, P ix, P wt) {
    {
        // keys start at 0 (below every value but -NaN): an element enters if its key beats the current k-th
        uint32_t key[KS];
        uint16_t id[KS], raw[KS];
        for (uint32_t j = 0; j < KS; ++j) {
            key[j] = 0;
            id[j] = 0;
            raw[j] = 0;
        }
        // row r of a tile: 16 consecutive values in each of the two faces of its half, read as 8 words each
        const uint32_t fo = ((r >> 4) << 1) * 256 + ((r & 15) << 4);
        for (uint32_t seg = 0; seg < E / 16; ++seg) {  // seg = tile * 2 + face column
            const volatile uint32_t* w =
                reinterpret_cast<const volatile uint32_t*>(lg + (seg >> 1) * 1024 + (seg & 1) * 256 + fo);
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t pair = w[i];
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t b = h ? (pair >> 16) : (pair & 0xFFFF);
                    const uint32_t k = b ^ ((b & 0x8000) ? 0xFFFFu : 0x8000u);
                    if (k <= key[KS - 1]) {
                        continue;
                    }
                    const uint32_t e = seg * 16 + i * 2 + h;
                    uint32_t p = KS - 1;
                    while (p > 0 && key[p - 1] < k) {
                        key[p] = key[p - 1];
                        id[p] = id[p - 1];
                        raw[p] = raw[p - 1];
                        --p;
                    }
                    key[p] = k;
                    id[p] = e;
                    raw[p] = b;
                }
            }
        }
        const int32_t v0 = moe_q16(raw[0]);
        uint32_t ex[KS];
        uint64_t S = 0;
        for (uint32_t j = 0; j < KS; ++j) {
            ex[j] = moe_exp_q30(moe_q16(raw[j]) - v0);
            S += ex[j];
        }
        const uint32_t inv = moe_recip_q30(S);  // 1/S in Q30 (S in Q30): w_j = ex_j * inv >> 30
        for (uint32_t j = 0; j < KS; ++j) {
            ix[j] = id[j];
            wt[j] = moe_q30_bf16((uint32_t)(((uint64_t)ex[j] * inv) >> 30));
        }
    }
}

template <uint32_t T, uint32_t KS, uint32_t E>
inline void moe_route(volatile uint16_t* lg, uint16_t* ix, uint16_t* wt) {
    for (uint32_t r = 0; r < T; ++r) {
        moe_route_row<KS, E>(lg, r, ix + r * KS, wt + r * KS);
    }
}

// The units (slot s = q / NB, column block q % NB) of this core, in order (round-robin: unit q on core q % NC),
// written to out; returns how many.
template <uint32_t NB, uint32_t NC>
inline uint32_t moe_my_units(uint32_t U, uint32_t core, uint16_t* out) {
    uint32_t n = 0;
    for (uint32_t q = core; q < U * NB; q += NC) {
        out[n++] = q;
    }
    return n;
}
