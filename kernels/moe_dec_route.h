// MoE decode (T-row trace) helpers shared by kernels/moe_dec_*.cpp: the routing (top-k expert ids and weights of
// the first T rows) is read from 32x32 tiles and the experts in use are listed in ascending order, the same list on
// every core and kernel, so the work can be split without any host round trip.
#pragma once
#include <stdint.h>

// element (r, c) of a 32x32 tile (four 16x16 faces, row-major inside a face)
inline uint32_t moe_tile_off(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15) << 4) + (c & 15);
}

// ix: the top-k index tile (uint16). Writes the distinct experts of rows < T, ascending, to u; returns how many.
template <uint32_t T, uint32_t KS, uint32_t E>
inline uint32_t moe_union(volatile uint16_t* ix, uint16_t* u) {
    uint32_t bits[(E + 31) / 32];
    for (uint32_t i = 0; i < (E + 31) / 32; ++i) {
        bits[i] = 0;
    }
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < KS; ++j) {
            const uint32_t e = ix[moe_tile_off(t, j)];
            if (e < E) {
                bits[e >> 5] |= 1u << (e & 31);
            }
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
