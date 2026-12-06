// Bank-local layout of the MoE expert weights (tsugumi/moe_bl.py, doc/12 "experts-dram"): every core of the decode
// kernels streams from one DRAM bank only, in long contiguous reads (one core per bank reads at ~436 GB/s on P100A,
// two at ~434; reads spread over all banks from 110 cores reach only ~200-260).
//   gate/up: unit (e, j) = gate column tile j and up column tile j of expert e, Kt tiles each (gate k = 0.., then up
//            k = 0..), in bank (e * NJ + j) % NB at tile (e * NJ + j) / NB * UT (UT = 2 Kt): units dealt round robin,
//            so any set of experts loads the banks about evenly.
//   down:    bank b holds the output column tiles c0(b) .. c0(b) + w(b) of every expert (w = Nt / NB, the first
//            Nt % NB banks one more), column-major (k inner) at tile (e * WMAX + n - c0(b)) * Kt: the cores of bank b
//            own those output columns for every expert, so their sums stay in dst.
#pragma once
#include <stdint.h>

namespace moe_bl {

// down: column chunks per bank
template <uint32_t NB, uint32_t Nt>
struct Cols {
    static constexpr uint32_t base = Nt / NB, rem = Nt % NB, WMAX = base + (rem ? 1 : 0);
    static constexpr uint32_t c0(uint32_t b) { return b * base + (b < rem ? b : rem); }
    static constexpr uint32_t w(uint32_t b) { return base + (b < rem ? 1 : 0); }
    static constexpr uint32_t bank(uint32_t n) {
        return n < rem * (base + 1) ? n / (base + 1) : rem + (n - rem * (base + 1)) / base;
    }
};

// gate/up units (s, j) of core m of bank b: the bank's units in (slot, column) order, dealt round robin to its M cores
template <uint32_t NB, uint32_t NJ, uint32_t M, typename F>
inline uint32_t gu_units(const uint16_t* u, uint32_t U, uint32_t b, uint32_t m, F f) {
    uint32_t idx = 0, n = 0;
    for (uint32_t s = 0; s < U; ++s) {
        const uint32_t e = u[s];
        const uint32_t j0 = (b + NB - (e * NJ) % NB) % NB;
        for (uint32_t j = j0; j < NJ; j += NB) {
            if (idx % M == m) {
                f(s, j, e);
                ++n;
            }
            ++idx;
        }
    }
    return n;
}

// Weight blocks of B tiles from one bank into a ring of NBUF blocks (the CB holds NBUF * B tiles), up to MAXF reads in
// flight, each under its own NoC transaction id (1 .. NBUF): reads of the next blocks overlap the wait for the oldest.
template <uint32_t B, uint32_t NBUF, uint32_t MAXF>
struct Ring {
    static_assert(MAXF < NBUF && NBUF < 15, "transaction ids 1..NBUF; 15 is left for other reads");
    CircularBuffer& cw;
    uint32_t bytes, base, wr = 0, inflight = 0, issued = 0;
    Ring(CircularBuffer& c, uint32_t tile_bytes) : cw(c), bytes(B * tile_bytes), base(c.get_write_ptr()) {}
    void push_oldest() {
        noc_async_read_barrier_with_trid(1 + (issued - inflight) % NBUF);
        cw.push_back(B);
        wr = (wr + 1) % NBUF;
        --inflight;
    }
    void issue(uint32_t bank, uint32_t addr) {
        if (inflight == MAXF) {
            push_oldest();
        }
        cw.reserve_back((inflight + 1) * B);
        noc_async_read_set_trid(1 + issued % NBUF);
        if (addr != 0xFFFFFFFF) {  // (debug: no read)
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr), base + ((wr + inflight) % NBUF) * bytes, bytes);
        }
        ++inflight;
        ++issued;
    }
    void flush() {
        while (inflight) {
            push_oldest();
        }
    }
};

// zero BYTES (multiple of 512) of this core's L1 at ADDR from the hardware zeros region (NoC reads; barrier after)
inline void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < bytes; o += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + o, MEM_ZEROS_SIZE);
    }
}

}  // namespace moe_bl
