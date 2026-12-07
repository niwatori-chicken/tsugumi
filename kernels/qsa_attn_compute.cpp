// Qwen4 attention over the row-major FP8 KV cache (doc/14, QSA) — compute. Based on gqa_attn_compute.cpp; the K / V
// chunks arrive as FP8 e4m3 rows (c_KR / c_VR, HDT pages per 32 keys) and are tilized to bf16 (c_K / c_V) here.
// The core runs NU units (reader: one INFO tile each). Online softmax over the unit's key chunks:
//   S = Q K^T (+ mask); m' = max(m, rowmax S); a = exp(m - m'); P = exp(S - m');
//   l' = l a + rowsum P; O' = O a + P V
// NORM 0: outputs (unnormalized) O [RT x HDT], m [RT], l [RT] (fp32, value in column 0 for m / l) for the combine;
// NORM 1 (one split): O / l as bf16 tiles (c_FB).
// Precision: O, l and a never pass through the FPU's source registers (tf32): those CBs unpack to dest as fp32
// (UnpackToDestFp32, qsa_attn.py) and the rescale is an SFPU multiply by a broadcast across the columns. Through srcA
// O lost ~2^-12 of itself per chunk (truncation), against l: the output shrank with the chunk count (one prefill unit
// over 128K keys: x0.9, PCC 0.958). a = exp(m - m') from m / m' broadcast by the FPU (1 x m) like P's m' (same rounding);
// l += rowsum P as P x ones (matmul, every column), so l is broadcast too and 1 / l needs no broadcast.
// CT: 0 RT, 1 CT, 2 HDT, 3 NORM, 4 MSHARE (QMODE 1: the mask rows are the queries of every head tile).  RT: 0 NU
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#ifndef QSA_DBG
#define QSA_DBG 0  // debug (timing): 4 no tilize, 8 no Q K^T, 16 no P V, 32 no softmax (rowmax, exp), 64 no chunk work at all
#endif

constexpr uint32_t c_Q = 0, c_K = 1, c_V = 2, c_MASK = 3, c_SC = 4, c_INFO = 5, c_S = 6, c_P = 7, c_M0 = 8,
                   c_M1 = 9, c_L0 = 10, c_L1 = 11, c_A = 12, c_O0 = 13, c_O1 = 14, c_FO = 16, c_FM = 17, c_FL = 18,
                   c_CONST = 19, c_FB = 15, c_KR = 22, c_VR = 23;  // c_CONST: a tile of ones

FORCE_INLINE void pack_to(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

FORCE_INLINE void copy_to_dst(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, idx, dst);
}

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t HDT = get_compile_time_arg_val(2);
    constexpr uint32_t NORM = get_compile_time_arg_val(3);
    constexpr uint32_t MSHARE = get_compile_time_arg_val(4);  // one mask tile per key tile, shared by the RT row tiles
    constexpr uint32_t MT = MSHARE ? CT : RT * CT;
    const uint32_t NU = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(c_Q, c_K, c_S);

    cb_wait_front(c_SC, 1);
    cb_wait_front(c_CONST, 1);
    for (uint32_t u = 0; u < NU; ++u) {
    cb_wait_front(c_INFO, 1);
    const uint32_t nloc = read_tile_value(c_INFO, 0, 0);
    const uint32_t c0 = read_tile_value(c_INFO, 0, 1);
    const uint32_t P0 = read_tile_value(c_INFO, 0, 2);
    cb_pop_front(c_INFO, 1);
    if (nloc) cb_wait_front(c_Q, RT * HDT);

    // init m = -1e30, l = 0, O = 0  (m and l live in one CB each, RT tiles per generation; O: RT*HDT)
    for (uint32_t r = 0; r < RT; ++r) {
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, -1e30f);
        fill_tile(1, 0.0f);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, c_M0);
        pack_to(1, c_L0);
        tile_regs_release();
    }
    for (uint32_t i = 0; i < RT * HDT; ++i) {
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, c_O0);
        tile_regs_release();
    }
    uint32_t m_cur = c_M0, m_nxt = c_M1, l_cur = c_L0, l_nxt = c_L1, o_cur = c_O0, o_nxt = c_O1;

    for (uint32_t i = 0; i < nloc; ++i) {
        const bool masked = (c0 + i + 1) * CT * 32 > P0 + 1;
        if constexpr ((QSA_DBG & 64) != 0) {  // consume the reader's chunk only
            cb_wait_front(c_KR, CT * HDT);
            cb_pop_front(c_KR, CT * HDT);
            if (masked) {
                cb_wait_front(c_MASK, MT);
                cb_pop_front(c_MASK, MT);
            }
            cb_wait_front(c_VR, CT * HDT);
            cb_pop_front(c_VR, CT * HDT);
            continue;
        }
        // FP8 rows -> bf16 tiles (32 keys x HD per tilize block)
        for (uint32_t kv = 0; kv < 2; ++kv) {
            const uint32_t src = kv ? c_VR : c_KR, dst = kv ? c_V : c_K;
            cb_wait_front(src, CT * HDT);
            cb_reserve_back(dst, CT * HDT);
            // tilize_init alone does not switch the unpacker from bf16 to FP8 (it hangs): reconfigure first
            reconfig_data_format_srca(src);
            pack_reconfig_data_format(dst);
            tilize_init(src, HDT, dst);
            for (uint32_t j = 0; j < ((QSA_DBG & 4) ? 0 : CT); ++j) {
                tilize_block(src, HDT, dst, j * HDT, j * HDT);
            }
            tilize_uninit(src, dst);
            cb_push_back(dst, CT * HDT);
            cb_pop_front(src, CT * HDT);
        }
        cb_wait_front(c_K, CT * HDT);
        if (masked) {
            cb_wait_front(c_MASK, MT);
        }
        // S = (mask) + Q K^T
        for (uint32_t r = 0; r < RT; ++r) {
            for (uint32_t j = 0; j < CT; ++j) {
                tile_regs_acquire();
                if (masked) {
                    copy_to_dst(c_MASK, MSHARE ? j : r * CT + j, 0);
                }
                reconfig_data_format(c_K, c_Q);
                matmul_init(c_Q, c_K, 1);
                for (uint32_t d = 0; d < ((QSA_DBG & 8) ? 0 : HDT); ++d) {
                    matmul_tiles(c_Q, c_K, r * HDT + d, j * HDT + d, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, c_S);
                tile_regs_release();
            }
        }
        cb_pop_front(c_K, CT * HDT);
        if (masked) {
            cb_pop_front(c_MASK, MT);
        }
        cb_wait_front(c_S, RT * CT);
        cb_wait_front(m_cur, RT);
        cb_wait_front(l_cur, RT);
        // m' = max(m, rowmax S)
        for (uint32_t r = 0; r < RT; ++r) {
            tile_regs_acquire();
            reconfig_data_format(c_S, c_SC);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(c_S, c_SC, m_nxt);
            for (uint32_t j = 0; j < ((QSA_DBG & 32) ? 0 : CT); ++j) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(c_S, c_SC, r * CT + j, 0, 0);
            }
            reduce_uninit();
            copy_to_dst(m_cur, r, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, m_nxt);
            tile_regs_release();
        }
        // a = exp(m - m'), every column: m and m' broadcast through srcB as in P below (the same rounding of m')
        cb_wait_front(m_nxt, RT);
        for (uint32_t r = 0; r < RT; ++r) {
            tile_regs_acquire();
            reconfig_data_format(c_CONST, m_cur);
            mul_bcast_cols_init(c_CONST, m_cur);
            mul_tiles_bcast_cols(c_CONST, m_cur, 0, r, 0);
            reconfig_data_format(c_CONST, m_nxt);
            mul_bcast_cols_init(c_CONST, m_nxt);
            mul_tiles_bcast_cols(c_CONST, m_nxt, 0, r, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, c_A);
            tile_regs_release();
        }
        // P = exp(S - m')
        for (uint32_t r = 0; r < RT; ++r) {
            for (uint32_t j = 0; j < CT; ++j) {
                tile_regs_acquire();
                reconfig_data_format(c_S, m_nxt);
                sub_bcast_cols_init(c_S, m_nxt);
                sub_tiles_bcast_cols(c_S, m_nxt, r * CT + j, r, 0);
                if (!(QSA_DBG & 32)) {
                    exp_tile_init();
                    exp_tile(0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, c_P);
                tile_regs_release();
            }
        }
        cb_pop_front(c_S, RT * CT);
        cb_wait_front(c_P, RT * CT);
        cb_wait_front(c_A, RT);
        // l' = l a + P x ones (fp32 in dest throughout; every column)
        for (uint32_t r = 0; r < RT; ++r) {
            tile_regs_acquire();
            copy_to_dst(l_cur, r, 0);
            copy_to_dst(c_A, r, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            reconfig_data_format(c_CONST, c_P);
            matmul_init(c_P, c_CONST, 0);
            for (uint32_t j = 0; j < CT; ++j) {
                matmul_tiles(c_P, c_CONST, r * CT + j, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, l_nxt);
            tile_regs_release();
        }
        // O' = O a + P V
        cb_wait_front(c_V, CT * HDT);
        cb_wait_front(o_cur, RT * HDT);
        for (uint32_t r = 0; r < RT; ++r) {
            // OG value tiles per pass (+ a in dest slot OG: 4 fp32 tiles per half of dest)
            constexpr uint32_t OG = 3;
            for (uint32_t d0 = 0; d0 < HDT; d0 += OG) {
                const uint32_t n = HDT - d0 < OG ? HDT - d0 : OG;
                tile_regs_acquire();
                reconfig_data_format_srca(o_cur);
                copy_init(o_cur);
                for (uint32_t k = 0; k < n; ++k) copy_tile(o_cur, r * HDT + d0 + k, k);
                copy_to_dst(c_A, r, OG);
                mul_binary_tile_init();
                for (uint32_t k = 0; k < n; ++k) mul_binary_tile(k, OG, k);
                reconfig_data_format(c_V, c_P);
                matmul_init(c_P, c_V, 0);
                for (uint32_t k = 0; k < ((QSA_DBG & 16) ? 0 : n); ++k) {
                    for (uint32_t j = 0; j < CT; ++j) {
                        matmul_tiles(c_P, c_V, r * CT + j, j * HDT + d0 + k, k);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) pack_to(k, o_nxt);
                tile_regs_release();
            }
        }
        cb_pop_front(c_V, CT * HDT);
        cb_pop_front(c_P, RT * CT);
        cb_pop_front(c_A, RT);
        cb_pop_front(o_cur, RT * HDT);
        cb_pop_front(m_cur, RT);
        cb_pop_front(l_cur, RT);
        uint32_t tmp = m_cur; m_cur = m_nxt; m_nxt = tmp;
        tmp = l_cur; l_cur = l_nxt; l_nxt = tmp;
        tmp = o_cur; o_cur = o_nxt; o_nxt = tmp;
    }

    // final: O, m, l -> writer (NORM 0), or O / l as bf16 (NORM 1)
    cb_wait_front(o_cur, RT * HDT);
    cb_wait_front(m_cur, RT);
    cb_wait_front(l_cur, RT);
    if constexpr (NORM) {
        for (uint32_t r = 0; r < RT; ++r) {
            tile_regs_acquire();
            copy_to_dst(l_cur, r, 0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, c_A);
            tile_regs_release();
        }
        cb_wait_front(c_A, RT);
        for (uint32_t r = 0; r < RT; ++r) {
            for (uint32_t d = 0; d < HDT; ++d) {
                tile_regs_acquire();
                copy_to_dst(o_cur, r * HDT + d, 0);
                copy_to_dst(c_A, r, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, c_FB);
                tile_regs_release();
            }
        }
        cb_pop_front(c_A, RT);
    } else {
        for (uint32_t r = 0; r < RT; ++r) {
            for (uint32_t d = 0; d < HDT; ++d) {
                tile_regs_acquire();
                copy_to_dst(o_cur, r * HDT + d, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, c_FO);
                tile_regs_release();
            }
        }
        for (uint32_t r = 0; r < RT; ++r) {
            tile_regs_acquire();
            copy_to_dst(m_cur, r, 0);
            copy_to_dst(l_cur, r, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, c_FM);
            pack_to(1, c_FL);
            tile_regs_release();
        }
    }
    cb_pop_front(o_cur, RT * HDT);
    cb_pop_front(m_cur, RT);
    cb_pop_front(l_cur, RT);
    if (nloc) cb_pop_front(c_Q, RT * HDT);
    }  // units
    cb_pop_front(c_SC, 1);
    cb_pop_front(c_CONST, 1);
}
