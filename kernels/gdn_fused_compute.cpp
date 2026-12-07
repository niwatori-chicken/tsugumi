// Fused GDN (post-conv) — compute. Per value head h, T tokens (rows of every tile = tokens):
//   Kn = K * rsqrt(rowsum(K^2) + eps)                      (l2 norm; q needs none: the output norm removes it)
//   KT = transpose(Kn)
//   for t: D = ((V - g_t * (Kn@S)) * B) * E_t; S = g_t * S + KT@D (one pass over S; snapshot packed from it);
//          O += (Q@S) * E_t                                (g_t = exp(g) of token t: one scalar per head)
//   OUT = O * rsqrt(rowmean(O^2) + eps) * w * silu(Z)       (gated RMSNorm, bf16 out; sigmoid(Z) with GATE_SIGMOID)
// CT: 0 T, 1 HPC, 2 SEG (rows per lane: each lane of SEG rows starts from its own state, read from c_SIN),
//     3 TG (rows of this core: lanes r0/SEG ..), 4 VS (cores per head: the head's 4 v column tiles split VS ways;
//     the state, D, O, Z and the output of this core are its NJ = 4 / VS columns j0..; S tile (i, j) at i * NJ + j);
// RT: 0 r0, 1 j0
// VS > 1: the output norm's row sum of squares is the sum of the cores' partial sums: this core's goes to c_PX (the
// writer sends it to the partner core's c_PR) and c_PL (kept), the partner's arrives in c_PR (the reader).

#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"

#ifndef DBG
#define DBG 0
#endif
#ifndef SNAP_ALL
#define SNAP_ALL 1
#endif
#ifndef GATE_SIGMOID
#define GATE_SIGMOID 0  // output gate sigmoid(Z) instead of silu(Z) (Qwen4: output_gate_type sigmoid)
#endif

constexpr uint32_t c_S0 = 0, c_S1 = 1, c_Q = 2, c_K = 3, c_KT = 4, c_V = 5, c_B = 6, c_G = 7, c_C = 8, c_D = 9,
                   c_O0 = 10, c_O1 = 11, c_Z = 12, c_Kn = 13, c_T1 = 14, c_R = 15, c_Sout = 16, c_Out = 17, c_Qn = 18, c_SIN = 19,
                   c_PX = 21, c_PR = 22, c_PL = 23;
constexpr uint32_t C_ONES = 0, C_ONES128 = 1, C_EPS = 2, C_W = 3, C_X128 = 7, C_EPS128 = 8, C_E = 9;

FORCE_INLINE void pack_one(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(0, cb);
    cb_push_back(cb, 1);
    tile_regs_release();
}

// pack dest tiles 0..n-1 to cb (after the math of one acquire)
FORCE_INLINE void pack_n(uint32_t cb, uint32_t n) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t j = 0; j < n; ++j) {
        pack_tile(j, cb);
    }
    cb_push_back(cb, n);
    tile_regs_release();
}

// c_T1 <- X_j * X_j, j < n (one pass)
FORCE_INLINE void squares(uint32_t cb_x, uint32_t n) {
    tile_regs_acquire();
    reconfig_data_format(cb_x, cb_x);
    mul_init(cb_x, cb_x);
    for (uint32_t j = 0; j < n; ++j) {
        mul_tiles(cb_x, cb_x, j, j, j);
    }
    pack_n(c_T1, n);
}

// out_j = X_j * R (R: c_R tile r), j < 4, one pass
FORCE_INLINE void scale_rows(uint32_t cb_x, uint32_t cb_out, uint32_t r = 0) {
    tile_regs_acquire();
    reconfig_data_format(cb_x, c_R);
    mul_init(cb_x, c_R);
    for (uint32_t j = 0; j < 4; ++j) {
        mul_tiles(cb_x, c_R, j, r, j);
    }
    pack_n(cb_out, 4);
}

// R = rsqrt(sum_j (X_j*X_j) @ ones_k + eps)   (every column of row t = the row's value)
FORCE_INLINE void row_rsqrt(uint32_t cb_x, uint32_t ones_idx, uint32_t eps_idx) {
    squares(cb_x, 4);
    cb_wait_front(c_T1, 4);
    tile_regs_acquire();
    reconfig_data_format(c_C, c_T1);
                matmul_init(c_T1, c_C);
    for (uint32_t j = 0; j < 4; ++j) {
        matmul_tiles(c_T1, c_C, j, ones_idx, 0);
    }
    reconfig_data_format_srcb(c_C);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, eps_idx, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    pack_one(c_R);
    cb_pop_front(c_T1, 4);
    cb_wait_front(c_R, 1);
}

// split heads (VS > 1): R = rsqrt(P + P_partner + eps), P = sum_j (O_j*O_j) @ ones/128 over this core's NJ tiles
template <uint32_t NJ>
FORCE_INLINE void out_rsqrt(uint32_t cb_o) {
    squares(cb_o, NJ);
    cb_wait_front(c_T1, NJ);
    tile_regs_acquire();
    reconfig_data_format(c_C, c_T1);
    matmul_init(c_T1, c_C);
    for (uint32_t j = 0; j < NJ; ++j) {
        matmul_tiles(c_T1, c_C, j, C_ONES128, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(c_PX, 1);
    cb_reserve_back(c_PL, 1);
    pack_reconfig_data_format(c_PX);
    pack_tile(0, c_PX);
    pack_tile(0, c_PL);
    cb_push_back(c_PX, 1);
    cb_push_back(c_PL, 1);
    tile_regs_release();
    cb_pop_front(c_T1, NJ);
    cb_wait_front(c_PL, 1);
    cb_wait_front(c_PR, 1);
    tile_regs_acquire();
    reconfig_data_format(c_PL, c_PR);
    add_tiles_init(c_PL, c_PR);
    add_tiles(c_PL, c_PR, 0, 0, 0);
    reconfig_data_format_srcb(c_C);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_EPS, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    pack_one(c_R);
    cb_pop_front(c_PL, 1);
    cb_pop_front(c_PR, 1);
    cb_wait_front(c_R, 1);
}

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t HPC = get_compile_time_arg_val(1);
    constexpr uint32_t SEG = get_compile_time_arg_val(2);
    constexpr uint32_t TG = get_compile_time_arg_val(3);
    constexpr uint32_t VS = get_compile_time_arg_val(4);
    constexpr uint32_t NJ = 4 / VS;
    constexpr uint32_t NS = 4 * NJ;  // state tiles of this core
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t j0 = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(c_K, c_SIN, c_D);
    cb_wait_front(c_C, C_E + TG);  // E tiles of this core's rows only (index tl)

    for (uint32_t hh = 0; hh < HPC; ++hh) {
        uint32_t s_cur = c_S0, s_nxt = c_S1;
        uint32_t o_cur = c_O0, o_nxt = c_O1;

        // ---- k l2 norm + transpose ----
        cb_wait_front(c_K, 4);
        // k and q side by side (independent chains: half the pack -> unpack round trips)
        //   R_k = rsqrt(rowsum(K^2) + eps), R_q = rsqrt(128 rowsum(Q^2) + 128 eps) (q: l2 norm * Dk^-0.5)
        cb_wait_front(c_Q, 4);
        squares(c_K, 4);
        squares(c_Q, 4);
        cb_wait_front(c_T1, 8);
        tile_regs_acquire();
        reconfig_data_format(c_C, c_T1);
        matmul_init(c_T1, c_C);
        for (uint32_t j = 0; j < 4; ++j) {
            matmul_tiles(c_T1, c_C, j, C_ONES, 0);
            matmul_tiles(c_T1, c_C, 4 + j, C_X128, 1);
        }
        reconfig_data_format_srcb(c_C);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_EPS, 0);
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_EPS128, 1);
        rsqrt_tile_init();
        rsqrt_tile(0);
        rsqrt_tile(1);
        pack_n(c_R, 2);
        cb_pop_front(c_T1, 8);
        cb_wait_front(c_R, 2);
        scale_rows(c_K, c_Kn, 0);
        scale_rows(c_Q, c_Qn, 1);
        cb_pop_front(c_R, 2);
        cb_pop_front(c_K, 4);
        cb_pop_front(c_Q, 4);
        cb_wait_front(c_Kn, 4);
        tile_regs_acquire();
        reconfig_data_format_srca(c_Kn);
        transpose_init(c_Kn);
        for (uint32_t i = 0; i < 4; ++i) {
            transpose_tile(c_Kn, i, i);
        }
        pack_n(c_KT, 4);
        cb_wait_front(c_KT, 4);
        cb_wait_front(c_Qn, 4);

        cb_wait_front(c_G, TG);
        cb_wait_front(c_B, 1);
        cb_wait_front(c_V, NJ);

        for (uint32_t tl = 0; tl < TG; ++tl) {
            const uint32_t t = r0 + tl;  // row (E_t constant, lane boundaries); tl: index of this core's rows
            // a lane's first token reads the lane's initial state from c_SIN (c_S0 / c_S1 are empty then)
            const bool first = (t % SEG) == 0;
            if (first) {
                s_cur = c_SIN;
                s_nxt = c_S0;
                cb_wait_front(c_SIN, NS);
            }
            const bool snap = SNAP_ALL || t % SEG == SEG - 1;

            // 1. D = ((V - g * (Kn @ S)) * B) * E_t        (Kn @ (g S) = g (Kn @ S): g is one scalar per head)
            //    all NJ column tiles in one pass (dest j), each elementwise step initialized once
            tile_regs_acquire();
            reconfig_data_format(s_cur, c_Kn);
            matmul_init(c_Kn, s_cur);
            for (uint32_t j = 0; j < NJ; ++j) {
                for (uint32_t i = 0; i < 4; ++i) {
                    matmul_tiles(c_Kn, s_cur, i, i * NJ + j, j);
                }
            }
            reconfig_data_format_srcb(c_G);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_G);
            for (uint32_t j = 0; j < NJ; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_G, tl, j);
            }
            reconfig_data_format_srca(c_V);
            sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(c_V);
            for (uint32_t j = 0; j < NJ; ++j) {
                sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(c_V, j, j);
            }
            reconfig_data_format_srcb(c_B);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_B);
            for (uint32_t j = 0; j < NJ; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_B, 0, j);
            }
            reconfig_data_format_srcb(c_C);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
            for (uint32_t j = 0; j < NJ; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_E + tl, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(c_D, NJ);
            pack_reconfig_data_format(c_D);
            for (uint32_t j = 0; j < NJ; ++j) {
                pack_tile(j, c_D);
            }
            cb_push_back(c_D, NJ);
            tile_regs_release();
            cb_wait_front(c_D, NJ);

            // 2. S_new = g * S + KT @ D in one pass over the 16 state tiles; the snapshot after token t is packed
            //    from the same registers (all tokens for speculative verify; the lane's last one for prefill)
            //    Two tiles per pass (dest 0-1; dest 2 holds g): g * S in the SFPU in fp32, then the matmul
            //    accumulates (the FPU's g * S, srcA x srcB, drifts the state measurably more over many steps)
            for (uint32_t i = 0; i < 4; ++i) {
                for (uint32_t j2 = 0; j2 < NJ; j2 += 2) {
                    tile_regs_acquire();
                    reconfig_data_format_srca(s_cur);
                    copy_init(s_cur);
                    copy_tile(s_cur, i * NJ + j2, 0);
                    copy_tile(s_cur, i * NJ + j2 + 1, 1);
                    reconfig_data_format_srca(c_G);
                    copy_init(c_G);
                    copy_tile(c_G, tl, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 0);
                    mul_binary_tile(1, 2, 1);
                    reconfig_data_format(c_D, c_KT);
                    matmul_init(c_KT, c_D);
                    matmul_tiles(c_KT, c_D, i, j2, 0);
                    matmul_tiles(c_KT, c_D, i, j2 + 1, 1);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(s_nxt, 2);
                    pack_reconfig_data_format(s_nxt);
                    pack_tile(0, s_nxt);
                    pack_tile(1, s_nxt);
                    cb_push_back(s_nxt, 2);
                    if (snap) {
                        cb_reserve_back(c_Sout, 2);
                        pack_reconfig_data_format(c_Sout);
                        pack_tile(0, c_Sout);
                        pack_tile(1, c_Sout);
                        cb_push_back(c_Sout, 2);
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(s_cur, NS);
            cb_pop_front(c_D, NJ);
            s_cur = s_nxt;
            s_nxt = (s_nxt == c_S0) ? c_S1 : c_S0;
            cb_wait_front(s_cur, NS);

            // 4. O += (Q @ S) * E_t
            if (tl > 0) {
                cb_wait_front(o_cur, NJ);
            }
            tile_regs_acquire();
            reconfig_data_format(s_cur, c_Qn);
            matmul_init(c_Qn, s_cur);
            for (uint32_t j = 0; j < NJ; ++j) {
                for (uint32_t i = 0; i < 4; ++i) {
                    matmul_tiles(c_Qn, s_cur, i, i * NJ + j, j);
                }
            }
            reconfig_data_format_srcb(c_C);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
            for (uint32_t j = 0; j < NJ; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_E + tl, j);
            }
            if (tl > 0) {
                reconfig_data_format_srcb(o_cur);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(o_cur);
                for (uint32_t j = 0; j < NJ; ++j) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(o_cur, j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(o_nxt, NJ);
            pack_reconfig_data_format(o_nxt);
            for (uint32_t j = 0; j < NJ; ++j) {
                pack_tile(j, o_nxt);
            }
            cb_push_back(o_nxt, NJ);
            tile_regs_release();
            if (tl > 0) {
                cb_pop_front(o_cur, NJ);
            }
            {
                uint32_t tmp = o_cur;
                o_cur = o_nxt;
                o_nxt = tmp;
            }
            if (t % SEG == SEG - 1) {  // end of the lane: free its state (s_cur alternates c_S0 / c_S1 per token)
                cb_pop_front(s_cur, NS);
            }
        }

        // ---- gated RMSNorm: OUT_j = O_j * R * w_j * silu(Z_j) ----
        cb_wait_front(o_cur, NJ);
        if constexpr (VS == 1) {
            row_rsqrt(o_cur, C_ONES128, C_EPS);
        } else {
            out_rsqrt<NJ>(o_cur);
        }
        cb_wait_front(c_Z, NJ);
#if DBG == 0
        // two column tiles per pass: dest 0-1 the normed O * w, 2-3 the gate of Z
        for (uint32_t j2 = 0; j2 < NJ; j2 += 2) {
            tile_regs_acquire();
            reconfig_data_format(o_cur, c_R);
            mul_init(o_cur, c_R);
            for (uint32_t k = 0; k < 2; ++k) {
                mul_tiles(o_cur, c_R, j2 + k, 0, k);
            }
            reconfig_data_format_srcb(c_C);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
            for (uint32_t k = 0; k < 2; ++k) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_W + j0 + j2 + k, k);
            }
            reconfig_data_format_srca(c_Z);
            copy_init(c_Z);
            for (uint32_t k = 0; k < 2; ++k) {
                copy_tile(c_Z, j2 + k, 2 + k);
            }
#if GATE_SIGMOID
            sigmoid_tile_init();
            for (uint32_t k = 0; k < 2; ++k) {
                sigmoid_tile(2 + k);
            }
#else
            silu_tile_init();
            for (uint32_t k = 0; k < 2; ++k) {
                silu_tile(2 + k);
            }
#endif
            mul_binary_tile_init();
            for (uint32_t k = 0; k < 2; ++k) {
                mul_binary_tile(k, 2 + k, k);
            }
            pack_n(c_Out, 2);
        }
#else
        for (uint32_t j = 0; j < NJ; ++j) {
            tile_regs_acquire();
#if DBG == 1
            reconfig_data_format_srca(c_Kn);
                copy_init(c_Kn);
            copy_tile(c_Kn, j, 0);
#elif DBG == 2
            reconfig_data_format_srca(c_KT);
                copy_init(c_KT);
            copy_tile(c_KT, j, 0);
#elif DBG == 3
            reconfig_data_format_srca(o_cur);
                copy_init(o_cur);
            copy_tile(o_cur, j, 0);
#elif DBG == 4
            reconfig_data_format_srca(c_R);
                copy_init(c_R);
            copy_tile(c_R, 0, 0);
#elif DBG == 5
            reconfig_data_format_srca(c_B);
                copy_init(c_B);
            copy_tile(c_B, 0, 0);
#elif DBG == 6
            reconfig_data_format_srca(c_G);
                copy_init(c_G);
            copy_tile(c_G, 0, 0);
#else
            reconfig_data_format(o_cur, c_R);
                mul_init(o_cur, c_R);
            mul_tiles(o_cur, c_R, j, 0, 0);
            reconfig_data_format_srcb(c_C);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_C, C_W + j0 + j, 0);
            reconfig_data_format_srca(c_Z);
                copy_init(c_Z);
            copy_tile(c_Z, j, 1);
#if GATE_SIGMOID
            sigmoid_tile_init();
            sigmoid_tile(1);
#else
            silu_tile_init();
            silu_tile(1);
#endif
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
#endif
            pack_one(c_Out);
        }
#endif
        cb_pop_front(c_R, 1);
        cb_pop_front(o_cur, NJ);
        cb_pop_front(c_Z, NJ);
        cb_pop_front(c_KT, 4);
        cb_pop_front(c_Kn, 4);
        cb_pop_front(c_G, TG);
        cb_pop_front(c_B, 1);
        cb_pop_front(c_V, NJ);
        cb_pop_front(c_Qn, 4);
    }
    cb_pop_front(c_C, C_E + TG);
}
