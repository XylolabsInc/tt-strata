// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Fused Blackhole Gated DeltaProduct (GDP) decode step COMPUTE (TRISC).
// One core per local head (Dk=128 -> Kt=4, Dv=64 -> Vt=2, U=3, conv_k=4).
// Full 24-bit FP32 state arithmetic with HiFi4 matmuls and FP32 Dest accumulation.
//
// Stages:
//   1. Decay exp(clamp(neg_exp_a * softplus(dec + dt_bias), min=decay_lb)) and beta[0..2].
//   2. Packed depthwise conv1d (k=4) + SiLU on 22 channel tiles in one Dst acquire.
//   3. Exact FP32 state decay S_dec = S0 * exp_g (overlaps reader's conv scatter).
//   4. Batched L2 norm of (q, k0, k1, k2) with 1e-6 eps and q * Dk^-0.5.
//   5. Three sequential Householder steps (u = U0, U1, U2):
//        pred = k_u @ S, delta = beta_u * (v_u - pred), S += k_u^T @ delta.
//   6. out = q @ S, gated = out * silu(gate), RMSNorm(gated, eps) * o_norm_w -> BF16.

#define INP_FLOAT32 1

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"

namespace {

// CB plan (must match bh_gdp_step.py, reader, and writer).
// UnpackToDestFp32 CBs: 0, 3, 4, 6, 8, 18, 19, 20, 21, 23, 26, 27, 29.
// All CBs read by matmul_tiles / mul_tiles / transpose_tile use Default unpack mode.
constexpr uint32_t cb_s0       = 0u;   // 8 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_win      = 1u;   // 4 BF16 (Default)
constexpr uint32_t cb_tap      = 2u;   // 4 BF16 (Default)
constexpr uint32_t cb_g_in     = 3u;   // 3 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_bet_in   = 4u;   // 3 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_const    = 5u;   // 1 FP32 ones(32,32) (Default)
constexpr uint32_t cb_qscale   = 6u;   // 1 FP32 q_scale col (UnpackToDestFp32)
constexpr uint32_t cb_gate     = 7u;   // 2 BF16 (Default)
constexpr uint32_t cb_norm_w   = 8u;   // 2 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_qk_raw   = 9u;   // 4 BF16 (Default)
constexpr uint32_t cb_v        = 10u;  // 6 BF16 (Default)
constexpr uint32_t cb_q        = 11u;  // 4 FP32 (Default)
constexpr uint32_t cb_k        = 12u;  // 4 FP32 (Default, streamed per u)
constexpr uint32_t cb_conv_out = 13u;  // 1 BF16 (Default, -> reader)
constexpr uint32_t cb_qk_norm  = 14u;  // 4 FP32 (Default, -> reader)
constexpr uint32_t cb_out      = 16u;  // 2 BF16 (Default, -> writer)
constexpr uint32_t cb_sout     = 17u;  // 8 FP32 (Default, -> writer)
constexpr uint32_t cb_exp_g    = 18u;  // 1 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_bt       = 19u;  // 3 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_s_a      = 20u;  // 8 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_s_b      = 21u;  // 8 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_s_mm     = 22u;  // 8 FP32 (Default, FPU matmul copy)
constexpr uint32_t cb_pred     = 23u;  // 2 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_dl       = 24u;  // 2 FP32 (Default)
constexpr uint32_t cb_kt       = 25u;  // 4 FP32 (Default)
constexpr uint32_t cb_o        = 26u;  // 2 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_gated    = 27u;  // 2 FP32 (UnpackToDestFp32)
constexpr uint32_t cb_t4a      = 28u;  // 4 FP32 (Default)
constexpr uint32_t cb_inv_f32  = 29u;  // 1 FP32 (UnpackToDestFp32, reused for rstd)
constexpr uint32_t cb_t1a      = 30u;  // 1 FP32 (Default)

constexpr uint32_t ONE_F32     = 0x3F800000u;  // 1.0f
constexpr uint32_t SP_THRESH   = 0x41A00000u;  // 20.0f (torch softplus threshold)
constexpr uint32_t POS_INF_F32 = 0x7F800000u;  // +inf
constexpr uint32_t L2_EPS_BITS = 0x358637BDu;  // 1e-6f
constexpr uint32_t INV_DV_BITS = 0x3C800000u;  // 1.0f / 64.0f

// Wait for SFPU before an FPU op or unpack-to-dest touches Dst in the same acquire.
ALWI void wait_sfpu() {
#ifdef TRISC_MATH
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU);
#endif
}

// Multiply M state tiles in Dst 1..M by scalar exp(g) held in vector 0 of every face of Dst 0.
// Mirrors gdn_verify_compute.cpp's mul_by_dec_multi_face.
#ifdef TRISC_MATH
#include "sfpi.h"
template <int M>
inline void mul_by_dec_multi_face(const uint dst_s, const uint dst_d, const uint) {
    constexpr uint T = 32;
    const sfpi::vFloat dv = sfpi::dst_reg[dst_d * T];
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
#pragma GCC unroll 3
        for (int m = 0; m < M; ++m) {
            sfpi::dst_reg[(dst_s + m) * T] = sfpi::dst_reg[(dst_s + m) * T] * dv;
        }
        sfpi::dst_reg++;
    }
}
#endif

ALWI void mul_dec_multi(uint32_t m) {
    if (m == 3u) {
        MATH((_llk_math_eltwise_binary_sfpu_params_(mul_by_dec_multi_face<3>, 1, 0, 1, VectorMode::RC)));
    } else if (m == 2u) {
        MATH((_llk_math_eltwise_binary_sfpu_params_(mul_by_dec_multi_face<2>, 1, 0, 1, VectorMode::RC)));
    } else {
        MATH((_llk_math_eltwise_binary_sfpu_params_(mul_by_dec_multi_face<1>, 1, 0, 1, VectorMode::RC)));
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t HAS_DECAY_LB  = get_compile_time_arg_val(0);
    constexpr uint32_t DECAY_LB_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t RMS_EPS_BITS  = get_compile_time_arg_val(2);
    constexpr uint32_t U0            = get_compile_time_arg_val(3);
    constexpr uint32_t U1            = get_compile_time_arg_val(4);
    constexpr uint32_t U2            = get_compile_time_arg_val(5);
    constexpr uint32_t U_ORD[3]      = {U0, U1, U2};

    compute_kernel_hw_startup(cb_win, cb_tap, cb_conv_out);

    // --- Stage 1: Decay exp_g and beta[0..2] in full FP32 ---
    cb_wait_front(cb_g_in, 3u);
    cb_reserve_back(cb_exp_g, 1u);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_g_in);
    copy_init(cb_g_in);
    copy_tile(cb_g_in, 0u, 0u);  // dec
    copy_tile(cb_g_in, 1u, 1u);  // dt_bias
    add_binary_tile_init();
    add_binary_tile(0u, 1u, 0u);  // dec + dt_bias
    softplus_tile_init();
    softplus_tile(0u, ONE_F32, ONE_F32, SP_THRESH);
    wait_sfpu();
    reconfig_data_format_srca(cb_g_in);
    copy_init(cb_g_in);
    copy_tile(cb_g_in, 2u, 1u);  // neg_exp_a
    mul_binary_tile_init();
    mul_binary_tile(0u, 1u, 0u);  // -exp(a_log) * softplus(dec + dt_bias)
    if constexpr (HAS_DECAY_LB != 0u) {
        clamp_tile_init();
        clamp_tile(0u, DECAY_LB_BITS, POS_INF_F32);
    }
    exp_tile_init();
    exp_tile(0u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_exp_g);
    pack_tile(0u, cb_exp_g);
    tile_regs_release();
    cb_push_back(cb_exp_g, 1u);
    cb_pop_front(cb_g_in, 3u);

    cb_wait_front(cb_bet_in, 3u);
    cb_reserve_back(cb_bt, 3u);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_bet_in);
    copy_init(cb_bet_in);
    for (uint32_t u = 0u; u < 3u; ++u) {
        copy_tile(cb_bet_in, u, u);
    }
    sigmoid_tile_init<false>();
    for (uint32_t u = 0u; u < 3u; ++u) {
        sigmoid_tile<VectorMode::R, false, true, 2>(u);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_bt);
    for (uint32_t u = 0u; u < 3u; ++u) {
        pack_tile(u, cb_bt);
    }
    tile_regs_release();
    cb_push_back(cb_bt, 3u);
    cb_pop_front(cb_bet_in, 3u);

    // --- Stage 2: Packed conv1d (k=4) + SiLU on 22 channel tiles in one acquire ---
    // Accumulation order matches old path: (((qkv_raw*tap3 + ring0*tap0) + ring1*tap1) + ring2*tap2).
    cb_wait_front(cb_win, 4u);
    cb_wait_front(cb_tap, 4u);
    cb_reserve_back(cb_conv_out, 1u);
    reconfig_data_format(cb_tap, cb_win);
    mul_init(cb_tap, cb_win);
    tile_regs_acquire();
    mul_tiles(cb_tap, cb_win, 3u, 3u, 0u);
    mul_tiles(cb_tap, cb_win, 0u, 0u, 1u);
    mul_tiles(cb_tap, cb_win, 1u, 1u, 2u);
    mul_tiles(cb_tap, cb_win, 2u, 2u, 3u);
    add_binary_tile_init();
    add_binary_tile(0u, 1u, 0u);
    add_binary_tile(0u, 2u, 0u);
    add_binary_tile(0u, 3u, 0u);
    silu_tile_init();
    silu_tile(0u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_conv_out);
    pack_tile(0u, cb_conv_out);
    tile_regs_release();
    cb_push_back(cb_conv_out, 1u);
    cb_pop_front(cb_win, 4u);
    cb_pop_front(cb_tap, 4u);

    // --- Stage 3: Exact FP32 state decay S_dec = S0 * exp_g (overlaps reader conv scatter) ---
    // 8 state tiles in 3 acquires (3 + 3 + 2), packed to both cb_s_a (UnpackToDestFp32) and cb_s_mm (Default).
    cb_wait_front(cb_s0, 8u);
    cb_wait_front(cb_exp_g, 1u);
    cb_reserve_back(cb_s_a, 8u);
    cb_reserve_back(cb_s_mm, 8u);
    pack_reconfig_data_format(cb_s_a);
    for (uint32_t t0 = 0u; t0 < 8u; t0 += 3u) {
        const uint32_t m = (8u - t0 < 3u) ? (8u - t0) : 3u;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_exp_g);
        copy_init(cb_exp_g);
        copy_tile(cb_exp_g, 0u, 0u);
        reconfig_data_format_srca(cb_s0);
        copy_init(cb_s0);
        for (uint32_t d = 0u; d < m; ++d) {
            copy_tile(cb_s0, t0 + d, 1u + d);
        }
        mul_binary_tile_init();
        mul_dec_multi(m);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0u; d < m; ++d) {
            pack_tile(1u + d, cb_s_a);
            pack_tile(1u + d, cb_s_mm);
        }
        tile_regs_release();
    }
    cb_push_back(cb_s_a, 8u);
    cb_push_back(cb_s_mm, 8u);
    cb_pop_front(cb_s0, 8u);
    cb_pop_front(cb_exp_g, 1u);

    // --- Stage 4: Batched L2 normalization of (q, k0, k1, k2) + q_scale ---
    cb_wait_front(cb_qk_raw, 4u);
    cb_reserve_back(cb_t4a, 4u);
    reconfig_data_format(cb_qk_raw, cb_qk_raw);
    mul_init(cb_qk_raw, cb_qk_raw);
    tile_regs_acquire();
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        mul_tiles(cb_qk_raw, cb_qk_raw, kt, kt, kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_t4a);
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        pack_tile(kt, cb_t4a);
    }
    tile_regs_release();
    cb_push_back(cb_t4a, 4u);

    cb_wait_front(cb_t4a, 4u);
    cb_wait_front(cb_const, 1u);
    cb_wait_front(cb_qscale, 1u);
    cb_reserve_back(cb_inv_f32, 1u);
    reconfig_data_format(cb_const, cb_t4a);
    matmul_init(cb_t4a, cb_const, 0u);
    tile_regs_acquire();
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        matmul_tiles(cb_t4a, cb_const, kt, 0u, 0u);
    }
    binop_with_scalar_tile_init();
    add_unary_tile(0u, L2_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0u, VectorMode::R);
    wait_sfpu();
    reconfig_data_format_srca(cb_qscale);
    copy_init(cb_qscale);
    copy_tile(cb_qscale, 0u, 1u);
    mul_binary_tile_init();
    mul_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_inv_f32);
    pack_tile(0u, cb_inv_f32);
    tile_regs_release();
    cb_push_back(cb_inv_f32, 1u);
    cb_pop_front(cb_t4a, 4u);
    cb_pop_front(cb_qscale, 1u);

    cb_wait_front(cb_inv_f32, 1u);
    cb_reserve_back(cb_qk_norm, 4u);
    pack_reconfig_data_format(cb_qk_norm);
    for (uint32_t base = 0u; base < 4u; base += 2u) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_qk_raw);
        copy_init(cb_qk_raw);
        copy_tile(cb_qk_raw, base, 0u);
        copy_tile(cb_qk_raw, base + 1u, 1u);
        reconfig_data_format_srca(cb_inv_f32);
        copy_init(cb_inv_f32);
        copy_tile(cb_inv_f32, 0u, 2u);
        mul_binary_tile_init();
        mul_binary_tile(0u, 2u, 0u);
        mul_binary_tile(1u, 2u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, cb_qk_norm);
        pack_tile(1u, cb_qk_norm);
        tile_regs_release();
    }
    cb_push_back(cb_qk_norm, 4u);
    cb_pop_front(cb_qk_raw, 4u);
    cb_pop_front(cb_inv_f32, 1u);

    // --- Stage 5: Three sequential Householder steps (u = U0, U1, U2) ---
    cb_wait_front(cb_v, 6u);
    cb_wait_front(cb_bt, 3u);
    for (uint32_t s = 0u; s < 3u; ++s) {
        const uint32_t u = U_ORD[s];
        const uint32_t s_in  = (s == 1u) ? cb_s_b : cb_s_a;
        const uint32_t s_out = (s == 0u) ? cb_s_b : ((s == 1u) ? cb_s_a : cb_sout);

        // 5a. pred = k_u @ S ([1, 4] @ [4, 2] -> [1, 2])
        cb_wait_front(cb_k, 4u);
        cb_wait_front(cb_s_mm, 8u);
        cb_reserve_back(cb_pred, 2u);
        reconfig_data_format(cb_s_mm, cb_k);
        matmul_init(cb_k, cb_s_mm, 0u);
        tile_regs_acquire();
        for (uint32_t vt = 0u; vt < 2u; ++vt) {
            for (uint32_t kt = 0u; kt < 4u; ++kt) {
                matmul_tiles(cb_k, cb_s_mm, kt, kt * 2u + vt, vt);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_pred);
        pack_tile(0u, cb_pred);
        pack_tile(1u, cb_pred);
        tile_regs_release();
        cb_push_back(cb_pred, 2u);
        cb_pop_front(cb_s_mm, 8u);

        // 5b. delta = beta_u * (v_u - pred) in full FP32
        cb_wait_front(cb_pred, 2u);
        cb_reserve_back(cb_dl, 2u);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_v);
        copy_init(cb_v);
        copy_tile(cb_v, u * 2u + 0u, 0u);
        copy_tile(cb_v, u * 2u + 1u, 1u);
        reconfig_data_format_srca(cb_pred);
        copy_init(cb_pred);
        copy_tile(cb_pred, 0u, 2u);
        copy_tile(cb_pred, 1u, 3u);
        sub_binary_tile_init();
        sub_binary_tile(0u, 2u, 0u);
        sub_binary_tile(1u, 3u, 1u);
        wait_sfpu();
        reconfig_data_format_srca(cb_bt);
        copy_init(cb_bt);
        copy_tile(cb_bt, u, 2u);
        mul_binary_tile_init();
        mul_binary_tile(0u, 2u, 0u);
        mul_binary_tile(1u, 2u, 1u);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dl);
        pack_tile(0u, cb_dl);
        pack_tile(1u, cb_dl);
        tile_regs_release();
        cb_push_back(cb_dl, 2u);
        cb_pop_front(cb_pred, 2u);

        // 5c. k_u^T (4 tiles in one acquire), then release cb_k so reader can stream next u
        cb_reserve_back(cb_kt, 4u);
        reconfig_data_format_srca(cb_k);
        transpose_init(cb_k);
        tile_regs_acquire();
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            transpose_tile(cb_k, kt, kt);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_kt);
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            pack_tile(kt, cb_kt);
        }
        tile_regs_release();
        cb_push_back(cb_kt, 4u);
        cb_pop_front(cb_k, 4u);

        // 5d. S_next = S + k_u^T @ delta in full FP32 Dst (2 acquires of 4 tiles)
        cb_wait_front(s_in, 8u);
        cb_wait_front(cb_kt, 4u);
        cb_wait_front(cb_dl, 2u);
        cb_reserve_back(s_out, 8u);
        cb_reserve_back(cb_s_mm, 8u);
        pack_reconfig_data_format(s_out);
        for (uint32_t t0 = 0u; t0 < 8u; t0 += 4u) {
            tile_regs_acquire();
            reconfig_data_format_srca(s_in);
            copy_init(s_in);
            for (uint32_t d = 0u; d < 4u; ++d) {
                copy_tile(s_in, t0 + d, d);
            }
            wait_sfpu();
            reconfig_data_format(cb_dl, cb_kt);
            matmul_init(cb_kt, cb_dl, 0u);
            for (uint32_t d = 0u; d < 4u; ++d) {
                const uint32_t t = t0 + d;
                matmul_tiles(cb_kt, cb_dl, t >> 1u, t & 1u, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0u; d < 4u; ++d) {
                pack_tile(d, s_out);
                pack_tile(d, cb_s_mm);
            }
            tile_regs_release();
        }
        cb_push_back(s_out, 8u);
        cb_push_back(cb_s_mm, 8u);
        cb_pop_front(s_in, 8u);
        cb_pop_front(cb_kt, 4u);
        cb_pop_front(cb_dl, 2u);
    }
    cb_pop_front(cb_v, 6u);
    cb_pop_front(cb_bt, 3u);

    // --- Stage 6: out = q @ S, gated = out * SiLU(gate), RMSNorm(gated) * o_norm_w -> BF16 ---
    cb_wait_front(cb_q, 4u);
    cb_wait_front(cb_s_mm, 8u);
    cb_reserve_back(cb_o, 2u);
    reconfig_data_format(cb_s_mm, cb_q);
    matmul_init(cb_q, cb_s_mm, 0u);
    tile_regs_acquire();
    for (uint32_t vt = 0u; vt < 2u; ++vt) {
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            matmul_tiles(cb_q, cb_s_mm, kt, kt * 2u + vt, vt);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_o);
    pack_tile(0u, cb_o);
    pack_tile(1u, cb_o);
    tile_regs_release();
    cb_push_back(cb_o, 2u);
    cb_pop_front(cb_q, 4u);
    cb_pop_front(cb_s_mm, 8u);

    // gated = out * silu(gate) (norm_before_gate=False)
    cb_wait_front(cb_o, 2u);
    cb_wait_front(cb_gate, 2u);
    cb_reserve_back(cb_gated, 2u);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_gate);
    copy_init(cb_gate);
    copy_tile(cb_gate, 0u, 0u);
    copy_tile(cb_gate, 1u, 1u);
    silu_tile_init();
    silu_tile(0u);
    silu_tile(1u);
    wait_sfpu();
    reconfig_data_format_srca(cb_o);
    copy_init(cb_o);
    copy_tile(cb_o, 0u, 2u);
    copy_tile(cb_o, 1u, 3u);
    mul_binary_tile_init();
    mul_binary_tile(2u, 0u, 0u);
    mul_binary_tile(3u, 1u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_gated);
    pack_tile(0u, cb_gated);
    pack_tile(1u, cb_gated);
    tile_regs_release();
    cb_push_back(cb_gated, 2u);
    cb_pop_front(cb_o, 2u);
    cb_pop_front(cb_gate, 2u);

    // sum_sq_partial = gated[0]^2 + gated[1]^2 in full FP32
    cb_wait_front(cb_gated, 2u);
    cb_reserve_back(cb_t1a, 1u);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_gated);
    copy_init(cb_gated);
    copy_tile(cb_gated, 0u, 0u);
    copy_tile(cb_gated, 0u, 2u);
    copy_tile(cb_gated, 1u, 1u);
    copy_tile(cb_gated, 1u, 3u);
    mul_binary_tile_init();
    mul_binary_tile(0u, 2u, 0u);
    mul_binary_tile(1u, 3u, 1u);
    add_binary_tile_init();
    add_binary_tile(0u, 1u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_t1a);
    pack_tile(0u, cb_t1a);
    tile_regs_release();
    cb_push_back(cb_t1a, 1u);

    // rstd = rsqrt(mean(gated^2) + eps), broadcast across all 32 cols of row 0 via cb_const
    cb_wait_front(cb_t1a, 1u);
    cb_reserve_back(cb_inv_f32, 1u);
    reconfig_data_format(cb_const, cb_t1a);
    matmul_init(cb_t1a, cb_const, 0u);
    tile_regs_acquire();
    matmul_tiles(cb_t1a, cb_const, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    mul_unary_tile(0u, INV_DV_BITS);
    add_unary_tile(0u, RMS_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0u, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_inv_f32);
    pack_tile(0u, cb_inv_f32);
    tile_regs_release();
    cb_push_back(cb_inv_f32, 1u);
    cb_pop_front(cb_t1a, 1u);
    cb_pop_front(cb_const, 1u);

    // out_bf16 = bf16((gated * rstd) * o_norm_w)
    cb_wait_front(cb_inv_f32, 1u);
    cb_wait_front(cb_norm_w, 2u);
    cb_reserve_back(cb_out, 2u);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_gated);
    copy_init(cb_gated);
    copy_tile(cb_gated, 0u, 0u);
    copy_tile(cb_gated, 1u, 1u);
    reconfig_data_format_srca(cb_inv_f32);
    copy_init(cb_inv_f32);
    copy_tile(cb_inv_f32, 0u, 2u);
    mul_binary_tile_init();
    mul_binary_tile(0u, 2u, 0u);
    mul_binary_tile(1u, 2u, 1u);
    wait_sfpu();
    reconfig_data_format_srca(cb_norm_w);
    copy_init(cb_norm_w);
    copy_tile(cb_norm_w, 0u, 2u);
    copy_tile(cb_norm_w, 1u, 3u);
    mul_binary_tile_init();
    mul_binary_tile(0u, 2u, 0u);
    mul_binary_tile(1u, 3u, 1u);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0u, cb_out);
    pack_tile(1u, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2u);
    cb_pop_front(cb_gated, 2u);
    cb_pop_front(cb_inv_f32, 1u);
    cb_pop_front(cb_norm_w, 2u);
}
