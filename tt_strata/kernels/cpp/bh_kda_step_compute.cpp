// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore multicore KDA fused decode step COMPUTE (TRISC) — 100% HARDWARE FPU + SFPU!
// Exact 24-bit FP32 state recurrence on 4 tiles (128x32 slice) per core, 4-tile Dest batched!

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
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"

ALWI void silu_rows_2(uint32_t idst) { MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 2), idst, VectorMode::R)); }

void kernel_main() {
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(0);
    constexpr uint32_t LB_BITS  = get_compile_time_arg_val(1);
    constexpr uint32_t QSC_BITS = 0x3DB504F3u;  // 128^-0.5 = 0.0883883476f

    // Input CBs:
    constexpr uint32_t cb_s0  = 0;   // 4 FP32 state tiles from NCRISC (UnpackToDestFp32)
    constexpr uint32_t cb_win = 1;   // 9 BF16 conv windows [s0,s1,s2,x_cur]
    constexpr uint32_t cb_tap = 2;   // 9 BF16 conv taps [w0,w1,w2,w3]
    constexpr uint32_t cb_f   = 3;   // 4 BF16 f_raw
    constexpr uint32_t cb_dt  = 4;   // 4 FP32 dt_bias (UnpackToDestFp32)
    constexpr uint32_t cb_ea  = 5;   // 4 FP32 exp_a   (UnpackToDestFp32)
    constexpr uint32_t cb_b   = 6;   // 1 BF16 b_raw[h] at [0,0]
    constexpr uint32_t cb_c   = 7;   // 3 FP32 consts: 0=ones4_row0, 1=ones32_col0, 2=ones32_row0

    // Internal scratch CBs (all FP32):
    // ONLY cb_s0(0), cb_dt(4), cb_ea(5), cb_v(19), cb_e(25), cb_bt(26), cb_sd(27), cb_kv(28) are UnpackToDestFp32!
    // Every CB used in matmul_tiles / mul_tiles / transpose_tile has Default unpack mode!
    constexpr uint32_t cb_sc1   = 12; // 1 FP32 scalar/bcast (strictly 1-tile!)
    constexpr uint32_t cb_tmp1  = 13; // 1 FP32 scalar scratch (strictly 1-tile!)
    constexpr uint32_t cb_sd_mm = 14; // 4 FP32 S_dec copy for FPU matmul_tiles (Default unpack!)
    constexpr uint32_t cb_o     = 15; // 1 FP32 o_vc -> NCRISC L1
    constexpr uint32_t cb_tmp   = 16; // 4 FP32 scratch (Default unpack!)
    constexpr uint32_t cb_q     = 17; // 4 FP32 q_conv (Default unpack!)
    constexpr uint32_t cb_k     = 18; // 4 FP32 k_conv (Default unpack!)
    constexpr uint32_t cb_v     = 19; // 1 FP32 v_conv (UnpackToDestFp32)
    constexpr uint32_t cb_sq    = 20; // 4 FP32 x^2    (Default unpack!)
    constexpr uint32_t cb_sc    = 21; // 4 FP32 scalar/col scratch (Default unpack!)
    constexpr uint32_t cb_qr    = 22; // 4 FP32 q_norm row 0 (Default unpack!)
    constexpr uint32_t cb_kr    = 23; // 4 FP32 k_norm row 0 (Default unpack!)
    constexpr uint32_t cb_kc    = 24; // 4 FP32 k_norm col 0 (Default unpack!)
    constexpr uint32_t cb_e     = 25; // 4 FP32 exp_g bcast  (UnpackToDestFp32)
    constexpr uint32_t cb_bt    = 26; // 1 FP32 beta row 0   (UnpackToDestFp32)
    constexpr uint32_t cb_sd    = 27; // 4 FP32 S_dec exact  (UnpackToDestFp32)
    constexpr uint32_t cb_kv    = 28; // 1 FP32 kv           (UnpackToDestFp32)
    constexpr uint32_t cb_dl    = 29; // 1 FP32 delta        (Default unpack!)
    constexpr uint32_t cb_sn    = 30; // 4 FP32 S_new copy   (Default unpack!)
    constexpr uint32_t cb_sout  = 31; // 4 FP32 S_new -> NCRISC DRAM

    compute_kernel_hw_startup(cb_win, cb_tap, cb_tmp);

    cb_wait_front(cb_c, 3);
    cb_wait_front(cb_win, 9);
    cb_wait_front(cb_tap, 9);

    // --- 1. Conv1d (k=4) + SiLU on 9 tiles (batched 4 + 4 + 1!) ---
    auto conv_silu_group = [&](uint32_t start_i, uint32_t count, uint32_t out_cb) {
        const uint32_t tcb = (count == 1u) ? cb_tmp1 : cb_tmp;
        cb_reserve_back(tcb, count);
        reconfig_data_format(cb_win, cb_tap);
        mul_init(cb_win, cb_tap);
        tile_regs_acquire();
        for (uint32_t k = 0; k < count; ++k) {
            mul_tiles(cb_win, cb_tap, start_i + k, start_i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(tcb);
        for (uint32_t k = 0; k < count; ++k) pack_tile(k, tcb);
        tile_regs_release();
        cb_push_back(tcb, count);

        cb_wait_front(tcb, count);
        cb_reserve_back(out_cb, count);
        reconfig_data_format(cb_c, tcb);
        matmul_init(cb_c, tcb, 0);
        tile_regs_acquire();
        for (uint32_t k = 0; k < count; ++k) {
            matmul_tiles(cb_c, tcb, 0, k, k);
        }
        silu_tile_init();
        for (uint32_t k = 0; k < count; ++k) silu_rows_2(k);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_cb);
        for (uint32_t k = 0; k < count; ++k) pack_tile(k, out_cb);
        tile_regs_release();
        cb_push_back(out_cb, count);
        cb_pop_front(tcb, count);
    };

    conv_silu_group(0, 4, cb_q);
    conv_silu_group(4, 4, cb_k);
    conv_silu_group(8, 1, cb_v);
    cb_pop_front(cb_win, 9);
    cb_pop_front(cb_tap, 9);

    // --- 2. L2 Norm on q (scaled by 128^-0.5) and k (4-tile batched!) ---
    auto l2_norm4 = [&](uint32_t in_cb, uint32_t out_cb, bool apply_qscale) {
        cb_wait_front(in_cb, 4);
        cb_reserve_back(cb_sq, 4);
        reconfig_data_format(in_cb, in_cb);
        mul_init(in_cb, in_cb);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) mul_tiles(in_cb, in_cb, kt, kt, kt);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sq);
        for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 4);

        cb_wait_front(cb_sq, 4);
        cb_reserve_back(cb_tmp1, 1);
        reconfig_data_format(cb_sq, cb_c);
        matmul_init(cb_sq, cb_c, 0);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_sq, cb_c, kt, 1, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::R);
        if (apply_qscale) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, QSC_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp1);
        pack_tile(0, cb_tmp1);
        tile_regs_release();
        cb_push_back(cb_tmp1, 1);
        cb_pop_front(cb_sq, 4);

        cb_wait_front(cb_tmp1, 1);
        cb_reserve_back(cb_sc1, 1);
        reconfig_data_format(cb_tmp1, cb_c);
        matmul_init(cb_tmp1, cb_c, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tmp1, cb_c, 0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sc1);
        pack_tile(0, cb_sc1);
        tile_regs_release();
        cb_push_back(cb_sc1, 1);
        cb_pop_front(cb_tmp1, 1);

        cb_wait_front(cb_sc1, 1);
        cb_reserve_back(out_cb, 4);
        reconfig_data_format(in_cb, cb_sc1);
        mul_init(in_cb, cb_sc1);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) mul_tiles(in_cb, cb_sc1, kt, 0, kt);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_cb);
        for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, out_cb);
        tile_regs_release();
        cb_push_back(out_cb, 4);
        cb_pop_front(cb_sc1, 1);
        cb_pop_front(in_cb, 4);
    };

    l2_norm4(cb_q, cb_qr, true);
    l2_norm4(cb_k, cb_kr, false);

    // Transpose cb_kr[0..3] (row 0) -> cb_kc[0..3] (col 0) in ONE batch!
    cb_wait_front(cb_kr, 4);
    cb_reserve_back(cb_kc, 4);
    reconfig_data_format_srca(cb_kr);
    transpose_init(cb_kr);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) transpose_tile(cb_kr, kt, kt);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_kc);
    for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, cb_kc);
    tile_regs_release();
    cb_push_back(cb_kc, 4);

    // --- 3. Channel-wise KDA decay exp_g[0..3] -> broadcast across cols in cb_e[0..3] ---
    cb_wait_front(cb_f, 4);
    cb_wait_front(cb_dt, 4);
    cb_wait_front(cb_ea, 4);
    cb_reserve_back(cb_tmp, 4);
    for (uint32_t p = 0; p < 4u; p += 2u) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_f);
        copy_init(cb_f);
        copy_tile(cb_f, p, 0);
        copy_tile(cb_f, p + 1u, 1);
        reconfig_data_format_srca(cb_dt);
        copy_init(cb_dt);
        copy_tile(cb_dt, p, 2);
        copy_tile(cb_dt, p + 1u, 3);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        reconfig_data_format_srca(cb_ea);
        copy_init(cb_ea);
        copy_tile(cb_ea, p, 2);
        copy_tile(cb_ea, p + 1u, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 3, 1);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::R, false, true, 2>(0);
        sigmoid_tile<VectorMode::R, false, true, 2>(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, LB_BITS);
        mul_unary_tile(1, LB_BITS);
        exp_tile_init();
        exp_tile<false, false, InputClamping::ClampToNegative, 2>(0, VectorMode::R);
        exp_tile<false, false, InputClamping::ClampToNegative, 2>(1, VectorMode::R);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        pack_tile(0, cb_tmp);
        pack_tile(1, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, 4);
    cb_pop_front(cb_f, 4);
    cb_pop_front(cb_dt, 4);
    cb_pop_front(cb_ea, 4);

    // Transpose all 4 exp_g tiles (row 0 -> col 0) in ONE batch!
    cb_wait_front(cb_tmp, 4);
    cb_reserve_back(cb_sc, 4);
    reconfig_data_format_srca(cb_tmp);
    transpose_init(cb_tmp);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) transpose_tile(cb_tmp, kt, kt);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sc);
    for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, cb_sc);
    tile_regs_release();
    cb_push_back(cb_sc, 4);
    cb_pop_front(cb_tmp, 4);

    // Broadcast all 4 exp_g col-0 tiles across 32 cols in ONE batch!
    cb_wait_front(cb_sc, 4);
    cb_reserve_back(cb_e, 4);
    reconfig_data_format(cb_sc, cb_c);
    matmul_init(cb_sc, cb_c, 0);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_sc, cb_c, kt, 2, kt);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_e);
    for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, cb_e);
    tile_regs_release();
    cb_push_back(cb_e, 4);
    cb_pop_front(cb_sc, 4);

    // Beta: sigmoid(b_raw[h]) broadcast across row 0 -> cb_bt
    cb_wait_front(cb_b, 1);
    cb_reserve_back(cb_tmp1, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_b);
    copy_init(cb_b);
    copy_tile(cb_b, 0, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::R, false, true, 2>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_tmp1);
    pack_tile(0, cb_tmp1);
    tile_regs_release();
    cb_push_back(cb_tmp1, 1);
    cb_pop_front(cb_b, 1);

    cb_wait_front(cb_tmp1, 1);
    cb_reserve_back(cb_bt, 1);
    reconfig_data_format(cb_tmp1, cb_c);
    matmul_init(cb_tmp1, cb_c, 0);
    tile_regs_acquire();
    matmul_tiles(cb_tmp1, cb_c, 0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_bt);
    pack_tile(0, cb_bt);
    tile_regs_release();
    cb_push_back(cb_bt, 1);
    cb_pop_front(cb_tmp1, 1);
    cb_pop_front(cb_c, 3);

    // --- 4. Exact 24-bit FP32 State Recurrence ---
    // 4a. S_dec[kt] = S0[kt] * E[kt] -> pack BOTH cb_sd (UnpackToDestFp32) AND cb_sd_mm (Default for matmul!)
    cb_wait_front(cb_s0, 4);
    cb_wait_front(cb_e, 4);
    cb_reserve_back(cb_sd, 4);
    cb_reserve_back(cb_sd_mm, 4);
    for (uint32_t g = 0; g < 4u; g += 2u) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_s0);
        copy_init(cb_s0);
        copy_tile(cb_s0, g, 0);
        copy_tile(cb_s0, g + 1u, 1);
        reconfig_data_format_srca(cb_e);
        copy_init(cb_e);
        copy_tile(cb_e, g, 2);
        copy_tile(cb_e, g + 1u, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sd);
        pack_tile(0, cb_sd);
        pack_tile(1, cb_sd);
        pack_tile(0, cb_sd_mm);
        pack_tile(1, cb_sd_mm);
        tile_regs_release();
    }
    cb_push_back(cb_sd, 4);
    cb_push_back(cb_sd_mm, 4);
    cb_pop_front(cb_s0, 4);
    cb_pop_front(cb_e, 4);

    // 4b. kv = sum kr[kt] @ S_dec_mm[kt] (Default unpack on BOTH!)
    cb_wait_front(cb_sd_mm, 4);
    cb_reserve_back(cb_kv, 1);
    reconfig_data_format(cb_kr, cb_sd_mm);
    matmul_init(cb_kr, cb_sd_mm, 0);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_kr, cb_sd_mm, kt, kt, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_kv);
    pack_tile(0, cb_kv);
    tile_regs_release();
    cb_push_back(cb_kv, 1);
    cb_pop_front(cb_kr, 4);
    cb_pop_front(cb_sd_mm, 4);

    // 4c. delta = (v - kv) * beta
    cb_wait_front(cb_v, 1);
    cb_wait_front(cb_kv, 1);
    cb_wait_front(cb_bt, 1);
    cb_reserve_back(cb_dl, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_v);
    copy_init(cb_v);
    copy_tile(cb_v, 0, 0);
    reconfig_data_format_srca(cb_kv);
    copy_init(cb_kv);
    copy_tile(cb_kv, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    reconfig_data_format_srca(cb_bt);
    copy_init(cb_bt);
    copy_tile(cb_bt, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_dl);
    pack_tile(0, cb_dl);
    tile_regs_release();
    cb_push_back(cb_dl, 1);
    cb_pop_front(cb_v, 1);
    cb_pop_front(cb_kv, 1);
    cb_pop_front(cb_bt, 1);

    // 4d. S_new[0..3] = S_dec[0..3] + kc[0..3] @ delta in ONE 4-tile batch!
    cb_wait_front(cb_sd, 4);
    cb_wait_front(cb_kc, 4);
    cb_wait_front(cb_dl, 1);
    cb_reserve_back(cb_sout, 4);
    cb_reserve_back(cb_sn, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_sd);
    copy_init(cb_sd);
    for (uint32_t kt = 0; kt < 4u; ++kt) copy_tile(cb_sd, kt, kt);
    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
    reconfig_data_format(cb_dl, cb_kc);
    matmul_init(cb_kc, cb_dl, 0);
    for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_kc, cb_dl, kt, 0, kt);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sout);
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        pack_tile(kt, cb_sout);
        pack_tile(kt, cb_sn);
    }
    tile_regs_release();
    cb_push_back(cb_sout, 4);
    cb_push_back(cb_sn, 4);
    cb_pop_front(cb_sd, 4);
    cb_pop_front(cb_kc, 4);
    cb_pop_front(cb_dl, 1);

    // 4e. o_vc = sum qr[kt] @ S_new[kt]
    cb_wait_front(cb_qr, 4);
    cb_wait_front(cb_sn, 4);
    cb_reserve_back(cb_o, 1);
    reconfig_data_format(cb_qr, cb_sn);
    matmul_init(cb_qr, cb_sn, 0);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_qr, cb_sn, kt, kt, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_o);
    pack_tile(0, cb_o);
    tile_regs_release();
    cb_push_back(cb_o, 1);
    cb_pop_front(cb_qr, 4);
    cb_pop_front(cb_sn, 4);
}
