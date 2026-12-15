// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore H_loc-core 1-PASS fused KDA + GatedRMSNorm COMPUTE (TRISC) — 100% HARDWARE FPU/SFPU!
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

void kernel_main() {
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(0);
    constexpr uint32_t LB_BITS  = get_compile_time_arg_val(1);
    constexpr uint32_t QSC_BITS = 0x3DB504F3u;  // 128^-0.5
    constexpr uint32_t INV_128  = 0x3C000000u;  // 1/128

    // Inputs:
    constexpr uint32_t cb_s0  = 0;   // 8 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_win = 1;   // 12 BF16
    constexpr uint32_t cb_tap = 2;   // 12 BF16
    constexpr uint32_t cb_f   = 3;   // 4 BF16
    constexpr uint32_t cb_dt  = 4;   // 4 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_ea  = 5;   // 4 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_b   = 6;   // 1 BF16
    constexpr uint32_t cb_c   = 7;   // 3 FP32 (0=ones4_row0, 1=ones32_col0, 2=ones32_row0)
    constexpr uint32_t cb_g   = 9;   // 4 BF16
    constexpr uint32_t cb_ow  = 10;  // 4 BF16
    // Scratch:
    constexpr uint32_t cb_tmp   = 11; // 4 FP32
    constexpr uint32_t cb_tmp1  = 12; // 1 FP32
    constexpr uint32_t cb_sc1   = 13; // 1 FP32
    constexpr uint32_t cb_sd_mm = 14; // 4 FP32
    constexpr uint32_t cb_sq    = 15; // 4 FP32
    constexpr uint32_t cb_q     = 16; // 4 FP32
    constexpr uint32_t cb_k     = 17; // 4 FP32
    constexpr uint32_t cb_v     = 18; // 4 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_qr    = 19; // 4 FP32
    constexpr uint32_t cb_kr    = 20; // 4 FP32
    constexpr uint32_t cb_kc    = 21; // 4 FP32
    constexpr uint32_t cb_e     = 22; // 4 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_bt    = 23; // 1 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_sd    = 24; // 4 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_kv    = 25; // 1 FP32 (UnpackToDestFp32)
    constexpr uint32_t cb_dl    = 26; // 1 FP32
    constexpr uint32_t cb_sn    = 27; // 4 FP32
    constexpr uint32_t cb_o     = 28; // 4 FP32
    constexpr uint32_t cb_sg    = 29; // 4 FP32
    // Outputs:
    constexpr uint32_t cb_sn_out = 30; // 8 FP32
    constexpr uint32_t cb_y      = 31; // 4 BF16

    compute_kernel_hw_startup(cb_win, cb_tap, cb_tmp);

    cb_wait_front(cb_c, 3);
    cb_wait_front(cb_win, 12);
    cb_wait_front(cb_tap, 12);

    // === PHASE 1: Shared Head Prep (Q, K, V conv+SiLU, Q/K L2, Decay, Beta) ===
    auto conv_silu_4 = [&](uint32_t start_i, uint32_t out_cb) {
        cb_reserve_back(cb_tmp, 4);
        reconfig_data_format(cb_win, cb_tap);
        mul_init(cb_win, cb_tap);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4u; ++k) mul_tiles(cb_win, cb_tap, start_i + k, start_i + k, k);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        for (uint32_t k = 0; k < 4u; ++k) pack_tile(k, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);

        cb_wait_front(cb_tmp, 4);
        cb_reserve_back(out_cb, 4);
        reconfig_data_format(cb_tmp, cb_c);
        matmul_init(cb_c, cb_tmp, 0);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4u; ++k) matmul_tiles(cb_c, cb_tmp, 0, k, k);
        silu_tile_init();
        for (uint32_t k = 0; k < 4u; ++k) silu_tile(k);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_cb);
        for (uint32_t k = 0; k < 4u; ++k) pack_tile(k, out_cb);
        tile_regs_release();
        cb_pop_front(cb_tmp, 4);
        cb_push_back(out_cb, 4);
    };

    conv_silu_4(0, cb_q);
    conv_silu_4(4, cb_k);
    conv_silu_4(8, cb_v);
    cb_pop_front(cb_win, 12);
    cb_pop_front(cb_tap, 12);

    auto l2_norm_4 = [&](uint32_t in_cb, uint32_t out_cb, bool scale_q) {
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
        reconfig_data_format(cb_c, cb_sq);
        matmul_init(cb_sq, cb_c, 0);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_sq, cb_c, kt, 1, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        if (scale_q) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, QSC_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp1);
        pack_tile(0, cb_tmp1);
        tile_regs_release();
        cb_pop_front(cb_sq, 4);
        cb_push_back(cb_tmp1, 1);

        cb_wait_front(cb_tmp1, 1);
        cb_reserve_back(cb_sc1, 1);
        reconfig_data_format(cb_c, cb_tmp1);
        matmul_init(cb_tmp1, cb_c, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tmp1, cb_c, 0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sc1);
        pack_tile(0, cb_sc1);
        tile_regs_release();
        cb_pop_front(cb_tmp1, 1);
        cb_push_back(cb_sc1, 1);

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
        cb_pop_front(cb_sc1, 1);
        cb_pop_front(in_cb, 4);
        cb_push_back(out_cb, 4);
    };

    l2_norm_4(cb_q, cb_qr, true);
    l2_norm_4(cb_k, cb_kr, false);

    // Transpose K -> cb_kc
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

    // Decay: 2 batched 2-tile passes (uses Dst 0..3 cleanly!) -> cb_tmp -> broadcast transpose -> cb_e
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
        sigmoid_tile_init();
        sigmoid_tile(0);
        sigmoid_tile(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, LB_BITS);
        mul_unary_tile(1, LB_BITS);
        exp_tile_init();
        exp_tile(0);
        exp_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        pack_tile(0, cb_tmp);
        pack_tile(1, cb_tmp);
        tile_regs_release();
    }
    cb_pop_front(cb_f, 4);
    cb_pop_front(cb_dt, 4);
    cb_pop_front(cb_ea, 4);
    cb_push_back(cb_tmp, 4);

    // Transpose row 0 -> col 0 in cb_sq, then broadcast col 0 across cols -> cb_e!
    cb_wait_front(cb_tmp, 4);
    cb_reserve_back(cb_sq, 4);
    reconfig_data_format_srca(cb_tmp);
    transpose_init(cb_tmp);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) transpose_tile(cb_tmp, kt, kt);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sq);
    for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, cb_sq);
    tile_regs_release();
    cb_pop_front(cb_tmp, 4);
    cb_push_back(cb_sq, 4);

    cb_wait_front(cb_sq, 4);
    cb_reserve_back(cb_e, 4);
    reconfig_data_format(cb_c, cb_sq);
    matmul_init(cb_sq, cb_c, 0);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_sq, cb_c, kt, 2, kt);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_e);
    for (uint32_t kt = 0; kt < 4u; ++kt) pack_tile(kt, cb_e);
    tile_regs_release();
    cb_pop_front(cb_sq, 4);
    cb_push_back(cb_e, 4);

    // Beta: sigmoid(b_raw[h]) broadcast across row 0 -> cb_bt
    cb_wait_front(cb_b, 1);
    cb_reserve_back(cb_tmp1, 1);
    reconfig_data_format_srca(cb_b);
    copy_init(cb_b);
    tile_regs_acquire();
    copy_tile(cb_b, 0, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_tmp1);
    pack_tile(0, cb_tmp1);
    tile_regs_release();
    cb_pop_front(cb_b, 1);
    cb_push_back(cb_tmp1, 1);

    cb_wait_front(cb_tmp1, 1);
    cb_reserve_back(cb_bt, 1);
    reconfig_data_format(cb_c, cb_tmp1);
    matmul_init(cb_tmp1, cb_c, 0);
    tile_regs_acquire();
    matmul_tiles(cb_tmp1, cb_c, 0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_bt);
    pack_tile(0, cb_bt);
    tile_regs_release();
    cb_pop_front(cb_tmp1, 1);
    cb_push_back(cb_bt, 1);

    // Wait on shared vectors needed for all 4 vc passes
    cb_wait_front(cb_qr, 4);
    cb_wait_front(cb_kc, 4);
    cb_wait_front(cb_v, 4);
    cb_wait_front(cb_e, 4);
    cb_wait_front(cb_bt, 1);

    // === PHASE 2: Loop vc = 0..3 over 128x128 FP32 state, accumulating o_raw[0..3] in cb_o! ===
    for (uint32_t vc = 0; vc < 4u; ++vc) {
        cb_wait_front(cb_s0, 4);

        // 2a. S_dec = S * exp_g (24-bit FP32 SFPU, 2-tile batched -> cb_sd & cb_sd_mm)
        cb_reserve_back(cb_sd, 4);
        cb_reserve_back(cb_sd_mm, 4);
        for (uint32_t p = 0; p < 4u; p += 2u) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_s0);
            copy_init(cb_s0);
            copy_tile(cb_s0, p, 0);
            copy_tile(cb_s0, p + 1u, 1);
            reconfig_data_format_srca(cb_e);
            copy_init(cb_e);
            copy_tile(cb_e, p, 2);
            copy_tile(cb_e, p + 1u, 3);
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
        cb_pop_front(cb_s0, 4);
        cb_push_back(cb_sd, 4);
        cb_push_back(cb_sd_mm, 4);

        // 2b. kv_mem = k @ S_dec
        cb_wait_front(cb_sd_mm, 4);
        cb_reserve_back(cb_kv, 1);
        reconfig_data_format(cb_sd_mm, cb_kr);
        matmul_init(cb_kr, cb_sd_mm, 0);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_kr, cb_sd_mm, kt, kt, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_kv);
        pack_tile(0, cb_kv);
        tile_regs_release();
        cb_pop_front(cb_sd_mm, 4);
        cb_push_back(cb_kv, 1);

        // 2c. delta = (v[vc] - kv_mem) * beta
        cb_wait_front(cb_kv, 1);
        cb_reserve_back(cb_dl, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_v);
        copy_init(cb_v);
        copy_tile(cb_v, vc, 0);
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
        cb_pop_front(cb_kv, 1);
        cb_push_back(cb_dl, 1);

        // 2d. S_new = S_dec + k_col @ delta (4-tile batched, STALLWAIT before matmul!)
        cb_wait_front(cb_sd, 4);
        cb_wait_front(cb_dl, 1);
        cb_reserve_back(cb_sn, 4);
        cb_reserve_back(cb_sn_out, 4);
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
        pack_reconfig_data_format(cb_sn);
        for (uint32_t kt = 0; kt < 4u; ++kt) {
            pack_tile(kt, cb_sn);
            pack_tile(kt, cb_sn_out);
        }
        tile_regs_release();
        cb_pop_front(cb_sd, 4);
        cb_pop_front(cb_dl, 1);
        cb_push_back(cb_sn, 4);
        cb_push_back(cb_sn_out, 4);

        // 2e. o_raw[vc] = q @ S_new -> directly into cb_o!
        cb_wait_front(cb_sn, 4);
        cb_reserve_back(cb_o, 1);
        reconfig_data_format(cb_sn, cb_qr);
        matmul_init(cb_qr, cb_sn, 0);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) matmul_tiles(cb_qr, cb_sn, kt, kt, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_o);
        pack_tile(0, cb_o);
        tile_regs_release();
        cb_pop_front(cb_sn, 4);
        cb_push_back(cb_o, 1);
    }

    cb_pop_front(cb_qr, 4);
    cb_pop_front(cb_kr, 4);
    cb_pop_front(cb_kc, 4);
    cb_pop_front(cb_v, 4);
    cb_pop_front(cb_e, 4);
    cb_pop_front(cb_bt, 1);

    // === PHASE 3: IN-CORE GATED RMSNORM (ZERO 2nd kernel launch!) ===
    cb_wait_front(cb_o, 4);
    cb_wait_front(cb_g, 4);
    cb_wait_front(cb_ow, 4);

    // 3a. sq = o^2
    cb_reserve_back(cb_sq, 4);
    reconfig_data_format(cb_o, cb_o);
    mul_init(cb_o, cb_o);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_o, cb_o, t, t, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sq);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 4);

    // 3b. inv_rms = rsqrt(sum(sq) * (1/128) + eps) -> broadcast row 0 in cb_sc1
    cb_wait_front(cb_sq, 4);
    cb_reserve_back(cb_tmp1, 1);
    reconfig_data_format(cb_c, cb_sq);
    matmul_init(cb_sq, cb_c, 0);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) matmul_tiles(cb_sq, cb_c, t, 1, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_128);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_tmp1);
    pack_tile(0, cb_tmp1);
    tile_regs_release();
    cb_pop_front(cb_sq, 4);
    cb_push_back(cb_tmp1, 1);

    cb_wait_front(cb_tmp1, 1);
    cb_reserve_back(cb_sc1, 1);
    reconfig_data_format(cb_c, cb_tmp1);
    matmul_init(cb_tmp1, cb_c, 0);
    tile_regs_acquire();
    matmul_tiles(cb_tmp1, cb_c, 0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sc1);
    pack_tile(0, cb_sc1);
    tile_regs_release();
    cb_pop_front(cb_tmp1, 1);
    cb_pop_front(cb_c, 3);
    cb_push_back(cb_sc1, 1);

    // 3c. cb_sg = sigmoid(g) (4 tiles!)
    cb_reserve_back(cb_sg, 4);
    reconfig_data_format_srca(cb_g);
    copy_init(cb_g);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) copy_tile(cb_g, t, t);
    sigmoid_tile_init();
    for (uint32_t t = 0; t < 4u; ++t) sigmoid_tile(t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sg);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_sg);
    tile_regs_release();
    cb_pop_front(cb_g, 4);
    cb_push_back(cb_sg, 4);

    // 3d. tmp = o * inv_rms -> sq = tmp * ow -> y = sq * sg (BF16!)
    cb_wait_front(cb_sc1, 1);
    cb_reserve_back(cb_tmp, 4);
    reconfig_data_format(cb_o, cb_sc1);
    mul_init(cb_o, cb_sc1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_o, cb_sc1, t, 0, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_tmp);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_tmp);
    tile_regs_release();
    cb_pop_front(cb_o, 4);
    cb_pop_front(cb_sc1, 1);
    cb_push_back(cb_tmp, 4);

    cb_wait_front(cb_tmp, 4);
    cb_reserve_back(cb_sq, 4);
    reconfig_data_format(cb_tmp, cb_ow);
    mul_init(cb_tmp, cb_ow);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_tmp, cb_ow, t, t, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sq);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_sq);
    tile_regs_release();
    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_ow, 4);
    cb_push_back(cb_sq, 4);

    cb_wait_front(cb_sq, 4);
    cb_wait_front(cb_sg, 4);
    cb_reserve_back(cb_y, 4);
    reconfig_data_format(cb_sq, cb_sg);
    mul_init(cb_sq, cb_sg);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_sq, cb_sg, t, t, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_y);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_y);
    tile_regs_release();
    cb_pop_front(cb_sq, 4);
    cb_pop_front(cb_sg, 4);
    cb_push_back(cb_y, 4);
}
