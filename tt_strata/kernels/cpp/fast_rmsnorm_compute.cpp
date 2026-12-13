// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Compute of dense_reader/fast_rmsnorm.py: squares NP0+NP1 packed BF16 tiles from reader/writer
// in FP32, reduces row+column sums via matmul_tiles with cb_one, computes rsqrt, and scales
// this core's own n_own tiles by inv_rms (* gamma_o) for NOUT=1..3 outputs in FP32.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_pack0 = 0, cb_xown = 1, cb_w = 2, cb_one = 4;
constexpr uint32_t cb_sq = 5, cb_rsum = 6, cb_f = 7, cb_res = 8, cb_pack1 = 9, cb_out = 16;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP0 = get_compile_time_arg_val(0);
    constexpr uint32_t NP1 = get_compile_time_arg_val(1);
    constexpr bool HAS_W = get_compile_time_arg_val(2) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(3) != 0;
    constexpr bool HAS_SCALAR = get_compile_time_arg_val(4) != 0;
    constexpr bool OUT_FP32 = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t NOUT = get_compile_time_arg_val(6);
    constexpr bool HAS_SCALAR1 = get_compile_time_arg_val(7) != 0;
    constexpr bool HAS_SCALAR2 = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t NP_TOT = NP0 + NP1;

    const uint32_t n_own = get_arg_val<uint32_t>(0);
    const uint32_t nd = (n_own + 31u) >> 5;
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(3);
    const uint32_t scalar1_bits = get_arg_val<uint32_t>(4);
    const uint32_t scalar2_bits = get_arg_val<uint32_t>(5);

    compute_kernel_hw_startup(cb_pack0, cb_pack0, cb_sq);
    cb_wait_front(cb_pack0, NP0);
    cb_wait_front(cb_one, 1);

    // 1. Squares of NP0 (+ NP1) packed tiles -> cb_sq (FP32)
    cb_reserve_back(cb_sq, NP_TOT);
    pack_reconfig_data_format(cb_sq);
    reconfig_data_format(cb_pack0, cb_pack0);
    mul_init(cb_pack0, cb_pack0);
    for (uint32_t p = 0; p < NP0; ++p) {
        tile_regs_acquire();
        mul_tiles(cb_pack0, cb_pack0, p, p, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_pop_front(cb_pack0, NP0);
    if constexpr (NP1 > 0) {
        cb_wait_front(cb_pack1, NP1);
        for (uint32_t p = 0; p < NP1; ++p) {
            tile_regs_acquire();
            mul_tiles(cb_pack1, cb_pack1, p, p, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
        }
        cb_pop_front(cb_pack1, NP1);
    }
    cb_push_back(cb_sq, NP_TOT);

    // 2. Row sums: sum_p (cb_sq[p] @ cb_one) -> cb_rsum (1 FP32 tile)
    cb_wait_front(cb_sq, NP_TOT);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < NP_TOT; ++p) {
        matmul_tiles(cb_sq, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_sq, NP_TOT);

    // 3. Column sum (total scalar sum in every element): cb_one @ cb_rsum -> inv_rms in cb_f (1 FP32 tile)
    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_k_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    cb_push_back(cb_f, 1);
    cb_pop_front(cb_rsum, 1);
    cb_pop_front(cb_one, 1);

    // 4. Scale own n_own tiles in FP32 for NOUT=1..3 outputs and round once to BF16 -> cb_out
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_xown, nd);
    if constexpr (HAS_W) {
        cb_wait_front(cb_w, NOUT * nd);
    }
    if constexpr (HAS_RES) {
        cb_wait_front(cb_res, nd);
    }
    cb_reserve_back(cb_out, NOUT * nd);
    pack_reconfig_data_format(cb_out);
    for (uint32_t o = 0; o < NOUT; ++o) {
        const bool use_sc = (o == 0) ? HAS_SCALAR : ((o == 1) ? HAS_SCALAR1 : HAS_SCALAR2);
        const uint32_t sc_bits = (o == 0) ? scalar_bits : ((o == 1) ? scalar1_bits : scalar2_bits);
        for (uint32_t i = 0; i < nd; ++i) {
            tile_regs_acquire();
            load_cb(cb_xown, i, 0);
            load_cb(cb_f, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            if constexpr (HAS_W) {
                load_cb(cb_w, o * nd + i, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            }
            if constexpr (HAS_RES) {
                if (o == 0) {
                    binop_with_scalar_tile_init();
                    tk::round_full(0);
                    load_cb(cb_res, i, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            if (use_sc) {
                if constexpr (!OUT_FP32) {
                    binop_with_scalar_tile_init();
                    tk::round_full(0);
                }
                binop_with_scalar_tile_init();
                mul_unary_tile(0, sc_bits);
            }
            if constexpr (!OUT_FP32) {
                binop_with_scalar_tile_init();
                tk::round_full(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
    }
    cb_push_back(cb_out, NOUT * nd);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_xown, nd);
    if constexpr (HAS_W) {
        cb_pop_front(cb_w, NOUT * nd);
    }
    if constexpr (HAS_RES) {
        cb_pop_front(cb_res, nd);
    }
}
