// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of dense_reader/fast_rmsnorm.py: exact FP32 sum-of-squares reduction over NP packed
// 32x32 tiles via two HiFi4 matmuls with ones, rsqrt(sum / K + eps) in FP32 SFPU, then scales
// this core's own n_own tiles by inv_rms (* gamma) in FP32 and rounds once to BF16.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_pack = 0, cb_xown = 1, cb_w = 2, cb_one = 4;
constexpr uint32_t cb_sq = 5, cb_rsum = 6, cb_f = 7, cb_res = 8, cb_out = 16;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr bool HAS_W = get_compile_time_arg_val(1) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(2) != 0;
    constexpr bool HAS_SCALAR = get_compile_time_arg_val(3) != 0;
    constexpr bool OUT_FP32 = get_compile_time_arg_val(4) != 0;

    const uint32_t n_own = get_arg_val<uint32_t>(0);
    const uint32_t nd = (n_own + 31u) >> 5;
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(3);

    compute_kernel_hw_startup(cb_pack, cb_pack, cb_sq);
#ifdef STRATA_RMS_CLOSE
    cb_wait_front(18, 1);
    const uint32_t close = read_tile_value(18, 0, 0);
    cb_pop_front(18, 1);
    if (!close) return;
#endif
    cb_wait_front(cb_pack, NP);
    cb_wait_front(cb_one, 1);

    // 1. Squares of NP packed tiles -> cb_sq (FP32)
    cb_reserve_back(cb_sq, NP);
    pack_reconfig_data_format(cb_sq);
    reconfig_data_format(cb_pack, cb_pack);
    mul_init(cb_pack, cb_pack);
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        mul_tiles(cb_pack, cb_pack, p, p, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, NP);
    cb_pop_front(cb_pack, NP);

    // 2. Row sums: sum_p (cb_sq[p] @ cb_one) -> cb_rsum (1 FP32 tile)
    cb_wait_front(cb_sq, NP);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);  // matmul: in0 -> srcB, in1 -> srcA
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < NP; ++p) {
        matmul_tiles(cb_sq, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_sq, NP);

    // 3. Column sum (total scalar sum in every element): cb_one @ cb_rsum -> inv_rms in cb_f (1 FP32 tile)
    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);  // matmul: in0 (cb_one) -> srcB, in1 (cb_rsum) -> srcA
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

    // 4. Scale own n_own tiles in FP32 and round once to BF16 -> cb_out
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_xown, nd);
    if constexpr (HAS_W) {
        cb_wait_front(cb_w, nd);
    }
    if constexpr (HAS_RES) {
        cb_wait_front(cb_res, nd);
    }
    cb_reserve_back(cb_out, nd);
    pack_reconfig_data_format(cb_out);
    for (uint32_t i = 0; i < nd; ++i) {
        tile_regs_acquire();
        load_cb(cb_xown, i, 0);
        load_cb(cb_f, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        if constexpr (HAS_W) {
            load_cb(cb_w, i, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        if constexpr (HAS_RES) {
            // Round normalized branch to BF16 before residual add to match separate-op semantics bit-for-bit.
            binop_with_scalar_tile_init();
            tk::round_full(0);
            load_cb(cb_res, i, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        if constexpr (HAS_SCALAR) {
            if constexpr (!OUT_FP32) {
                binop_with_scalar_tile_init();
                tk::round_full(0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scalar_bits);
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
    cb_push_back(cb_out, nd);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_xown, nd);
    if constexpr (HAS_W) {
        cb_pop_front(cb_w, nd);
    }
    if constexpr (HAS_RES) {
        cb_pop_front(cb_res, nd);
    }
}
