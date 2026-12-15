// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Dual-NOC zero-copy Fused Reduce4 + Residual Add + RMSNorm Compute.
// Uses FPU add_tiles for y0+y1 and y2+y3, pipelines cb_out_x immediately after my_pt,
// and scales only 1 dense tile (my_pt) for h_norm!

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_y0 = 0, cb_y1 = 1, cb_x = 2;
constexpr uint32_t cb_y2 = 3, cb_y3 = 4, cb_w = 5, cb_one = 6;
constexpr uint32_t cb_sq = 7, cb_rsum = 8, cb_f = 9, cb_xnew = 10;
constexpr uint32_t cb_out_x = 16, cb_out_h = 17;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);

    const uint32_t my_pt = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup(cb_y0, cb_y1, cb_sq);

    cb_wait_front(cb_y0, NP);
    cb_wait_front(cb_y1, NP);
    cb_wait_front(cb_x, NP);
    cb_wait_front(cb_y2, NP);
    cb_wait_front(cb_y3, NP);

    cb_reserve_back(cb_sq, NP);
    cb_reserve_back(cb_out_x, 1);
    cb_reserve_back(cb_xnew, 1);

    // 1. x_new[p] = y0[p] + y1[p] + y2[p] + y3[p] + x_res[p] -> round BF16 -> square FP32
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        reconfig_data_format(cb_y0, cb_y1);
        add_init(cb_y0, cb_y1, false);
        add_tiles(cb_y0, cb_y1, p, p, 0);
        reconfig_data_format(cb_y2, cb_y3);
        add_init(cb_y2, cb_y3, true);
        add_tiles(cb_y2, cb_y3, p, p, 0);
        load_cb(cb_x, p, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tk::round_full(0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        if (p == my_pt) {
            pack_reconfig_data_format(cb_out_x);
            pack_tile(0, cb_out_x);
            pack_tile(0, cb_xnew);
        }
        tile_regs_release();
        if (p == my_pt) {
            cb_push_back(cb_out_x, 1);
            cb_push_back(cb_xnew, 1);
        }
    }
    cb_push_back(cb_sq, NP);
    cb_pop_front(cb_y0, NP);
    cb_pop_front(cb_y1, NP);
    cb_pop_front(cb_x, NP);
    cb_pop_front(cb_y2, NP);
    cb_pop_front(cb_y3, NP);

    // 2. Row sums: sum_p (cb_sq[p] @ cb_one) -> cb_rsum
    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_sq, NP);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);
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

    // 3. Column sum -> inv_rms in cb_f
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

    // 4. Single dense tile my_pt: h_norm = cb_xnew * cb_f * cb_w -> cb_out_h
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_xnew, 1);
    cb_wait_front(cb_w, 1);
    cb_reserve_back(cb_out_h, 1);
    pack_reconfig_data_format(cb_out_h);
    tile_regs_acquire();
    load_cb(cb_xnew, 0, 0);
    load_cb(cb_f, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_w, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_h);
    tile_regs_release();
    cb_push_back(cb_out_h, 1);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_xnew, 1);
    cb_pop_front(cb_w, 1);
}
