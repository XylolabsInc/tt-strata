// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore Fused (Reduce4 or Single) + Residual Add + RMSNorm Compute.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_xall = 0, cb_yall = 1, cb_xown = 2, cb_yown = 3, cb_w = 4, cb_one = 5;
constexpr uint32_t cb_sq = 7, cb_rsum = 8, cb_f = 9;
constexpr uint32_t cb_out_x = 16, cb_out_h = 17;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr uint32_t N_CHIPS = get_compile_time_arg_val(1);
    constexpr bool DO_NORM = get_compile_time_arg_val(2) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(3) != 0;

    const uint32_t n_own = get_arg_val<uint32_t>(0);
    const uint32_t nd = (n_own + 31u) >> 5;
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);

    if constexpr (!DO_NORM) {
        compute_kernel_hw_startup(cb_yown, cb_yown, cb_out_x);
        cb_wait_front(cb_yown, N_CHIPS * nd);
        if constexpr (HAS_RES) cb_wait_front(cb_xown, nd);
        cb_reserve_back(cb_out_x, nd);
        pack_reconfig_data_format(cb_out_x);
        for (uint32_t i = 0; i < nd; ++i) {
            tile_regs_acquire();
            if constexpr (N_CHIPS == 4u) {
                reconfig_data_format(cb_yown, cb_yown);
                add_init(cb_yown, cb_yown, false);
                add_tiles(cb_yown, cb_yown, i, nd + i, 0);
                add_init(cb_yown, cb_yown, true);
                add_tiles(cb_yown, cb_yown, 2u * nd + i, 3u * nd + i, 0);
                if constexpr (HAS_RES) {
                    load_cb(cb_xown, i, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            } else if constexpr (HAS_RES) {
                load_cb(cb_xown, i, 0);
                for (uint32_t c = 0; c < N_CHIPS; ++c) {
                    load_cb(cb_yown, c * nd + i, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            } else {
                load_cb(cb_yown, i, 0);
                for (uint32_t c = 1; c < N_CHIPS; ++c) {
                    load_cb(cb_yown, c * nd + i, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            tk::round_full(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out_x);
            tile_regs_release();
        }
        cb_push_back(cb_out_x, nd);
        cb_pop_front(cb_yown, N_CHIPS * nd);
        if constexpr (HAS_RES) cb_pop_front(cb_xown, nd);
        return;
    }

    compute_kernel_hw_startup(cb_yall, cb_yall, cb_sq);
    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_yall, N_CHIPS * NP);
    if constexpr (HAS_RES) cb_wait_front(cb_xall, NP);

    // 1. Reduce x_new[p] = x_res[p] + sum_c y[c, p], round to BF16, square in FP32 -> cb_sq[p]
    cb_reserve_back(cb_sq, NP);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        if constexpr (HAS_RES) {
            load_cb(cb_xall, p, 0);
            for (uint32_t c = 0; c < N_CHIPS; ++c) {
                load_cb(cb_yall, c * NP + p, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        } else {
            load_cb(cb_yall, p, 0);
            for (uint32_t c = 1; c < N_CHIPS; ++c) {
                load_cb(cb_yall, c * NP + p, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        tk::round_full(0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, NP);
    cb_pop_front(cb_yall, N_CHIPS * NP);
    if constexpr (HAS_RES) cb_pop_front(cb_xall, NP);

    // 2. Row sums: sum_p (cb_sq[p] @ cb_one) -> cb_rsum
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

    // 4. Own tiles: compute x_own (pack to cb_out_x) AND h_own = x_own * inv_rms * gamma (pack to cb_out_h)!
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_yown, N_CHIPS * nd);
    if constexpr (HAS_RES) cb_wait_front(cb_xown, nd);
    cb_wait_front(cb_w, nd);
    cb_reserve_back(cb_out_x, nd);
    cb_reserve_back(cb_out_h, nd);
    pack_reconfig_data_format(cb_out_x);

    for (uint32_t i = 0; i < nd; ++i) {
        tile_regs_acquire();
        if constexpr (HAS_RES) {
            load_cb(cb_xown, i, 0);
            for (uint32_t c = 0; c < N_CHIPS; ++c) {
                load_cb(cb_yown, c * nd + i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        } else {
            load_cb(cb_yown, i, 0);
            for (uint32_t c = 1; c < N_CHIPS; ++c) {
                load_cb(cb_yown, c * nd + i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        tk::round_full(0);
        // Save x_new in dst[2] while computing h_norm in dst[0] — pack BOTH in ONE tile_regs cycle!
        // Compute dst[2] = dst[0] * inv_rms * w so dst[0] stays x_new!
        load_cb(cb_f, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 2);
        load_cb(cb_w, i, 1);
        mul_binary_tile_init();
        mul_binary_tile(2, 1, 2);
        tk::round_full(2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out_x);
        pack_tile(2, cb_out_h);
        tile_regs_release();
    }

    cb_push_back(cb_out_x, nd);
    cb_push_back(cb_out_h, nd);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_yown, N_CHIPS * nd);
    if constexpr (HAS_RES) cb_pop_front(cb_xown, nd);
    cb_pop_front(cb_w, nd);
}
