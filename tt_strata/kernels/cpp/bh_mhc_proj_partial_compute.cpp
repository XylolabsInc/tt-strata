// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore FPU Compute for GLM-5.3 algebraic MHC (proj_partial[0..31] + partial_sum_sq).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t N_TILES = get_compile_time_arg_val(0);  // HC * K_PER = 32
    constexpr uint32_t cb_h = 0, cb_w = 1, cb_hpack = 2, cb_one = 3;
    constexpr uint32_t cb_sq = 5, cb_rsum = 6, cb_proj = 16, cb_ssq = 17;

    // 1. Compute partial_sum_sq from cb_hpack (1 tile = all 32 vectors!) while W_fn streams in!
    compute_kernel_hw_startup(cb_hpack, cb_hpack, cb_sq);
    cb_wait_front(cb_hpack, 1);
    cb_wait_front(cb_one, 1);

    copy_init(cb_hpack);
    tile_regs_acquire();
    copy_tile(cb_hpack, 0, 0);
    copy_tile(cb_hpack, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sq, 1);
    pack_tile(0, cb_sq);
    cb_push_back(cb_sq, 1);
    tile_regs_release();
    cb_pop_front(cb_hpack, 1);

    cb_wait_front(cb_sq, 1);
    reconfig_data_format(cb_one, cb_sq);
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    matmul_tiles(cb_sq, cb_one, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    pack_tile(0, cb_rsum);
    cb_push_back(cb_rsum, 1);
    tile_regs_release();
    cb_pop_front(cb_sq, 1);

    cb_wait_front(cb_rsum, 1);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_ssq, 1);
    pack_reconfig_data_format(cb_ssq);
    pack_tile(0, cb_ssq);
    cb_push_back(cb_ssq, 1);
    tile_regs_release();
    cb_pop_front(cb_rsum, 1);
    cb_pop_front(cb_one, 1);

    // 2. Accumulate proj_partial = sum_{t=0..N_TILES-1} cb_h[t] @ cb_w[t] in FP32 Dst reg 0!
    reconfig_data_format(cb_w, cb_h);
    matmul_init(cb_h, cb_w, 0);
    pack_reconfig_data_format(cb_proj);
    tile_regs_acquire();
    for (uint32_t t = 0; t < N_TILES; t += 4u) {
        cb_wait_front(cb_h, 4);
        cb_wait_front(cb_w, 4);
        for (uint32_t u = 0; u < 4u; ++u) {
            matmul_tiles(cb_h, cb_w, u, u, 0);
        }
        cb_pop_front(cb_h, 4);
        cb_pop_front(cb_w, 4);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_proj, 1);
    pack_tile(0, cb_proj);
    cb_push_back(cb_proj, 1);
    tile_regs_release();
}
