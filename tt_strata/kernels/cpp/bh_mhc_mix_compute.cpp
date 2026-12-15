// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore FPU Compute for MHC collapse (N_BRANCH=0), fused inject (N_BRANCH=1),
// and fused 4-chip reduce4 + inject (N_BRANCH=4: comb_t @ hyper + sum_r post_col @ y_r).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t N_BRANCH = get_compile_time_arg_val(0);
    const uint32_t n_own = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_a = 0, cb_h = 1, cb_out = 16;
    constexpr uint32_t NA = (N_BRANCH > 0u) ? 2u : 1u;
    constexpr uint32_t NH = 1u + N_BRANCH;

    compute_kernel_hw_startup(cb_h, cb_a, cb_out);
    matmul_init(cb_a, cb_h, 0);
    cb_wait_front(cb_a, NA);

    for (uint32_t i = 0; i < n_own; ++i) {
        cb_wait_front(cb_h, NH);
        tile_regs_acquire();
        matmul_tiles(cb_a, cb_h, 0, 0, 0);
        if constexpr (N_BRANCH > 0u) {
            for (uint32_t r = 0; r < N_BRANCH; ++r) {
                matmul_tiles(cb_a, cb_h, 1, 1u + r, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
        cb_pop_front(cb_h, NH);
    }
    cb_pop_front(cb_a, NA);
}
