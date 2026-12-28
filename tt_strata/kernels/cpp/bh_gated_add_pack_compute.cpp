// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Compute for 0-sem fused scalar-sigmoid-gated residual add + dense decode row pack:
//   out = round_bf16(yr + g * sh) on one 32x32 dense tile per core.

#pragma GCC optimize("O2")

#include "dense_ops.h"

void kernel_main() {
    constexpr uint32_t cb_yr = 0, cb_sh = 1, cb_g = 2, cb_out = 16;

    compute_kernel_hw_startup(cb_sh, cb_sh, cb_out);
    cb_wait_front(cb_yr, 1);
    cb_wait_front(cb_sh, 1);
    cb_wait_front(cb_g, 1);
    cb_reserve_back(cb_out, 1);

    tile_regs_acquire();
    reconfig_data_format_srca(cb_sh);
    copy_init(cb_sh);
    copy_tile(cb_sh, 0, 0);

    reconfig_data_format_srca(cb_g);
    copy_init(cb_g);
    copy_tile(cb_g, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);

    reconfig_data_format_srca(cb_yr);
    copy_init(cb_yr);
    copy_tile(cb_yr, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);

    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0, cb_out);
    tile_regs_release();

    cb_pop_front(cb_yr, 1);
    cb_pop_front(cb_sh, 1);
    cb_pop_front(cb_g, 1);
    cb_push_back(cb_out, 1);
}
