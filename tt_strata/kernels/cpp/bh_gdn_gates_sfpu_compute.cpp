// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 1-core 0-semaphore hardware SFPU GDN gates:
//   gdec = a_neg * softplus(a + dt_bias)  (FP32 TILE)
//   beta = sigmoid(b)                     (FP32 TILE)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_dt = 2, cb_an = 3;
    constexpr uint32_t cb_gdec = 16, cb_beta = 17;

    compute_kernel_hw_startup(cb_a, cb_dt, cb_gdec);

    cb_wait_front(cb_a, 1);
    cb_wait_front(cb_dt, 1);
    cb_wait_front(cb_an, 1);
    cb_reserve_back(cb_gdec, 1);

    tile_regs_acquire();
    reconfig_data_format_srca(cb_a);
    copy_init(cb_a);
    copy_tile(cb_a, 0, 0);
    reconfig_data_format_srca(cb_a, cb_dt);
    copy_init(cb_dt);
    copy_tile(cb_dt, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init<true>();
    softplus_tile<true>(0, 0x3f800000u, 0x3f800000u, 0x41a00000u);
    reconfig_data_format_srca(cb_dt, cb_an);
    copy_init(cb_an);
    copy_tile(cb_an, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();

    tile_regs_wait();
    pack_reconfig_data_format(cb_gdec);
    pack_tile(0, cb_gdec);
    tile_regs_release();

    cb_pop_front(cb_a, 1);
    cb_pop_front(cb_dt, 1);
    cb_pop_front(cb_an, 1);
    cb_push_back(cb_gdec, 1);

    cb_wait_front(cb_b, 1);
    cb_reserve_back(cb_beta, 1);

    tile_regs_acquire();
    reconfig_data_format_srca(cb_an, cb_b);
    copy_init(cb_b);
    copy_tile(cb_b, 0, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false, true>(0);
    tile_regs_commit();

    tile_regs_wait();
    pack_reconfig_data_format(cb_beta);
    pack_tile(0, cb_beta);
    tile_regs_release();

    cb_pop_front(cb_b, 1);
    cb_push_back(cb_beta, 1);
}
