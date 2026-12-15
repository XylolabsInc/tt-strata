// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 1-core TRISC Compute: FPU partial reduce + rsqrt + scale/bias + SFPU sigmoid & exp!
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

void kernel_main() {
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(0);
    constexpr uint32_t cb_part = 0, cb_one = 1, cb_bcast = 2, cb_scale = 3, cb_bias = 4;
    constexpr uint32_t cb_sum = 16, cb_inv = 17, cb_norm = 18, cb_sig = 21, cb_exp = 22;

    compute_kernel_hw_startup(cb_part, cb_one, cb_sum);

    // 1) cb_sum = cb_one @ cb_part (sums 16 partial rows in FP32!)
    cb_wait_front(cb_part, 1);
    cb_wait_front(cb_one, 1);
    matmul_init(cb_one, cb_part, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_part, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sum, 1);
    pack_tile(0, cb_sum);
    cb_push_back(cb_sum, 1);
    tile_regs_release();
    cb_pop_front(cb_part, 1);
    cb_pop_front(cb_one, 1);

    // 2) cb_inv = rsqrt(cb_sum @ cb_bcast + rms_eps)
    cb_wait_front(cb_sum, 1);
    cb_wait_front(cb_bcast, 1);
    matmul_init(cb_sum, cb_bcast, 0);
    tile_regs_acquire();
    matmul_tiles(cb_sum, cb_bcast, 0, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_inv, 1);
    pack_tile(0, cb_inv);
    cb_push_back(cb_inv, 1);
    tile_regs_release();
    cb_pop_front(cb_bcast, 1);

    // 3) cb_norm = cb_sum * cb_inv
    cb_wait_front(cb_inv, 1);
    mul_init(cb_sum, cb_inv);
    tile_regs_acquire();
    mul_tiles(cb_sum, cb_inv, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_norm, 1);
    pack_tile(0, cb_norm);
    cb_push_back(cb_norm, 1);
    tile_regs_release();
    cb_pop_front(cb_sum, 1);
    cb_pop_front(cb_inv, 1);

    // 4) Single fused 24-bit FP32 Dest pass: z = norm * scale + bias -> Dst 2 = sigmoid(z), Dst 3 = exp(z)!
    cb_wait_front(cb_norm, 1);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_bias, 1);
    copy_init(cb_norm);
    tile_regs_acquire();
    copy_tile(cb_norm, 0, 0);
    copy_tile(cb_scale, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    copy_tile(cb_bias, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);
    add_binary_tile(0, 1, 3);
    sigmoid_tile_init();
    sigmoid_tile(2);
    exp_tile_init();
    exp_tile(3);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_sig, 1);
    cb_reserve_back(cb_exp, 1);
    pack_tile(2, cb_sig);
    pack_tile(3, cb_exp);
    cb_push_back(cb_sig, 1);
    cb_push_back(cb_exp, 1);
    tile_regs_release();
    cb_pop_front(cb_norm, 1);
    cb_pop_front(cb_scale, 1);
    cb_pop_front(cb_bias, 1);
}
