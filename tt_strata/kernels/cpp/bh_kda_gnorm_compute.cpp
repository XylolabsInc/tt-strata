// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore H_loc-core L1 KDA Gated RMSNorm COMPUTE (TRISC) — 100% HARDWARE FPU/SFPU, 4-tile batched!
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(0);
    constexpr uint32_t INV_128  = 0x3C000000u;  // 1/128 = 0.0078125f

    constexpr uint32_t cb_o   = 0;   // 4 FP32
    constexpr uint32_t cb_g   = 1;   // 4 BF16
    constexpr uint32_t cb_w   = 2;   // 4 BF16
    constexpr uint32_t cb_c   = 3;   // 2 FP32 (0=ones32_col0, 1=ones32_row0)
    constexpr uint32_t cb_sq  = 16;  // 4 FP32 (reused for o_norm)
    constexpr uint32_t cb_tmp = 17;  // 1 FP32 scalar
    constexpr uint32_t cb_sg  = 21;  // 4 FP32 sigmoid(g)
    constexpr uint32_t cb_inv = 18;  // 1 FP32 (inv_rms broadcast row 0)
    constexpr uint32_t cb_y   = 19;  // 4 BF16 output
    constexpr uint32_t cb_ow  = 20;  // 4 FP32 o*inv*w (dedicated TRISC CB!)

    compute_kernel_hw_startup(cb_o, cb_o, cb_sq);
    cb_wait_front(cb_o, 4);
    cb_wait_front(cb_c, 2);

    // 1. sq[0..3] = o[0..3]^2 in ONE batch!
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

    // 2. inv_rms = rsqrt(sum(sq)/128 + eps) at [0,0]
    cb_wait_front(cb_sq, 4);
    cb_reserve_back(cb_tmp, 1);
    reconfig_data_format(cb_sq, cb_c);
    matmul_init(cb_sq, cb_c, 0);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) matmul_tiles(cb_sq, cb_c, t, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_128);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_tmp);
    pack_tile(0, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 1);
    cb_pop_front(cb_sq, 4);

    // 3. Broadcast inv_rms across row 0 -> cb_inv
    cb_wait_front(cb_tmp, 1);
    cb_reserve_back(cb_inv, 1);
    reconfig_data_format(cb_tmp, cb_c);
    matmul_init(cb_tmp, cb_c, 0);
    tile_regs_acquire();
    matmul_tiles(cb_tmp, cb_c, 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_inv);
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_c, 2);

    // 4a. cb_sq[0..3] = o[0..3] * inv_rms (4-tile FPU batch)
    cb_wait_front(cb_inv, 1);
    cb_reserve_back(cb_sq, 4);
    reconfig_data_format(cb_o, cb_inv);
    mul_init(cb_o, cb_inv);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_o, cb_inv, t, 0, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sq);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 4);
    cb_pop_front(cb_o, 4);
    cb_pop_front(cb_inv, 1);

    // 4b. cb_sg[0..3] = sigmoid(g[0..3]) (4-tile SFPU batch)
    cb_wait_front(cb_g, 4);
    cb_reserve_back(cb_sg, 4);
    reconfig_data_format_srca(cb_g);
    copy_init(cb_g);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) copy_tile(cb_g, t, t);
    sigmoid_tile_init<false>();
    for (uint32_t t = 0; t < 4u; ++t) sigmoid_tile<VectorMode::R, false, true, 2>(t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sg);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_sg);
    tile_regs_release();
    cb_push_back(cb_sg, 4);
    cb_pop_front(cb_g, 4);

    // 4c. cb_ow[0..3] = cb_sq * w (4-tile FPU batch)
    cb_wait_front(cb_sq, 4);
    cb_wait_front(cb_w, 4);
    cb_reserve_back(cb_ow, 4);
    reconfig_data_format(cb_sq, cb_w);
    mul_init(cb_sq, cb_w);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_sq, cb_w, t, t, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_ow);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_ow);
    tile_regs_release();
    cb_push_back(cb_ow, 4);
    cb_pop_front(cb_sq, 4);
    cb_pop_front(cb_w, 4);

    // 4d. cb_y[0..3] = bf16(cb_ow * cb_tmp) = bf16(o * inv_rms * w * sigmoid(g))
    cb_wait_front(cb_ow, 4);
    cb_wait_front(cb_sg, 4);
    cb_reserve_back(cb_y, 4);
    reconfig_data_format(cb_ow, cb_sg);
    mul_init(cb_ow, cb_sg);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_ow, cb_sg, t, t, t);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_y);
    for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_y);
    tile_regs_release();
    cb_push_back(cb_y, 4);
    cb_pop_front(cb_ow, 4);
    cb_pop_front(cb_sg, 4);
}
