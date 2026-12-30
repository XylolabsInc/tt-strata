// SPDX-License-Identifier: Apache-2.0
#define INP_FLOAT32 1
#include "dense_ops.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

namespace {
ALWI void load_one(uint32_t cb, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, 0, dst);
}

ALWI void finish_one(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_tile(0, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}
}

void kernel_main() {
    constexpr bool gated = get_compile_time_arg_val(0) == 2;
    constexpr uint32_t inv_width = get_compile_time_arg_val(1);
    constexpr uint32_t eps = get_compile_time_arg_val(2);
    constexpr uint32_t x = 0, gate = 1, gamma = 2, ones = 3, sq = 4, rows = 5, inv = 6, out = 16;
    constexpr uint32_t z = gated ? 7 : x;

    compute_kernel_hw_startup(x, x, sq);
    cb_wait_front(x, 1);
    if constexpr (gated) {
        cb_wait_front(gate, 1);
        cb_reserve_back(z, 1);
        tile_regs_acquire();
        load_one(x, 1);
        load_one(gate, 0);
        silu_tile_init();
        silu_tile(0);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        finish_one(z);
        cb_pop_front(x, 1);
        cb_pop_front(gate, 1);
        cb_wait_front(z, 1);
    }
    cb_reserve_back(sq, 1);
    tile_regs_acquire();
    load_one(z, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    finish_one(sq);

    // As in fast_rmsnorm_compute, two dots broadcast the sum to every lane.
    cb_wait_front(sq, 1);
    cb_wait_front(ones, 1);
    cb_reserve_back(rows, 1);
    reconfig_data_format(ones, sq);
    matmul_init(sq, ones, 0);
    tile_regs_acquire();
    matmul_tiles(sq, ones, 0, 0, 0);
    finish_one(rows);
    cb_pop_front(sq, 1);

    cb_wait_front(rows, 1);
    cb_reserve_back(inv, 1);
    reconfig_data_format(rows, ones);
    matmul_init(ones, rows, 0);
    tile_regs_acquire();
    matmul_tiles(ones, rows, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_width);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    finish_one(inv);
    cb_pop_front(rows, 1);
    cb_pop_front(ones, 1);

    cb_wait_front(inv, 1);
    if constexpr (gated) cb_wait_front(gamma, 1);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    load_one(z, 0);
    load_one(inv, 1);
    if constexpr (gated) load_one(gamma, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    if constexpr (gated) mul_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    finish_one(out);
    cb_pop_front(z, 1);
    cb_pop_front(inv, 1);
    if constexpr (gated) cb_pop_front(gamma, 1);
}
