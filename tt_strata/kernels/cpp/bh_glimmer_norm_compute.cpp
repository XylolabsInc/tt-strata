// SPDX-License-Identifier: Apache-2.0
#include "dense_ops.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t cb_y01 = 0, cb_y23 = 1, cb_res = 2, cb_post = 3, cb_pre = 4, cb_one = 5;
constexpr uint32_t cb_sum = 6, cb_x = 7, cb_sq = 8, cb_rsum = 9, cb_factor = 10;
constexpr uint32_t cb_out_x = 16, cb_out_h = 17;
constexpr uint32_t np = get_compile_time_arg_val(0);

ALWI void load_tile(uint32_t cb, uint32_t page, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, page, dst);
}

ALWI void rms_factor(uint32_t input, uint32_t eps, uint32_t inv_width) {
    cb_wait_front(input, np);
    cb_reserve_back(cb_sq, np);
    pack_reconfig_data_format(cb_sq);
    reconfig_data_format(input, input);
    mul_init(input, input);
    for (uint32_t p = 0; p < np; ++p) {
        tile_regs_acquire();
        mul_tiles(input, input, p, p, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, np);

    cb_wait_front(cb_sq, np);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < np; ++p) {
        matmul_tiles(cb_sq, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_sq, np);

    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_factor, 1);
    pack_reconfig_data_format(cb_factor);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_width);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_factor);
    tile_regs_release();
    cb_push_back(cb_factor, 1);
    cb_pop_front(cb_rsum, 1);
}

#ifndef GLIMMER_NORM_TILES_COMPUTE
void kernel_main() {
    const uint32_t my_page = get_arg_val<uint32_t>(0);
    const bool write_residual = get_arg_val<uint32_t>(1) != 0;
    const uint32_t post_eps = get_arg_val<uint32_t>(2);
    const uint32_t next_eps = get_arg_val<uint32_t>(3);
    const uint32_t inv_width = get_arg_val<uint32_t>(4);

    compute_kernel_hw_startup(cb_y01, cb_y01, cb_sum);
    cb_wait_front(cb_y01, 2 * np);
    cb_wait_front(cb_y23, 2 * np);
    cb_reserve_back(cb_sum, np);
    pack_reconfig_data_format(cb_sum);
    for (uint32_t p = 0; p < np; ++p) {
        tile_regs_acquire();
        reconfig_data_format(cb_y01, cb_y01);
        add_init(cb_y01, cb_y01, false);
        add_tiles(cb_y01, cb_y01, p, np + p, 0);
        reconfig_data_format(cb_y23, cb_y23);
        add_init(cb_y23, cb_y23, true);
        add_tiles(cb_y23, cb_y23, p, np + p, 0);
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sum);
        tile_regs_release();
    }
    cb_push_back(cb_sum, np);
    cb_pop_front(cb_y01, 2 * np);
    cb_pop_front(cb_y23, 2 * np);

    cb_wait_front(cb_one, 1);
    rms_factor(cb_sum, post_eps, inv_width);
    cb_wait_front(cb_factor, 1);
    cb_wait_front(cb_post, np);
    cb_wait_front(cb_res, np);
    cb_reserve_back(cb_x, np);
    if (write_residual) {
        cb_reserve_back(cb_out_x, 1);
    }
    pack_reconfig_data_format(cb_x);
    for (uint32_t p = 0; p < np; ++p) {
        tile_regs_acquire();
        load_tile(cb_sum, p, 0);
        load_tile(cb_factor, 0, 1);
        load_tile(cb_post, p, 2);
        load_tile(cb_res, p, 3);
        // All copies target distinct Dst tiles and finish before any SFPU
        // instruction consumes them. cb_factor bypasses SrcA.
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(0, 2, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        add_binary_tile_init();
        add_binary_tile(0, 3, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x);
        if (write_residual && p == my_page) {
            pack_tile(0, cb_out_x);
        }
        tile_regs_release();
    }
    cb_push_back(cb_x, np);
    if (write_residual) {
        cb_push_back(cb_out_x, 1);
    }
    cb_pop_front(cb_sum, np);
    cb_pop_front(cb_factor, 1);
    cb_pop_front(cb_post, np);
    cb_pop_front(cb_res, np);

    rms_factor(cb_x, next_eps, inv_width);
    cb_wait_front(cb_factor, 1);
    cb_wait_front(cb_pre, 1);
    cb_reserve_back(cb_out_h, 1);
    pack_reconfig_data_format(cb_out_h);
    tile_regs_acquire();
    load_tile(cb_x, my_page, 0);
    load_tile(cb_factor, 0, 1);
    load_tile(cb_pre, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_h);
    tile_regs_release();
    cb_push_back(cb_out_h, 1);

    cb_pop_front(cb_x, np);
    cb_pop_front(cb_factor, 1);
    cb_pop_front(cb_pre, 1);
    cb_pop_front(cb_one, 1);
}
#else
ALWI void reduce_tile_ssq(uint32_t cb_in, uint32_t cb_ssq_out) {
    cb_wait_front(cb_in, 1);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_in);
    matmul_init(cb_in, cb_one, 0);
    tile_regs_acquire();
    matmul_tiles(cb_in, cb_one, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_in, 1);

    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_ssq_out, 1);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_ssq_out);
    tile_regs_release();
    cb_push_back(cb_ssq_out, 1);
    cb_pop_front(cb_rsum, 1);
}

ALWI void reduce_all_factor(uint32_t cb_all, uint32_t eps, uint32_t inv_width) {
    cb_wait_front(cb_all, 1);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_all);
    matmul_init(cb_all, cb_one, 0);
    tile_regs_acquire();
    matmul_tiles(cb_all, cb_one, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_all, 1);

    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_factor, 1);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_width);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_factor);
    tile_regs_release();
    cb_push_back(cb_factor, 1);
    cb_pop_front(cb_rsum, 1);
}

void kernel_main() {
    constexpr uint32_t cb_ssq_post = 11, cb_all_post = 12, cb_ssq_next = 13, cb_all_next = 14;
    const uint32_t post_eps = get_arg_val<uint32_t>(0);
    const uint32_t next_eps = get_arg_val<uint32_t>(1);
    const uint32_t inv_width = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup(cb_y01, cb_y01, cb_sum);

    cb_wait_front(cb_y01, 2);
    cb_wait_front(cb_y23, 2);
    cb_reserve_back(cb_sum, 1);
    cb_reserve_back(cb_sq, 1);
    tile_regs_acquire();
    reconfig_data_format(cb_y01, cb_y01);
    add_init(cb_y01, cb_y01, false);
    add_tiles(cb_y01, cb_y01, 0, 1, 0);
    reconfig_data_format(cb_y23, cb_y23);
    add_init(cb_y23, cb_y23, true);
    add_tiles(cb_y23, cb_y23, 0, 1, 0);
    tk::round_full(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sum);
    pack_tile(0, cb_sum);
    pack_reconfig_data_format(cb_sq);
    pack_tile(1, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sum, 1);
    cb_push_back(cb_sq, 1);
    cb_pop_front(cb_y01, 2);
    cb_pop_front(cb_y23, 2);

    cb_wait_front(cb_one, 1);
    reduce_tile_ssq(cb_sq, cb_ssq_post);
    reduce_all_factor(cb_all_post, post_eps, inv_width);

    cb_wait_front(cb_sum, 1);
    cb_wait_front(cb_factor, 1);
    cb_wait_front(cb_post, 1);
    cb_wait_front(cb_res, 1);
    cb_reserve_back(cb_x, 1);
    cb_reserve_back(cb_out_x, 1);
    cb_reserve_back(cb_sq, 1);
    tile_regs_acquire();
    load_tile(cb_sum, 0, 0);
    load_tile(cb_factor, 0, 1);
    load_tile(cb_post, 0, 2);
    load_tile(cb_res, 0, 3);
    // All copies target distinct Dst tiles and finish before any SFPU
    // instruction consumes them. cb_factor bypasses SrcA.
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    add_binary_tile_init();
    add_binary_tile(0, 3, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_x);
    pack_tile(0, cb_x);
    pack_tile(0, cb_out_x);
    pack_reconfig_data_format(cb_sq);
    pack_tile(1, cb_sq);
    tile_regs_release();
    cb_push_back(cb_x, 1);
    cb_push_back(cb_out_x, 1);
    cb_push_back(cb_sq, 1);
    cb_pop_front(cb_sum, 1);
    cb_pop_front(cb_factor, 1);
    cb_pop_front(cb_post, 1);
    cb_pop_front(cb_res, 1);

    reduce_tile_ssq(cb_sq, cb_ssq_next);
    reduce_all_factor(cb_all_next, next_eps, inv_width);

    cb_wait_front(cb_x, 1);
    cb_wait_front(cb_factor, 1);
    cb_wait_front(cb_pre, 1);
    cb_reserve_back(cb_out_h, 1);
    pack_reconfig_data_format(cb_out_h);
    tile_regs_acquire();
    load_tile(cb_x, 0, 0);
    load_tile(cb_factor, 0, 1);
    load_tile(cb_pre, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_h);
    tile_regs_release();
    cb_push_back(cb_out_h, 1);

    cb_pop_front(cb_x, 1);
    cb_pop_front(cb_factor, 1);
    cb_pop_front(cb_pre, 1);
    cb_pop_front(cb_one, 1);
}
#endif
