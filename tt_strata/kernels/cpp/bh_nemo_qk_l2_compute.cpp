// SPDX-License-Identifier: Apache-2.0
#include "dense_ops.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t eps = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 1, 16);
    cb_wait_front(0, 4);
    cb_wait_front(1, 1);
    cb_reserve_back(16, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(1);
    copy_init(1);
    copy_tile(1, 0, 4);
    binop_with_scalar_tile_init();
    add_unary_tile(4, eps);
    rsqrt_tile_init();
    rsqrt_tile(4);
    reconfig_data_format_srca(0);
    copy_init(0);
    for (uint32_t i = 0; i < 4; ++i) copy_tile(0, i, i);
    mul_binary_tile_init();
    for (uint32_t i = 0; i < 4; ++i) mul_binary_tile(i, 4, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4; ++i) pack_tile(i, 16);
    tile_regs_release();
    cb_push_back(16, 4);
    cb_pop_front(0, 4);
    cb_pop_front(1, 1);
}
