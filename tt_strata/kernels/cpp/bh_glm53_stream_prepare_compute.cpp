// SPDX-License-Identifier: Apache-2.0
#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "bh_glm53_stream_prepare.h"

using namespace stream_prepare;

#if defined(STREAM_WORKER_COMPUTE) || defined(STREAM_PROJECT_COMPUTE)
#define kernel_main project_partial
#include "bh_mhc_proj_partial_compute.cpp"
#undef kernel_main
#endif

#if defined(STREAM_PROJECT_COMPUTE)
void kernel_main() {
    project_partial();
}
#elif defined(STREAM_WORKER_COMPUTE) || defined(STREAM_COLLAPSE_COMPUTE)

inline void load_tile(uint32_t cb, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, 0, dst);
}

void kernel_main() {
#if defined(STREAM_WORKER_COMPUTE)
    project_partial();

    cb_wait_front(cb_pre, 1);
    reconfig_data_format(cb_hyper, cb_pre);
    matmul_init(cb_pre, cb_hyper, 0);
    pack_reconfig_data_format(cb_collapsed);
#else
    // Independent worker. Configure the BF16 matmul during projection.
    compute_kernel_hw_startup(cb_hyper, cb_pre, cb_collapsed);
    matmul_init(cb_pre, cb_hyper, 0);
    cb_wait_front(cb_pre, 1);
#endif
    for (uint32_t j = 0; j < span; ++j) {
        cb_wait_front(cb_hyper, 1);
        cb_reserve_back(cb_collapsed, 1);
        tile_regs_acquire();
        matmul_tiles(cb_pre, cb_hyper, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_collapsed);
        tile_regs_release();
        cb_push_back(cb_collapsed, 1);
        cb_pop_front(cb_hyper, 1);
    }
    cb_pop_front(cb_pre, 1);

    cb_wait_front(cb_inv, 1);
    cb_wait_front(cb_local, 1);
    cb_wait_front(cb_gamma, 1);
    cb_reserve_back(cb_normalized, 1);
    pack_reconfig_data_format(cb_normalized);
    tile_regs_acquire();
    load_tile(cb_local, 0);
    load_tile(cb_gamma, 2);
    load_tile(cb_inv, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_normalized);
    tile_regs_release();
    cb_push_back(cb_normalized, 1);
    cb_pop_front(cb_gamma, 1);
    cb_pop_front(cb_local, 1);
    cb_pop_front(cb_inv, 1);
}
#elif defined(STREAM_RMS_COMPUTE)
void kernel_main() {
    constexpr uint32_t tiles = width_tiles / 32;
    constexpr uint32_t eps = get_compile_time_arg_val(0);
    constexpr uint32_t inv_width = 0x39800000u;  // 1 / 4096
    compute_kernel_hw_startup(cb_mail, cb_mail, cb_rms_square);

    cb_wait_front(cb_mail, tiles);
    cb_wait_front(cb_one, 1);
    cb_reserve_back(cb_rms_square, tiles);
    mul_init(cb_mail, cb_mail);
    for (uint32_t p = 0; p < tiles; ++p) {
        tile_regs_acquire();
        mul_tiles(cb_mail, cb_mail, p, p, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rms_square);
        tile_regs_release();
    }
    cb_pop_front(cb_mail, tiles);
    cb_push_back(cb_rms_square, tiles);

    cb_wait_front(cb_rms_square, tiles);
    cb_reserve_back(cb_rms_rows, 1);
    pack_reconfig_data_format(cb_rms_rows);
    reconfig_data_format(cb_one, cb_rms_square);
    matmul_init(cb_rms_square, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < tiles; ++p) {
        matmul_tiles(cb_rms_square, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rms_rows);
    tile_regs_release();
    cb_push_back(cb_rms_rows, 1);
    cb_pop_front(cb_rms_square, tiles);

    cb_wait_front(cb_rms_rows, 1);
    cb_reserve_back(cb_rms_inv, 1);
    pack_reconfig_data_format(cb_rms_inv);
    reconfig_data_format(cb_rms_rows, cb_one);
    matmul_init(cb_one, cb_rms_rows, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rms_rows, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_width);
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rms_inv);
    tile_regs_release();
    cb_push_back(cb_rms_inv, 1);
    cb_pop_front(cb_rms_rows, 1);
    cb_pop_front(cb_one, 1);
}
#endif
