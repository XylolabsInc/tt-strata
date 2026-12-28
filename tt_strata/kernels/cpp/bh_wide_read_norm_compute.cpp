// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "bh_wide_read_norm.h"

using namespace wide_read_norm;

#if defined(WIDE_RN_WORKER_COMPUTE)
// Match bh_wide_compute.cpp: round scalar products to nearest even BF16 before
// packing so ties break the same way as ttnn.multiply.
#if defined(TRISC_MATH)
#include "ckernel_sfpu_conversions.h"
namespace ckernel::sfpu {
template <bool FP32, int N>
inline void wide_bf16_rne() {
#pragma GCC unroll 8
    for (int i = 0; i < N; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = float32_to_bf16_rne(x);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

ALWI void round_wide_product(uint32_t tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, wide_bf16_rne, (DST_ACCUM_MODE, 8), tile, VectorMode::RC));
}

ALWI void load_tile(uint32_t cb, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, 0, dst);
}

void kernel_main() {
    constexpr uint32_t n_out = get_compile_time_arg_val(0);
    constexpr uint32_t n_factors = num_streams * n_out;

    compute_kernel_hw_startup(cb_s_in, cb_fac, cb_mul);
    cb_wait_front(cb_fac, n_factors);
    cb_wait_front(cb_s_in, num_streams);

    // 1. Weighted stream sum per branch in exact bh_wide_compute order:
    //    mix = bf16(bf16(bf16_rne(s0 * w0) + bf16_rne(s1 * w1)) + bf16_rne(s2 * w2))
    for (uint32_t b = 0; b < n_out; ++b) {
        const uint32_t f0 = num_streams * b;
        cb_reserve_back(cb_mul, num_streams);
        mul_bcast_scalar_init(cb_s_in, cb_fac);
        tile_regs_acquire();
        for (uint32_t s = 0; s < num_streams; ++s) {
            mul_tiles_bcast_scalar(cb_s_in, cb_fac, s, f0 + s, s);
        }
        for (uint32_t s = 0; s < num_streams; ++s) {
            round_wide_product(s);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < num_streams; ++s) {
            pack_tile(s, cb_mul);
        }
        tile_regs_release();
        cb_push_back(cb_mul, num_streams);

        cb_wait_front(cb_mul, num_streams);
        cb_reserve_back(cb_add, 1);
        add_init(cb_mul, cb_mul);
        tile_regs_acquire();
        add_tiles(cb_mul, cb_mul, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_add);
        tile_regs_release();
        cb_push_back(cb_add, 1);

        cb_wait_front(cb_add, 1);
        cb_reserve_back(cb_mix_send, 1);
        cb_reserve_back(cb_mix, 1);
        add_init(cb_add, cb_mul);
        tile_regs_acquire();
        add_tiles(cb_add, cb_mul, 0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mix_send);
        pack_tile(0, cb_mix);
        tile_regs_release();
        cb_push_back(cb_mix_send, 1);
        cb_push_back(cb_mix, 1);
        cb_pop_front(cb_add, 1);
        cb_pop_front(cb_mul, num_streams);
    }
    cb_pop_front(cb_s_in, num_streams);
    cb_pop_front(cb_fac, n_factors);

    // 2. Apply inv_rms and gamma in FP32 and round to BF16 (matches fast_rmsnorm).
    for (uint32_t b = 0; b < n_out; ++b) {
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_mix, 1);
        cb_wait_front(cb_gamma, 1);
        cb_reserve_back(cb_norm_out, 1);
        pack_reconfig_data_format(cb_norm_out);
        tile_regs_acquire();
        load_tile(cb_mix, 0);
        load_tile(cb_gamma, 2);
        load_tile(cb_inv, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(0, 2, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_norm_out);
        tile_regs_release();
        cb_push_back(cb_norm_out, 1);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_mix, 1);
        cb_pop_front(cb_gamma, 1);
    }
}
#elif defined(WIDE_RN_RMS_COMPUTE)
void kernel_main() {
    constexpr uint32_t np = get_compile_time_arg_val(0);
    const uint32_t eps = get_arg_val<uint32_t>(0);
    const uint32_t inv_width = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_mail, cb_mail, cb_rms_sq);

    cb_wait_front(cb_mail, np);
    cb_wait_front(cb_one, 1);
    cb_reserve_back(cb_rms_sq, np);
    mul_init(cb_mail, cb_mail);
    for (uint32_t p = 0; p < np; ++p) {
        tile_regs_acquire();
        mul_tiles(cb_mail, cb_mail, p, p, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rms_sq);
        tile_regs_release();
    }
    cb_pop_front(cb_mail, np);
    cb_push_back(cb_rms_sq, np);

    cb_wait_front(cb_rms_sq, np);
    cb_reserve_back(cb_rms_rows, 1);
    pack_reconfig_data_format(cb_rms_rows);
    reconfig_data_format(cb_one, cb_rms_sq);
    matmul_init(cb_rms_sq, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < np; ++p) {
        matmul_tiles(cb_rms_sq, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rms_rows);
    tile_regs_release();
    cb_push_back(cb_rms_rows, 1);
    cb_pop_front(cb_rms_sq, np);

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
