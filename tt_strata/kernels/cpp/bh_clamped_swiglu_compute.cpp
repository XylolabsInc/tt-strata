// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Fused clamped SwiGLU compute for a gate/up row.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
template <uint32_t LIM_BITS>
inline void bh_clamp_gu_face() {
    constexpr uint T = 32;
    const sfpi::vFloat lim = sfpi::as<sfpi::vFloat>(sfpi::vInt(LIM_BITS));
    const sfpi::vFloat nlim = sfpi::setsgn(lim, 1);
#pragma GCC unroll 2
    for (int d = 0; d < 2; ++d) {
        sfpi::vFloat g0 = sfpi::dst_reg[0];
        sfpi::vFloat u0 = sfpi::dst_reg[1 * T];
        sfpi::dst_reg[0] = sfpi::min(g0, lim);
        sfpi::dst_reg[1 * T] = sfpi::clamp(u0, nlim, lim);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t LIM_BITS = get_compile_time_arg_val(0);
    constexpr bool CLAMP_AFTER_SILU = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t cb_g = 0, cb_u = 1, cb_out = 16;
    compute_kernel_hw_startup(cb_g, cb_u, cb_out);
    cb_wait_front(cb_g, 1);
    cb_wait_front(cb_u, 1);
    cb_reserve_back(cb_out, 1);
    copy_init(cb_g);
    tile_regs_acquire();
    copy_tile(cb_g, 0, 0);
    copy_tile(cb_u, 0, 1);
    if constexpr (LIM_BITS != 0u && !CLAMP_AFTER_SILU) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::bh_clamp_gu_face<LIM_BITS>, 0, ckernel::VectorMode::R)));
    }
    silu_tile_init();
    silu_tile(0);
    if constexpr (LIM_BITS != 0u && CLAMP_AFTER_SILU) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::bh_clamp_gu_face<LIM_BITS>, 0, ckernel::VectorMode::R)));
    }
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_pop_front(cb_g, 1);
    cb_pop_front(cb_u, 1);
    cb_push_back(cb_out, 1);
}
