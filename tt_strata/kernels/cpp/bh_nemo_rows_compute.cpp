// SPDX-License-Identifier: Apache-2.0
#if defined(NEMO_BETA) || defined(NEMO_DECAY)
#define INP_FLOAT32 1
#endif
#include "dense_ops.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#if defined(NEMO_DECAY)
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/exp.h"
#endif

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 0, 16);
    cb_reserve_back(16, n);
#ifdef NEMO_DECAY
    constexpr uint32_t count = 3;
#else
    const uint32_t count = n;
#endif
    cb_wait_front(0, count);
    tile_regs_acquire();
    reconfig_data_format_srca(0);
    copy_init(0);
    for (uint32_t i = 0; i < count; ++i) copy_tile(0, i, i);
#ifdef NEMO_DECAY
    // All three FP32 operands are already in Dst. No FPU reload between SFPU ops.
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile<true>(0, 0x3f800000u, 0x3f800000u, 0x41a00000u);
    mul_binary_tile_init();
    mul_binary_tile(2, 0, 2);
    if constexpr (get_compile_time_arg_val(0)) {
        clamp_tile_init();
        clamp_tile(2, get_compile_time_arg_val(1), 0x7f800000u);
    }
    exp_tile_init();
    exp_tile(2);
#elif defined(NEMO_BETA)
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false, true>(0);
#endif
    tile_regs_commit();
    tile_regs_wait();
#ifdef NEMO_DECAY
    pack_tile(2, 16);
#else
    for (uint32_t i = 0; i < n; ++i) pack_tile(i, 16);
#endif
    tile_regs_release();
    cb_pop_front(0, count);
    cb_push_back(16, n);
}
