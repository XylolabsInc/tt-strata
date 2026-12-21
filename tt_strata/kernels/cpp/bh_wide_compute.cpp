// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#include "dense_ops.h"

// TTNN rounds scalar products to nearest even. Packing a raw FP32 product
// directly can break ties differently. Sums use the normal FPU and packer.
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
}
#endif

ALWI void round_output(uint32_t tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, wide_bf16_rne, (DST_ACCUM_MODE, 8), tile, VectorMode::RC));
}

// Match the separate FPU mul/add operations, including BF16 packing between them.
template <uint32_t Count>
ALWI void publish(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < Count; ++s) pack_tile(s, cb);
    tile_regs_release();
    cb_push_back(cb, Count);
}

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t inputs = write ? 4 : 3;
    constexpr uint32_t factors = write ? 6 : 3;
    constexpr uint32_t outputs = write ? 3 : 1;
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 1, 16);
    cb_wait_front(1, factors);
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, inputs);
        cb_reserve_back(2, factors);
        mul_bcast_scalar_init(0, 1);
        tile_regs_acquire();
        for (uint32_t s = 0; s < factors; ++s) {
            mul_tiles_bcast_scalar(0, 1, s < 3 ? s : 3, s, s);
        }
        for (uint32_t s = 0; s < factors; ++s) round_output(s);
        publish<factors>(2);
        cb_pop_front(0, inputs);
        cb_wait_front(2, factors);
        cb_reserve_back(16, outputs);
        add_init(2, 2);
        if constexpr (write) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < 3; ++s) add_tiles(2, 2, s, s + 3, s);
            publish<3>(16);
        } else {
            cb_reserve_back(3, 1);
            tile_regs_acquire();
            add_tiles(2, 2, 0, 1, 0);
            publish<1>(3);
            cb_wait_front(3, 1);
            add_init(3, 2);
            tile_regs_acquire();
            add_tiles(3, 2, 0, 2, 0);
            publish<1>(16);
            cb_pop_front(3, 1);
        }
        cb_pop_front(2, factors);
    }
    cb_pop_front(1, factors);
}
