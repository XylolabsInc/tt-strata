// SPDX-License-Identifier: Apache-2.0
#define INP_FLOAT32 1
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

namespace {
ALWI void load(uint32_t cb, uint32_t first, uint32_t dst, uint32_t n) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) copy_tile(cb, first+t, dst+t);
}

// Keep the full precision copy for the next SFPU add, and an FPU source
// for the next dot. UnpackToDestFp32 is a per-CB property.
ALWI void reserve_state(uint32_t cb) {
    cb_reserve_back(cb, 4);
    cb_reserve_back(10, 4);
}

ALWI void save_state(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb);
    for (uint32_t t = 0; t < 4; ++t) pack_tile(t, 10);
    tile_regs_release();
    cb_push_back(cb, 4);
    cb_push_back(10, 4);
}

ALWI void finish(uint32_t cb, uint32_t count) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < count; ++t) pack_tile(t, cb);
    tile_regs_release();
    cb_push_back(cb, count);
}

ALWI void dot(uint32_t vec, uint32_t offset, uint32_t out) {
    cb_wait_front(10, 4);
    cb_reserve_back(out, 1);
    reconfig_data_format(10, vec);
    matmul_init(vec, 10, 0);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) matmul_tiles(vec, 10, offset+t, t, 0);
    finish(out, 1);
    cb_pop_front(10, 4);
}
}

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 8);
    cb_wait_front(0, 4);
    cb_wait_front(1, 1);
    reserve_state(8);
    tile_regs_acquire();
    load(0, 0, 0, 4);
    load(1, 0, 4, 1);
    mul_binary_tile_init();
    for (uint32_t t = 0; t < 4; ++t) mul_binary_tile(t, 4, t);
    save_state(8);
    cb_pop_front(0, 4);
    cb_pop_front(1, 1);

    cb_wait_front(4, 12);
    cb_wait_front(6, 3);
    cb_wait_front(2, 3);
    for (uint32_t u = 0; u < 3; ++u) {
        dot(4, 4*u, 11);
        cb_wait_front(11, 1);
        cb_reserve_back(12, 1);
        tile_regs_acquire();
        load(6, u, 0, 1);
        load(11, 0, 1, 1);
        load(2, u, 2, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        finish(12, 1);
        cb_pop_front(11, 1);

        // Leave Dst 0..3 clear for the outer product. Accumulating the
        // product directly into S would remove the separate FP32 add.
        const uint32_t prev = 8 + u%2;
        const uint32_t next = u == 2 ? 17 : 9-u;
        if (u == 0) cb_wait_front(5, 12);
        cb_wait_front(12, 1);
        cb_reserve_back(14, 4);
        reconfig_data_format(12, 5);
        matmul_init(5, 12, 0);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) matmul_tiles(5, 12, u*4+t, 0, t);
        finish(14, 4);
        cb_pop_front(12, 1);

        cb_wait_front(prev, 4);
        cb_wait_front(14, 4);
        reserve_state(next);
        tile_regs_acquire();
        load(prev, 0, 0, 4);
        load(14, 0, 4, 4);
        add_binary_tile_init();
        for (uint32_t t = 0; t < 4; ++t) add_binary_tile(t, 4+t, t);
        save_state(next);
        cb_pop_front(prev, 4);
        cb_pop_front(14, 4);
    }
    cb_pop_front(4, 12);
    cb_pop_front(5, 12);
    cb_pop_front(6, 3);
    cb_pop_front(2, 3);

    cb_wait_front(3, 4);
    cb_reserve_back(13, 4);
    tile_regs_acquire();
    load(3, 0, 0, 4);
    binop_with_scalar_tile_init();
    for (uint32_t t = 0; t < 4; ++t) mul_unary_tile(t, get_compile_time_arg_val(0));
    finish(13, 4);
    cb_pop_front(3, 4);
    cb_wait_front(13, 4);
    dot(13, 0, 16);
    cb_pop_front(13, 4);
}
