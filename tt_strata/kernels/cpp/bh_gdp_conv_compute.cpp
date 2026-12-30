// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

namespace {
template <uint32_t N>
ALWI void publish(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < N; ++j) pack_tile(j, cb);
    tile_regs_release();
    cb_push_back(cb, N);
}

ALWI void accumulate(uint32_t in, uint32_t offset, uint32_t out) {
    cb_wait_front(in, 2);
    cb_reserve_back(out, 2);
    add_init(in, 2);
    tile_regs_acquire();
    for (uint32_t j = 0; j < 2; ++j) add_tiles(in, 2, j, offset+j, j);
    publish<2>(out);
    cb_pop_front(in, 2);
}
}

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    cb_wait_front(0, 8);
    cb_wait_front(1, 8);
    cb_reserve_back(2, 8);
    mul_init(0, 1);
    tile_regs_acquire();
    for (uint32_t j = 0; j < 8; ++j) mul_tiles(0, 1, j, j, j);
    publish<8>(2);
    cb_pop_front(0, 8);
    cb_pop_front(1, 8);
    // Products and each partial sum cross a BF16 pack, as in TT-NN.
    cb_wait_front(2, 8);
    cb_reserve_back(3, 2);
    add_init(2, 2);
    tile_regs_acquire();
    for (uint32_t j = 0; j < 2; ++j) add_tiles(2, 2, j, 2+j, j);
    publish<2>(3);
    accumulate(3, 4, 4);
    accumulate(4, 6, 16);
    cb_pop_front(2, 8);
}
