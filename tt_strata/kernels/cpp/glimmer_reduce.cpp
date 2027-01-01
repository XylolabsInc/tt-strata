// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
// A stripe of eight pages always lies within one 208-tile row.
#include <cstdint>

constexpr uint32_t width = 208, stripe = 8, per_worker = 32, bytes = 2048;
constexpr uint32_t gathered = 0, pairs = 1, result = 16;

#if defined(GLIMMER_READER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0), bytes);
    const uint32_t start = get_arg_val<uint32_t>(1);
    for (uint32_t i = start; i < start + per_worker; i += stripe) {
        cb_reserve_back(gathered, 4 * stripe);
        const uint32_t dst = get_write_ptr(gathered);
        for (uint32_t rank = 0; rank < 4; ++rank) {
            const uint32_t src = ((i / width) * 4 + rank) * width + i % width;
            for (uint32_t t = 0; t < stripe; ++t) {
                noc_async_read_page(src + t, x, dst + (rank * stripe + t) * bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(gathered, 4 * stripe);
    }
}
#elif defined(GLIMMER_WRITER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(0), bytes);
    const uint32_t start = get_arg_val<uint32_t>(1);
    for (uint32_t i = start; i < start + per_worker; i += stripe) {
        cb_wait_front(result, stripe);
        for (uint32_t t = 0; t < stripe; ++t) {
            noc_async_write_page(i + t, y, get_read_ptr(result) + t * bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(result, stripe);
    }
}
#elif defined(GLIMMER_COMPUTE)
#include "strata_compat.h"

ALWI void add_stripe(uint32_t src, uint32_t offset, uint32_t dst) {
    tile_regs_acquire();
    for (uint32_t t = 0; t < stripe; ++t) {
        add_tiles(src, src, offset + t, offset + stripe + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < stripe; ++t) pack_tile(t, dst);
    tile_regs_release();
}

void kernel_main() {
    compute_kernel_hw_startup(gathered, gathered, pairs);
    add_init(gathered, gathered);
    for (uint32_t i = 0; i < per_worker; i += stripe) {
        cb_wait_front(gathered, 4 * stripe);
        cb_reserve_back(pairs, 2 * stripe);
        // Keep the BF16 boundary between the two levels of (0+1)+(2+3).
        add_stripe(gathered, 0, pairs);
        add_stripe(gathered, 2 * stripe, pairs);
        cb_push_back(pairs, 2 * stripe);
        cb_pop_front(gathered, 4 * stripe);
        cb_wait_front(pairs, 2 * stripe);
        cb_reserve_back(result, stripe);
        add_stripe(pairs, 0, result);
        cb_push_back(result, stripe);
        cb_pop_front(pairs, 2 * stripe);
    }
}
#endif
