// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_WIDE_FACTORS)
#include "strata_store_done.h"
#endif

// The three streams live in DRAM. A post-collective update can live in L1.
void kernel_main() {
    constexpr uint32_t count = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    constexpr uint32_t bytes = 2048;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t tiles = get_arg_val<uint32_t>(1);
#ifdef WIDE_READER
    constexpr uint32_t factors = count == 4 ? 6 : 3;
    cb_reserve_back(1, factors);
    for (uint32_t i = 0; i < factors; ++i) {
        const uint32_t bits = get_arg_val<uint32_t>(2 + count + i);
        auto* scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1) + i * bytes);
        scale[0] = bits | (bits << 16);
    }
#if STRATA_CB_WIDE_FACTORS
    strata::store_done(get_write_ptr(1) + (factors - 1u) * bytes);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(1, factors);
#endif
    for (uint32_t t = first; t < first + tiles; ++t) {
#ifdef WIDE_READER
        cb_reserve_back(0, count);
        const uint32_t ptr = get_write_ptr(0);
        for (uint32_t s = 0; s < 3; ++s) {
            const auto in = TensorAccessor(args, get_arg_val<uint32_t>(2 + s), bytes);
            noc_async_read_tile(t, in, ptr + s * bytes);
        }
        if constexpr (count == 4) {
            constexpr auto update_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
            const auto update = TensorAccessor(update_args, get_arg_val<uint32_t>(5), bytes);
            noc_async_read_tile(t, update, ptr + 3 * bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, count);
#else
        cb_wait_front(16, count);
        const uint32_t ptr = get_read_ptr(16);
        for (uint32_t s = 0; s < count; ++s) {
            const auto out = TensorAccessor(args, get_arg_val<uint32_t>(2 + s), bytes);
            noc_async_write_tile(t, out, ptr + s * bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(16, count);
#endif
    }
}
