// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Sums the 32-bit words of consecutive pages: a = sum(w[i]) and b = sum((n - i) * w[i]), both modulo 2^32, i counted
// from the first page of this processor. b depends on the place, so two opposite changes can't cancel out.
// Both data movement processors of a core run this file, each with its own pages, buffer and result page.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);  // a multiple of 32
    constexpr uint32_t per_chunk = get_compile_time_arg_val(2);   // pages per half of the buffer
    constexpr uint32_t stride = get_compile_time_arg_val(3);      // page_bytes, rounded up to 64
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t out_bytes = 64;

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    uint32_t page = get_arg_val<uint32_t>(2);
    uint32_t left = get_arg_val<uint32_t>(3);  // pages not requested yet
    const uint32_t result_page = get_arg_val<uint32_t>(4);

    const auto src = TensorAccessor(src_args, src_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t base = get_write_ptr(cb);  // private memory, never handed to another processor
    const uint32_t half[2] = {base, base + per_chunk * stride};
    const uint32_t result = base + 2 * per_chunk * stride;

    uint32_t a = 0, b = 0, which = 0;
    auto request = [&](uint32_t to) {
        const uint32_t n = left < per_chunk ? left : per_chunk;
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(src.get_noc_addr(page + i), to + i * stride, page_bytes);
        }
        page += n;
        left -= n;
        return n;
    };

    uint32_t have = request(half[0]);
    noc_async_read_barrier();
    while (have > 0) {
        const uint32_t next = request(half[which ^ 1]);  // on its way while this half is summed
        invalidate_l1_cache();
        for (uint32_t i = 0; i < have; ++i) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(half[which] + i * stride);
            const uint32_t* end = w + page_bytes / 4;
            asm volatile("" ::: "memory");
            while (w != end) {
                a += w[0]; b += a;
                a += w[1]; b += a;
                a += w[2]; b += a;
                a += w[3]; b += a;
                a += w[4]; b += a;
                a += w[5]; b += a;
                a += w[6]; b += a;
                a += w[7]; b += a;
                w += 8;
            }
        }
        noc_async_read_barrier();
        which ^= 1;
        have = next;
    }

    volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result);
    r[0] = a;
    r[1] = b;
    for (uint32_t i = 2; i < out_bytes / 4; ++i) {
        r[i] = 0;
    }
    strata::store_done(r + out_bytes / 4 - 1);
    noc_async_write(result, out.get_noc_addr(result_page), out_bytes);
    noc_async_write_barrier();
}
