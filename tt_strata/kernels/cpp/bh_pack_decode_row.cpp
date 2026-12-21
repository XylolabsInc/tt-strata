// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// One core per output tile. Store row zero from each of 32 consecutive
// input tiles as a dense BF16 tile in the order consumed by reduce4.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr auto in_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, get_arg_val<uint32_t>(0), 2048u);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t tile = get_arg_val<uint32_t>(2);
    cb_reserve_back(0, 1);
    const uint32_t dst = get_write_ptr(0);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t t = tile * 32u + r;
        const uint32_t left = dst + (r >> 4) * 1024u + (r & 15u) * 32u;
        // Unused rows participate in RMSNorm's sum of squares.
        const uint64_t src = t < kt ? in.get_noc_addr(t) : zero;
        noc_async_read(src, left, 32u);
        noc_async_read(t < kt ? src + 512u : zero, left + 512u, 32u);
    }
    noc_async_read_barrier();
    noc_async_write(dst, out.get_noc_addr(tile), 2048u);
    noc_async_write_barrier();
}
