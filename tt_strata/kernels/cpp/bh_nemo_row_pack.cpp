// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const auto out = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t t = get_arg_val<uint32_t>(2);
    const uint64_t dst = out.get_noc_addr(get_arg_val<uint32_t>(3)) + (t & 16)*64 + (t & 15)*32;
    cb_reserve_back(0, 1);
    const uint32_t buf = get_write_ptr(0);
    // Both valid widths and shard tails are multiples of four tiles.
    for (uint32_t i = 0; i < 4; ++i) {
        const uint64_t src = t < tiles ? in.get_noc_addr(t+i) : get_noc_addr(MEM_ZEROS_BASE);
        noc_async_read(src, buf+i*128, 32);
        noc_async_read(t < tiles ? src+512 : src, buf+i*128+64, 32);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_write(buf+i*128, dst+i*32, 32);
        noc_async_write(buf+i*128+64, dst+i*32+512, 32);
    }
    noc_async_write_barrier();
}
