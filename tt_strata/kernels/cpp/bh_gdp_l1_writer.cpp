// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const auto out = TensorAccessor(b, get_arg_val<uint32_t>(1), 4096u);
    const uint32_t i = get_arg_val<uint32_t>(2), base = (i/2)*8 + i%2;
    cb_reserve_back(0, 4);
    const uint32_t src = get_write_ptr(0);
    for (uint32_t t = 0; t < 4; ++t) noc_async_read_page(base+2*t, state, src+t*4096);
    noc_async_read_barrier();
    cb_push_back(0, 4);
    cb_wait_front(17, 4);
    const uint32_t dst = get_read_ptr(17);
    for (uint32_t t = 0; t < 4; ++t) noc_async_write_page(base+2*t, state, dst+t*4096);
    cb_wait_front(16, 1);
    noc_async_write_page(i, out, get_read_ptr(16));
    noc_async_write_barrier();
    cb_pop_front(17, 4);
    cb_pop_front(16, 1);
}
