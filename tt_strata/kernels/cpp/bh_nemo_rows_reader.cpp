// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr bool decay = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), bytes);
    const uint32_t start = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    const uint32_t count = decay ? 3 : n;
    cb_reserve_back(0, count);
    const uint32_t ptr = get_write_ptr(0);
    for (uint32_t i = 0; i < n; ++i) noc_async_read_page(start+i, src, ptr+i*bytes);
    if constexpr (decay) {
        constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
        constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
        const auto bias = TensorAccessor(b, get_arg_val<uint32_t>(3), bytes);
        const auto neg = TensorAccessor(c, get_arg_val<uint32_t>(4), bytes);
        noc_async_read_page(0, bias, ptr+bytes);
        noc_async_read_page(0, neg, ptr+2*bytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, count);
}
