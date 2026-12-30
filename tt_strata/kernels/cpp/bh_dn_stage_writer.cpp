// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto d = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const auto s = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t first = get_arg_val<uint32_t>(2);
    for (uint32_t j = 0; j < 5; ++j) {
        cb_wait_front(6, 1);
        cb_wait_front(7, 1);
        noc_async_write_page(first+j*48, d, get_read_ptr(7));
        noc_async_write_page(first+j*48, s, get_read_ptr(6));
        noc_async_write_barrier();
        cb_pop_front(7, 1);
        cb_pop_front(6, 1);
    }
}
