// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), bytes);
    const uint32_t start = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    cb_wait_front(16, n);
    const uint32_t ptr = get_read_ptr(16);
    for (uint32_t i = 0; i < n; ++i) noc_async_write_page(start+i, dst, ptr+i*bytes);
    noc_async_write_barrier();
    cb_pop_front(16, n);
}
