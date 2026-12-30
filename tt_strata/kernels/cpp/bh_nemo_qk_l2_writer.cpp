// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const uint32_t head = get_arg_val<uint32_t>(1);
    cb_wait_front(16, 4);
    const uint32_t src = get_read_ptr(16);
    for (uint32_t i = 0; i < 4; ++i) noc_async_write_page(4*head+i, y, src+4096*i);
    noc_async_write_barrier();
    cb_pop_front(16, 4);
}
