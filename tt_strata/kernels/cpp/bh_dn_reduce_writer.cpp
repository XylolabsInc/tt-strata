// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t col = get_arg_val<uint32_t>(1);
    cb_wait_front(16, 1);
    noc_async_write_page(col, y, get_read_ptr(16));
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
