// SPDX-License-Identifier: Apache-2.0
// Scatter live rows to six dense L1 tiles. The reader zeros the last
// half-tile locally so disjoint workers never share a write region.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t first = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    for (uint32_t t = first; t < first+n; ++t) {
        cb_wait_front(16, 1);
        const uint64_t dst = out.get_noc_addr(t/32) + (t%32/16)*1024 + (t%16)*32;
        const uint32_t src = get_read_ptr(16);
        noc_async_write(src, dst, 32);
        noc_async_write(src+512, dst+512, 32);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}
