// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto shard = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048u);
    // V goes straight from the reader to the shard, preserving every BF16 bit.
    const uint32_t cb = get_arg_val<uint32_t>(1) == 2 ? 0u : 16u;
    cb_wait_front(cb, 4);
    const uint32_t src = get_read_ptr(cb);
    for (uint32_t t = 0; t < 4; ++t) {
        strata::store_done(src + 2048u * t + 2044u);
        noc_async_write_page(t, shard, src + 2048u * t);
    }
    noc_async_write_barrier();
    cb_pop_front(cb, 4);
}
