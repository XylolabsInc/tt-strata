// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// Eleven disjoint input stripes. Keep the two row halves on 64-byte
// boundaries so either L1 or DRAM can supply the shortcut.
void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t stripe = get_arg_val<uint32_t>(1);
    const uint32_t buf = get_write_ptr(30) + stripe*2048;
    for (uint32_t j = 0; j < 16; ++j) {
        const uint64_t src = x.get_noc_addr(stripe*16+j);
        noc_async_read(src, buf+j*128, 64);
        noc_async_read(src+512, buf+j*128+64, 64);
    }
    noc_async_read_barrier();
    // Release the router group first. The senders do not wait for the math workers.
    for (uint32_t group = 0; group < 2; ++group) {
        const uint32_t start = group == 0 ? 0 : 16;
        const uint32_t end = group == 0 ? 16 : 40;
        for (uint32_t i = start; i < end; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(2+i);
            noc_async_write(buf, get_noc_addr(xy >> 16, xy & 65535, buf), 2048);
        }
        noc_async_write_barrier();
        for (uint32_t i = start; i < end; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(2+i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(0)), 1);
        }
    }
    noc_async_atomic_barrier();
}
