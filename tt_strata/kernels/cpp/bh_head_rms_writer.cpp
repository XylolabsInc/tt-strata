// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr auto ya = TensorAccessorArgs<1>();
    const auto y = TensorAccessor(ya, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t h = get_arg_val<uint32_t>(1);

    // Materialize zero padding for the downstream TILE consumer while compute runs.
    cb_reserve_back(17, n);
    const uint32_t dst = get_write_ptr(17);
    for (uint32_t off = 0; off < n * 2048; off += MEM_ZEROS_SIZE) {
        const uint32_t left = n * 2048 - off;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + off, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    cb_wait_front(16, 1);
    const uint64_t packed = get_noc_addr(get_read_ptr(16));
    for (uint32_t t = 0; t < n; ++t) {
        const uint64_t src = packed + (t / 8) * 1024 + (t % 8) * 64;
        noc_async_read(src, dst + t * 2048, 32);
        noc_async_read(src + 512, dst + t * 2048 + 512, 32);
    }
    noc_async_read_barrier();
    cb_pop_front(16, 1);
    for (uint32_t t = 0; t < n; ++t)
        noc_async_write(dst + t * 2048, y.get_noc_addr(h * n + t), 2048);
    noc_async_write_barrier();
}
