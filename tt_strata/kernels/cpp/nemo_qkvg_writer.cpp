// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const auto y = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t col = get_arg_val<uint32_t>(2);
    // Reuse the zeroed padding across all eleven input batches. Only
    // the first BF16 row is live. Read 64 B per face for DRAM alignment.
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_reserve_back(0, 16);
        const uint32_t base = get_write_ptr(0);
        if (k < 32) {
            constexpr uint32_t bytes = 16*2048;
            for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE)
                noc_async_read(zero, base+off, bytes-off < MEM_ZEROS_SIZE ? bytes-off : MEM_ZEROS_SIZE);
            noc_async_read_barrier();
        }
        for (uint32_t j = 0; j < 16; ++j) {
            const uint64_t src = x.get_noc_addr(k+j);
            noc_async_read(src, base+2048*j, 64);
            noc_async_read(src+512, base+2048*j+512, 64);
        }
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }
    cb_wait_front(16, 3);
    for (uint32_t c = 0; c < 3; ++c)
        noc_async_write_page(col+8*c, y, get_read_ptr(16)+2048*c);
    noc_async_write_barrier();
    cb_pop_front(16, 3);
}
