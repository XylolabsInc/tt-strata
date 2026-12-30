// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), 576u);
    const uint32_t col = get_arg_val<uint32_t>(1);
    // Each row spans 30 pages per bank. Verify the bank stride once
    // before using the 1728-byte burst on an interleaved allocation.
    const bool consecutive = w.get_noc_addr(col+8) == w.get_noc_addr(col) + 576 &&
                             w.get_noc_addr(col+16) == w.get_noc_addr(col) + 1152;
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_reserve_back(1, 48);
        uint32_t dst = get_write_ptr(1);
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t page = (k+r)*240 + col;
            if (consecutive) {
                noc_async_read(w.get_noc_addr(page), dst, 3*576);
            } else {
                for (uint32_t c = 0; c < 3; ++c)
                    noc_async_read_page(page+8*c, w, dst+576*c);
            }
            dst += 3*576;
        }
        noc_async_read_barrier();
        cb_push_back(1, 48);
    }
}
