// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t stride = get_compile_time_arg_val(0);
    constexpr uint32_t bytes = get_compile_time_arg_val(1);
    constexpr uint32_t n = get_compile_time_arg_val(2);
    constexpr auto wa = TensorAccessorArgs<3>();
    const auto weight = TensorAccessor(wa, get_arg_val<uint32_t>(0), bytes);
    const uint32_t col = get_arg_val<uint32_t>(1);
    // Two latent columns eight pages apart share a bank on Blackhole.
    const bool burst = n == 2 && weight.get_noc_addr(col+8) == weight.get_noc_addr(col)+bytes;
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_reserve_back(1, n*16);
        const uint32_t dst = get_write_ptr(1);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t page = (k+j)*stride + col;
            const uint32_t out = dst + j*n*bytes;
            if (burst) {
                noc_async_read(weight.get_noc_addr(page), out, 2*bytes);
            } else {
                noc_async_read_page(page, weight, out);
                if constexpr (n == 2) noc_async_read_page(page+8, weight, out+bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, n*16);
    }
}
