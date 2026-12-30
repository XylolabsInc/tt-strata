// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto ba = TensorAccessorArgs<0>();
    const auto bias = TensorAccessor(ba, get_arg_val<uint32_t>(0), 4096u);
    cb_reserve_back(0, 1);
    cb_reserve_back(1, 1);
    const uint32_t b = get_write_ptr(1);
    for (uint32_t t = 0; t < 16; ++t) {
        const uint64_t a = bias.get_noc_addr(t);
        noc_async_read(a, b+t*64, 64);
        noc_async_read(a+1024, b+1024+t*64, 64);
    }
    // Only the 16 router workers signal here. Latent writes are independent.
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready, 16);
    noc_semaphore_set(ready, 0);
    noc_async_read(get_noc_addr(get_write_ptr(30)), get_write_ptr(0), 2048);
    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(1, 1);
}
