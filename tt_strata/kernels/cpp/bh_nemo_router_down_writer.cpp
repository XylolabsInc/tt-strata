// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr auto za = TensorAccessorArgs<1>();
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t dest = get_arg_val<uint32_t>(1);
    const uint32_t base = get_write_ptr(30);
    // The latent result is written as full tiles. Clear unused rows of
    // both halves of the activation ring while the shortcut is in flight.
    if constexpr (n == 2) {
        constexpr uint32_t bytes = 32*2048;
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
            const uint32_t left = bytes-off;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst+off, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(ready, 11);
    noc_semaphore_set(ready, 0);

    // Both projections use the same 11 stripes in ascending K order.
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_reserve_back(0, 16);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint64_t src = get_noc_addr(base + (k+j)*128);
            noc_async_read(src, dst+j*2048, 32);
            noc_async_read(src+64, dst+j*2048+512, 32);
        }
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }

    cb_wait_front(16, n);
    const uint32_t src = get_read_ptr(16);
    if constexpr (n == 1) {
        // Scatter the two FP32 faces straight into the selector's dense tile.
        const uint64_t addr = get_noc_addr(dest >> 16, dest & 65535, base + col*64);
        noc_async_write(src, addr, 64);
        noc_async_write(src+1024, addr+1024, 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(dest >> 16, dest & 65535, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
    } else {
        const auto z = TensorAccessor(za, dest, 2048u);
        noc_async_write_page(col, z, src);
        noc_async_write_page(col+8, z, src+2048);
        noc_async_write_barrier();
    }
    cb_pop_front(16, n);
}
