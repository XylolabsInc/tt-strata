// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const auto gamma = TensorAccessor(b, get_arg_val<uint32_t>(1), 64u);
    const uint32_t first = get_arg_val<uint32_t>(2); // multiple of 8
    cb_reserve_back(0, 6);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 1);
    cb_reserve_back(3, 1);
    const uint32_t pack = get_write_ptr(0), own = get_write_ptr(1);
    const uint32_t scr = get_write_ptr(3);
    for (uint32_t p = 0; p < 5; ++p) noc_async_read_page(p, x, pack+p*2048);
    noc_async_read(x.get_noc_addr(5), pack+5*2048, 1024);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < 1024; off += MEM_ZEROS_SIZE) {
        const uint32_t n = 1024-off < MEM_ZEROS_SIZE ? 1024-off : MEM_ZEROS_SIZE;
        noc_async_read(zero, pack+5*2048+1024+off, n);
    }
    const uint64_t src = x.get_noc_addr(first/32) + (first%32/16)*1024 + (first%16)*32;
    noc_async_read(src, own, 256);
    noc_async_read(src+512, own+512, 256);
    for (uint32_t i = 0; i < 8; ++i) noc_async_read_page(first+i, gamma, scr+i*64);
    cb_reserve_back(4, 1);
    auto ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    for (uint32_t j = 0; j < 512; ++j) ones[j] = 0x3F803F80u;
    strata::store_done(ones + 511);
    cb_push_back(4, 1);
    noc_async_read_barrier();
    cb_push_back(0, 6);
    cb_push_back(1, 1);
    invalidate_l1_cache();
    auto w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    auto ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t j = 0; j < 8; ++j) {
            w[i*8+j] = ptr[i*16+j];
            w[128+i*8+j] = ptr[i*16+8+j];
        }
    }
    strata::store_done(w + 191);
    cb_push_back(2, 1);
}
