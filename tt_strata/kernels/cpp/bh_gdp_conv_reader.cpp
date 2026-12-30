// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    constexpr auto h = TensorAccessorArgs<g.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<h.next_compile_time_args_offset()>();
    const auto raw = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const auto r0 = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const auto r1 = TensorAccessor(c, get_arg_val<uint32_t>(2), 2048u);
    const auto r2 = TensorAccessor(d, get_arg_val<uint32_t>(3), 2048u);
    const auto w3 = TensorAccessor(e, get_arg_val<uint32_t>(4), 2048u);
    const auto w0 = TensorAccessor(f, get_arg_val<uint32_t>(5), 2048u);
    const auto w1 = TensorAccessor(g, get_arg_val<uint32_t>(6), 2048u);
    const auto w2 = TensorAccessor(h, get_arg_val<uint32_t>(7), 2048u);
    const auto db = TensorAccessor(db_args, get_arg_val<uint32_t>(8), 4096u);
    const uint32_t worker = get_arg_val<uint32_t>(9), base = worker*2;
    if (worker < 20) {
        cb_reserve_back(5, 1);
        noc_async_read_page(220+worker, raw, get_write_ptr(5));
    }
    if (worker == 0) {
        cb_reserve_back(6, 4);
        noc_async_read_page(0, db, get_write_ptr(6));
        noc_async_read_page(1, db, get_write_ptr(6)+4096);
    }
    cb_reserve_back(0, 8);
    cb_reserve_back(1, 8);
    for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t x = get_write_ptr(0)+j*2048, w = get_write_ptr(1)+j*2048;
        noc_async_read_page(base+j, raw, x);
        noc_async_read_page(base+j, r0, x+4096);
        noc_async_read_page(base+j, r1, x+8192);
        noc_async_read_page(base+j, r2, x+12288);
        noc_async_read_page(base+j, w3, w);
        noc_async_read_page(base+j, w0, w+4096);
        noc_async_read_page(base+j, w1, w+8192);
        noc_async_read_page(base+j, w2, w+12288);
    }
    noc_async_read_barrier();
    if (worker < 20) cb_push_back(5, 1);
    if (worker == 0) cb_push_back(6, 4);
    // Each page has a single owner. The input CB is never refilled.
    const uint32_t src = get_write_ptr(0);
    cb_push_back(0, 8);
    cb_push_back(1, 8);
    for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t x = src + j*2048;
        noc_async_write_page(base+j, r0, x+8192);
        noc_async_write_page(base+j, r1, x+12288);
        noc_async_write_page(base+j, r2, x);
    }
    noc_async_write_barrier();
}
