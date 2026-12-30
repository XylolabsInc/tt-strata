// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const auto gate = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const auto decay = TensorAccessor(c, get_arg_val<uint32_t>(2), 4096u);
    const auto beta = TensorAccessor(d, get_arg_val<uint32_t>(3), 4096u);
    const uint32_t worker = get_arg_val<uint32_t>(4), base = worker*2;
    if (worker < 20) {
        cb_wait_front(5, 1);
        noc_async_write_page(worker, gate, get_read_ptr(5));
    }
    if (worker == 0) {
        cb_wait_front(6, 4);
        noc_async_write_page(0, decay, get_read_ptr(6));
        noc_async_write_page(0, beta, get_read_ptr(6)+4096);
    }
    cb_wait_front(16, 2);
    for (uint32_t j = 0; j < 2; ++j) noc_async_write_page(base+j, dst, get_read_ptr(16)+2048*j);
    noc_async_write_barrier();
    if (worker < 20) cb_pop_front(5, 1);
    if (worker == 0) cb_pop_front(6, 4);
    cb_pop_front(16, 2);
}
