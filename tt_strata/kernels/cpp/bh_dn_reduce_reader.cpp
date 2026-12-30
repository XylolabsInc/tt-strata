// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto d = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const auto s = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t col = get_arg_val<uint32_t>(2);
    cb_reserve_back(6, 10);
    cb_reserve_back(7, 10);
    for (uint32_t j = 0; j < 10; ++j) {
        noc_async_read_page(col+j*48, d, get_write_ptr(7)+4096*j);
        noc_async_read_page(col+j*48, s, get_write_ptr(6)+2048*j);
    }
    cb_reserve_back(9, 1);
    auto ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9));
    for (uint32_t j = 0; j < 512; ++j)
        ones[j] = j < 8 || (j >= 128 && j < 136) ? 0x3F803F80u : 0;
    strata::store_done(ones + 511);
    cb_push_back(9, 1);
    noc_async_read_barrier();
    cb_push_back(6, 10);
    cb_push_back(7, 10);
}
