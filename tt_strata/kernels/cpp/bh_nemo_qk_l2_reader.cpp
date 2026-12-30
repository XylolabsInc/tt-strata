// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const auto sums = TensorAccessor(b, get_arg_val<uint32_t>(1), 4096u);
    const uint32_t head = get_arg_val<uint32_t>(2);
    cb_reserve_back(0, 4);
    cb_reserve_back(1, 1);
    const uint32_t xp = get_write_ptr(0), sp = get_write_ptr(1);
    noc_async_read_page(head, sums, sp);
    for (uint32_t i = 0; i < 4; ++i) noc_async_read_page(4*head+i, x, xp+4096*i);
    noc_async_read_barrier();
    // Both recurrence kernels consume the first row only. Duplicate the
    // stock sum across its two faces with a bit copy, bypassing SrcA/B.
    auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sp);
    const uint32_t sum = row[0];
    for (uint32_t i = 0; i < 16; ++i) {
        row[i] = sum;
        row[256+i] = sum;
    }
    strata::store_done(row + 271);
    cb_push_back(1, 1);
    cb_push_back(0, 4);
}
