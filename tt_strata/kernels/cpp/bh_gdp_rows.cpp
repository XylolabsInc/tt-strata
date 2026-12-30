// SPDX-License-Identifier: Apache-2.0
// No arithmetic on data. Copy row zero of one FP32 tile or one scalar.
// Each worker owns 2-3 distinct destination pages. All padding must be zero
// because the update transposes K and consumes its physical rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    const auto qk = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const auto v = TensorAccessor(b, get_arg_val<uint32_t>(1), 4096u);
    const auto decay = TensorAccessor(c, get_arg_val<uint32_t>(2), 4096u);
    const auto beta = TensorAccessor(d, get_arg_val<uint32_t>(3), 4096u);
    const uint32_t count = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 2u);
    const uint32_t buf = get_write_ptr(0);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t j = 0; j < 4096; j += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, buf+j, 4096-j < MEM_ZEROS_SIZE ? 4096-j : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t base = 5u + i * 5u;
        const uint32_t which = get_arg_val<uint32_t>(base);
        const uint32_t page = get_arg_val<uint32_t>(base + 1);
        const uint32_t col = get_arg_val<uint32_t>(base + 2);
        const auto dst = TensorAccessor(e, get_arg_val<uint32_t>(base + 3), 4096u);
        const uint32_t out = get_arg_val<uint32_t>(base + 4);
        if (col == 32) {
            const uint64_t src = which == 0 ? qk.get_noc_addr(page) : v.get_noc_addr(page);
            noc_async_read(src, buf, 64);
            noc_async_read(src + 1024, buf + 1024, 64);
            noc_async_read_barrier();
        } else {
            const uint64_t src = which == 2 ? decay.get_noc_addr(0) : beta.get_noc_addr(0);
            noc_async_read(src + (col / 16) * 1024, buf + 4096, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            auto x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
            x[0] = x[1024 + (col % 16)];
            strata::store_done(x);
        }
        noc_async_write_page(out, dst, buf);
        noc_async_write_barrier();
    }
}
