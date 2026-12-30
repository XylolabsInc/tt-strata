// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
void clear_pages(uint32_t dst, uint32_t pages) {
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < pages * 4096; i += MEM_ZEROS_SIZE) {
        const uint32_t left = pages * 4096 - i;
        noc_async_read(zero, dst + i, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
}
void row(uint64_t src, uint32_t dst) {
    noc_async_read(src, dst, 64);
    noc_async_read(src + 1024, dst + 1024, 64);
}
}

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto qk = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096u);
    const auto v = TensorAccessor(b, get_arg_val<uint32_t>(1), 4096u);
    const auto decay = TensorAccessor(c, get_arg_val<uint32_t>(2), 4096u);
    const auto beta = TensorAccessor(d, get_arg_val<uint32_t>(3), 4096u);
    const uint32_t i = get_arg_val<uint32_t>(4), h = i / 2;
    cb_reserve_back(7, 1);
    const uint32_t scratch = get_write_ptr(7);
    noc_async_read(decay.get_noc_addr(0), scratch, 64);
    row(beta.get_noc_addr(0), scratch + 64);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 3);
    clear_pages(get_write_ptr(2), 3);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto scalars = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    auto g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
    const uint32_t factor = scalars[h];
    for (uint32_t j = 0; j < 1024; ++j) g[j] = factor;
    strata::store_done(g + 1023);
    cb_push_back(1, 1);

    cb_reserve_back(3, 4);
    cb_reserve_back(4, 12);
    cb_reserve_back(5, 12);
    cb_reserve_back(6, 3);
    const uint32_t qp = get_write_ptr(3), kp = get_write_ptr(4), vp = get_write_ptr(6);
    clear_pages(kp, 12);
    clear_pages(get_write_ptr(5), 12);
    clear_pages(vp, 3);
    clear_pages(qp, 4);
    auto bt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    for (uint32_t u = 0; u < 3; ++u) {
        const uint32_t col = h * 3 + u;
        const uint32_t x = scalars[16 + (col / 16) * 256 + col % 16];
        for (uint32_t r = 0; r < 32; ++r) bt[u*1024 + (r/16)*256 + r%16] = x;
    }
    strata::store_done(bt + 2048 + 271);
    cb_push_back(2, 3);
    noc_async_read_barrier();
    for (uint32_t t = 0; t < 12; ++t) row(qk.get_noc_addr(40 + h*12 + t), kp + t*4096);
    for (uint32_t u = 0; u < 3; ++u) row(v.get_noc_addr(h*6 + u*2 + i%2), vp + u*4096);
    for (uint32_t t = 0; t < 4; ++t) row(qk.get_noc_addr(h*4 + t), qp + t*4096);
    noc_async_read_barrier();
    cb_push_back(4, 12);
    cb_push_back(6, 3);
    cb_push_back(3, 4);

    // Transpose only the live row, without converting through a lower precision.
    invalidate_l1_cache();
    auto k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kp);
    auto kt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    for (uint32_t t = 0; t < 12; ++t)
        for (uint32_t r = 0; r < 32; ++r)
            kt[t*1024 + (r/16)*512 + (r%16)*16] = k[t*1024 + (r/16)*256 + r%16];
    strata::store_done(kt + 11*1024 + 752);
    cb_push_back(5, 12);
}
