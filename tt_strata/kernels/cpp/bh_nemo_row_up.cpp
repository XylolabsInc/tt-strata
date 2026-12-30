// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const auto out = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t t = get_arg_val<uint32_t>(2);
    cb_reserve_back(0, 4);
    const uint32_t buf = get_write_ptr(0);
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t col = (t+i)%44, rank = (t+i)/44;
        const uint64_t src = in.get_noc_addr(rank*8+6+col/32) + (col & 16)*64 + (col & 15)*32;
        const uint32_t dst = buf + i*2048;
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_read(src+face*512, dst+face*512, 32);
            const uint32_t end = face ? 2048 : 512;
            for (uint32_t off = face*512+32; off < end; off += MEM_ZEROS_SIZE) {
                const uint32_t left = end-off;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst+off, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < 4; ++i) noc_async_write_page(t+i, out, buf+i*2048);
    noc_async_write_barrier();
}
