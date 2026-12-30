// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t stride = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto in = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t t = get_arg_val<uint32_t>(1);
    cb_reserve_back(3, 4);
    // Four adjacent rows never cross a face. The release writer extracts
    // exactly rows 0..3 and clears output padding. Zero all other lanes here.
    for (uint32_t r = 0; r < 4; ++r) {
        const uint64_t src = in.get_noc_addr(r*stride+t/32) + (t & 16)*64 + (t & 15)*32;
        const uint32_t dst = get_write_ptr(3) + r*2048;
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_read(src+face*512, dst+face*512, 128);
            const uint32_t end = face ? 2048 : 512;
            for (uint32_t off = face*512+128; off < end; off += MEM_ZEROS_SIZE) {
                const uint32_t left = end-off;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst+off, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(3, 4);
}
