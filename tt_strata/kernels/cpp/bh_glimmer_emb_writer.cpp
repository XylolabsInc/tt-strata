// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048u);

    // Duplicate the inverse as bits. The FPU column broadcast would
    // truncate the FP32 multiplier used by the reference SFPU path.
    cb_wait_front(2, 1);
    cb_reserve_back(3, 1);
    invalidate_l1_cache();
    const uint32_t bits = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(2));
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    for (uint32_t j = 0; j < 1024; ++j) dst[j] = bits;
    strata::store_done(dst + 1023);
    cb_push_back(3, 1);
    cb_pop_front(2, 1);

    // Only the two face rows of logical row 0 are consumed by decode.
    for (uint32_t base = 0; base < 208; base += 16) {
        cb_wait_front(16, 1);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t src = get_read_ptr(16) + (j / 8) * 1024u + (j % 8) * 64u;
            const uint64_t addr = out.get_noc_addr(base + j);
            strata::store_done(src + 540u);
            noc_async_write(src, addr, 32u);
            noc_async_write(src + 512u, addr + 512u, 32u);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}
