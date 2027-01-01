// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
void read_row(uint64_t src, uint32_t dst) {
    noc_async_read(src, dst, 32u);
    noc_async_read(src + 512u, dst + 512u, 32u);
}
}

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048u);
    // Preserve the tile axis for the SFPU fold. Only row zero is live.
    for (uint32_t base = 0; base < 208; base += 4) {
        cb_reserve_back(0, 4);
        for (uint32_t j = 0; j < 4; ++j) {
            read_row(x.get_noc_addr(base + j), get_write_ptr(0) + 2048u * j);
        }
        noc_async_read_barrier();
        strata::store_done(get_write_ptr(0) + 3 * 2048u + 540u);
        cb_push_back(0, 4);
    }

    // The final multiply is elementwise, so batch 16 live rows at a time.
    // Even rows keep both face reads aligned to DRAM modulo 64.
    for (uint32_t base = 0; base < 208; base += 16) {
        cb_reserve_back(1, 1);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t offset = (j / 8) * 1024u + (j % 8) * 64u;
            read_row(x.get_noc_addr(base + j), get_write_ptr(1) + offset);
        }
        noc_async_read_barrier();
        strata::store_done(get_write_ptr(1) + 1024u + 7 * 64u + 540u);
        cb_push_back(1, 1);
    }
}
