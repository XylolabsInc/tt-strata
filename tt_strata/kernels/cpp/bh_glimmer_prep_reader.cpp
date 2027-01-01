// SPDX-License-Identifier: Apache-2.0
// One core each for Q, K and V. The projection is interleaved in L1.
// Transpose tile number into head row while reading the live face rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
void clear_pages(uint32_t cb, uint32_t pages) {
    cb_reserve_back(cb, pages);
    const uint32_t dst = get_write_ptr(cb);
    for (uint32_t off = 0; off < pages * 2048u; off += MEM_ZEROS_SIZE) {
        const uint32_t left = pages * 2048u - off;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + off, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
}
}

void kernel_main() {
    constexpr uint32_t eps = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto raw = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t part = get_arg_val<uint32_t>(1);
    const uint32_t first = part == 0 ? 0u : (part == 1 ? 32u : 36u);
    const uint32_t heads = part == 0 ? 8u : 1u;

    clear_pages(0, 4);
    if (part != 2) {
        clear_pages(1, 1);
        clear_pages(2, 1);
    }
    noc_async_read_barrier();
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t t = 0; t < 4; ++t) {
            const uint64_t src = raw.get_noc_addr(first + 4 * h + t);
            const uint32_t dst = get_write_ptr(0) + t * 2048u + h * 32u;
            noc_async_read(src, dst, 32u);
            noc_async_read(src + 512u, dst + 512u, 32u);
        }
    }
    noc_async_read_barrier();
    strata::store_done(get_write_ptr(0) + 3 * 2048u + (heads - 1) * 32u + 540u);
    cb_push_back(0, 4);
    if (part == 2) return;

    // Stock SUM scaler has ones in row zero of each face.
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t j = 0; j < 8; ++j) ones[128 * face + j] = 0x3f803f80u;
    }
    strata::store_done(ones + 3 * 128 + 7);
    cb_push_back(1, 1);

    // generate_bcast_col_scalar takes the high half of the float word.
    auto* col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    for (uint32_t r = 0; r < 32; ++r) {
        col[(r >> 4) * 256 + (r & 15) * 8] = eps >> 16;
    }
    strata::store_done(col + 256 + 15 * 8);
    cb_push_back(2, 1);
}
