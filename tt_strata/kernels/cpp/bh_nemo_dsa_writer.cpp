// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto xa = TensorAccessorArgs<0>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ya = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), 2048u);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(1));
    const auto y = TensorAccessor(ya, get_arg_val<uint32_t>(2), 2048u);
    const uint32_t col = get_arg_val<uint32_t>(3);
    const bool query = col < 64;
    cb_reserve_back(3, 1);
    if (!query) noc_async_read_page(0, pos, get_write_ptr(3));

    // Overlap activation reads with the other RISC's weight stream.
    // Only row zero contributes to the result.
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_reserve_back(0, 16);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint64_t src = x.get_noc_addr(k+j);
            noc_async_read(src, dst+j*2048, 32);
            noc_async_read(src+512, dst+j*2048+512, 32);
        }
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }

    // Each head owns two 32-byte ranges in a Q tile. Head zero writes
    // the three remaining face regions. K and V touch only the live row.
    const uint32_t row = query ? col/8 : *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    const uint64_t tile = y.get_noc_addr((row/32)*8 + col%8);
    const uint32_t offset = (row%32/16)*1024 + (row%16)*32;
    cb_reserve_back(17, 1);
    const uint32_t stage = get_write_ptr(17);
    if (col < 8) {
        for (uint32_t off = 0; off < 2048; off += MEM_ZEROS_SIZE) {
            const uint32_t left = 2048-off;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), stage+off, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        noc_async_write(stage+256, tile+256, 256);
        noc_async_write(stage+768, tile+768, 1280);
    }
    cb_wait_front(16, 1);
    const uint32_t src = get_read_ptr(16);
    for (uint32_t face = 0; face < 2; ++face) {
        const uint32_t off = offset + face*512;
        // Match source and DRAM offsets modulo 64 also for odd rows.
        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage+off);
        auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src+face*512);
        for (uint32_t i = 0; i < 8; ++i) dst[i] = data[i];
        strata::store_done(dst+7);
        noc_async_write(stage+off, tile+off, 32);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
