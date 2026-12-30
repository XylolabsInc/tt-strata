// SPDX-License-Identifier: Apache-2.0
// Four disjoint K ranges per 32 experts. Each worker deposits only its
// first output row, in the two upper faces of its partition's FP32 page.
#include <cstdint>

#if defined(STRATA_RP_READER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t depth = get_compile_time_arg_val(0);
    constexpr uint32_t cols = get_compile_time_arg_val(1);
    constexpr auto xa = TensorAccessorArgs<2>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), 2048u);
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t col = get_arg_val<uint32_t>(3);
    cb_reserve_back(0, depth);
    cb_reserve_back(1, depth);
    const uint32_t xp = get_write_ptr(0), wp = get_write_ptr(1);
    for (uint32_t j = 0; j < depth; ++j) {
        noc_async_read_page(first + j, x, xp + j * 2048u);
        noc_async_read_page((first + j) * cols + col, w, wp + j * 2048u);
    }
    noc_async_read_barrier();
    cb_push_back(0, depth);
    cb_push_back(1, depth);
}

#elif defined(STRATA_RP_COMPUTE)
#include "dense_ops.h"

void kernel_main() {
    constexpr uint32_t depth = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    matmul_init(0, 1, 0);
    cb_wait_front(0, depth);
    cb_wait_front(1, depth);
    cb_reserve_back(2, 1);
    tile_regs_acquire();
    for (uint32_t j = 0; j < depth; ++j) {
        matmul_tiles(0, 1, j, j, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 2);
    tile_regs_release();
    cb_push_back(2, 1);
    cb_pop_front(0, depth);
    cb_pop_front(1, depth);
}

#elif defined(STRATA_RP_WRITER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(0), 4096u);
    const uint32_t part = get_arg_val<uint32_t>(1);
    const uint32_t col = get_arg_val<uint32_t>(2);
    const uint64_t dst = out.get_noc_addr(part) + col * 64u;
    cb_wait_front(2, 1);
    const uint32_t src = get_read_ptr(2);
    noc_async_write(src, dst, 64u);
    noc_async_write(src + 1024u, dst + 1024u, 64u);
    noc_async_write_barrier();
    cb_pop_front(2, 1);
}
#endif
