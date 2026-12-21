// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore Reader for MHC collapse (N_BRANCH=0), fused inject (N_BRANCH=1),
// and fused 4-chip reduce4 + inject (N_BRANCH=4: y_all is [1,1,1,4*H] all_gather output).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t N_BRANCH = get_compile_time_arg_val(0);  // 0, 1, or 4
    constexpr uint32_t KT = get_compile_time_arg_val(1);        // H / 32 (used when N_BRANCH > 1)
    constexpr bool PACKED = get_compile_time_arg_val(2) != 0;
    constexpr auto a_args = TensorAccessorArgs<3>();
    constexpr auto h_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t h_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t p_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t0 = get_arg_val<uint32_t>(arg++);
    const uint32_t n_own = get_arg_val<uint32_t>(arg++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t cb_a = 0, cb_h = 1;
    const auto a_acc = TensorAccessor(a_args, a_addr, BF_TILE);
    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);

    // Load A tile(s): tile 0 = pre_row (or comb_t); tile 1 (if N_BRANCH > 0) = post_col
    constexpr uint32_t NA = (N_BRANCH > 0u) ? 2u : 1u;
    constexpr uint32_t NH = 1u + N_BRANCH;
    cb_reserve_back(cb_a, NA);
    const uint32_t la = get_write_ptr(cb_a);
    noc_async_read_page(0, a_acc, la);
    if constexpr (N_BRANCH > 0u) {
        const auto p_acc = TensorAccessor(p_args, p_addr, BF_TILE);
        noc_async_read_page(0, p_acc, la + BF_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_a, NA);

    if constexpr (N_BRANCH > 0u) {
        const auto b_acc = TensorAccessor(b_args, b_addr, BF_TILE);
        for (uint32_t i = 0; i < n_own; ++i) {
            cb_reserve_back(cb_h, NH);
            const uint32_t lh = get_write_ptr(cb_h);
            const uint32_t ti = t0 + i;
            noc_async_read_page(ti, h_acc, lh);
            for (uint32_t r = 0; r < N_BRANCH; ++r) {
                const uint32_t dst = lh + (1u + r) * BF_TILE;
                if constexpr (PACKED) {
                    // matmul_tiles consumes the entire tile. Zero the unused rows
                    // once for each slot in the double-buffered input CB.
                    if (i < 2) {
                        const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
                        for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
                            const uint32_t size = BF_TILE - off < MEM_ZEROS_SIZE ? BF_TILE - off : MEM_ZEROS_SIZE;
                            noc_async_read(zero, dst + off, size);
                        }
                    }
                } else {
                    noc_async_read_page(r * KT + ti, b_acc, dst);
                }
            }
            if constexpr (PACKED) {
                if (i < 2) noc_async_read_barrier();
                const uint32_t offset = (ti & 16u) * 64u + (ti & 15u) * 32u;
                for (uint32_t r = 0; r < N_BRANCH; ++r) {
                    const uint64_t src = b_acc.get_noc_addr(r * ((KT + 31u) >> 5) + (ti >> 5)) + offset;
                    const uint32_t dst = lh + (1u + r) * BF_TILE;
                    noc_async_read(src, dst, 32u);
                    noc_async_read(src + 512u, dst + 512u, 32u);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_h, NH);
        }
    } else {
        for (uint32_t i = 0; i < n_own; ++i) {
            cb_reserve_back(cb_h, 1);
            const uint32_t lh = get_write_ptr(cb_h);
            noc_async_read_page(t0 + i, h_acc, lh);
            noc_async_read_barrier();
            cb_push_back(cb_h, 1);
        }
    }
}
