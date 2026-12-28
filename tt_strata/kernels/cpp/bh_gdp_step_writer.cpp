// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Fused Blackhole Gated DeltaProduct (GDP) decode step WRITER (NCRISC).
// One core per local head (H_loc cores).
// Reads the head's 8 FP32 state tiles into cb_s0 in parallel with BRISC,
// then writes the updated 8 FP32 state tiles in place and 2 BF16 output tiles.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    uint32_t a = 0u;
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h      = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096u;
    constexpr uint32_t BF_TILE   = 2048u;
    constexpr uint32_t cb_s0     = 0u;
    constexpr uint32_t cb_out    = 16u;
    constexpr uint32_t cb_sout   = 17u;

    const auto s_acc = TensorAccessor(s_args, s_addr, FP32_TILE);
    const auto o_acc = TensorAccessor(o_args, o_addr, BF_TILE);

    // Read 8 FP32 state tiles for head h into cb_s0 (overlaps BRISC input reads).
    cb_reserve_back(cb_s0, 8u);
    const uint32_t s0_ptr = get_write_ptr(cb_s0);
    for (uint32_t t = 0u; t < 8u; ++t) {
        noc_async_read_page(h * 8u + t, s_acc, s0_ptr + t * FP32_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_s0, 8u);

    // Write updated 8 FP32 state tiles back in place while TRISC runs q @ S + RMSNorm.
    cb_wait_front(cb_sout, 8u);
    const uint32_t sn_ptr = get_read_ptr(cb_sout);
    for (uint32_t t = 0u; t < 8u; ++t) {
        noc_async_write_page(h * 8u + t, s_acc, sn_ptr + t * FP32_TILE);
    }

    // Write 2 BF16 output tiles for head h.
    cb_wait_front(cb_out, 2u);
    const uint32_t out_ptr = get_read_ptr(cb_out);
    for (uint32_t vt = 0u; vt < 2u; ++vt) {
        noc_async_write_page(h * 2u + vt, o_acc, out_ptr + vt * BF_TILE);
    }

    noc_async_write_barrier();
    cb_pop_front(cb_sout, 8u);
    cb_pop_front(cb_out, 2u);
}
