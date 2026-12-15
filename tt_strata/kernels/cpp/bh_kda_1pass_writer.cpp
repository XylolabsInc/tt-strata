// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore H_loc-core 1-PASS fused KDA + GatedRMSNorm WRITER (NCRISC).
// Double-buffered streaming of 16 FP32 state tiles (vc=0..3) + final 4 BF16 output tiles!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto state_args = TensorAccessorArgs<0>();
    constexpr auto y_args     = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t h          = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096;
    constexpr uint32_t BF_TILE   = 2048;
    constexpr uint32_t cb_s0 = 0, cb_sn_out = 30, cb_y = 31;

    const auto state_acc = TensorAccessor(state_args, state_addr, FP32_TILE);
    const auto y_acc     = TensorAccessor(y_args, y_addr, BF_TILE);

    auto issue_s_read = [&](uint32_t vc) {
        cb_reserve_back(cb_s0, 4);
        const uint32_t dst = get_write_ptr(cb_s0);
        const uint32_t base = h * 16u + vc;
        for (uint32_t kt = 0; kt < 4u; ++kt) {
            noc_async_read_page(base + kt * 4u, state_acc, dst + kt * FP32_TILE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_s0, 4);
    };

    // Prefetch vc=0 and vc=1 into double-buffered cb_s0 (8 tiles) while TRISC preps Q/K/V/decay!
    issue_s_read(0);
    issue_s_read(1);

    for (uint32_t vc = 0; vc < 4u; ++vc) {
        if (vc + 2u < 4u) {
            // Wait for vc to finish so slot frees? No, cb_s0 has 8 tiles; wait for TRISC to pop vc first!
        }
        cb_wait_front(cb_sn_out, 4);
        const uint32_t src = get_read_ptr(cb_sn_out);
        const uint32_t base = h * 16u + vc;
        for (uint32_t kt = 0; kt < 4u; ++kt) {
            noc_async_write_page(base + kt * 4u, state_acc, src + kt * FP32_TILE);
        }
        if (vc + 2u < 4u) {
            issue_s_read(vc + 2u);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_sn_out, 4);
    }

    // Write final 4 BF16 gated-RMSNorm output tiles y[h*4 .. h*4+3]!
    cb_wait_front(cb_y, 4);
    const uint32_t yp = get_read_ptr(cb_y);
    for (uint32_t t = 0; t < 4u; ++t) {
        noc_async_write_page(h * 4u + t, y_acc, yp + t * BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_y, 4);
}
