// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore multicore KDA fused decode step WRITER (NCRISC).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h      = get_arg_val<uint32_t>(a++);
    const uint32_t vc     = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096;
    const auto s_acc = TensorAccessor(s_args, s_addr, FP32_TILE);
    const auto o_acc = TensorAccessor(o_args, o_addr, FP32_TILE);

    constexpr uint32_t cb_s0 = 0, cb_sout = 31, cb_o = 15;

    cb_reserve_back(cb_s0, 4);
    const uint32_t s0_ptr = get_write_ptr(cb_s0);
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        noc_async_read_page(h * 16u + kt * 4u + vc, s_acc, s0_ptr + kt * FP32_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_s0, 4);

    cb_wait_front(cb_sout, 4);
    const uint32_t sn_ptr = get_read_ptr(cb_sout);
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        noc_async_write_page(h * 16u + kt * 4u + vc, s_acc, sn_ptr + kt * FP32_TILE);
    }

    cb_wait_front(cb_o, 1);
    noc_async_write_page(h * 4u + vc, o_acc, get_read_ptr(cb_o));

    noc_async_write_barrier();
    cb_pop_front(cb_sout, 4);
    cb_pop_front(cb_o, 1);
}
