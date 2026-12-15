// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 1-core 0-semaphore GDN gate reader (reads ab[0..1] BF16 + dt_bias FP32 + a_neg FP32).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto ab_args = TensorAccessorArgs<0>();
    constexpr auto dt_args = TensorAccessorArgs<ab_args.next_compile_time_args_offset()>();
    constexpr auto an_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();

    const uint32_t ab_addr = get_arg_val<uint32_t>(0);
    const uint32_t dt_addr = get_arg_val<uint32_t>(1);
    const uint32_t an_addr = get_arg_val<uint32_t>(2);
    const uint32_t ab_tile_off = get_arg_val<uint32_t>(3);

    const auto ab_acc = TensorAccessor(ab_args, ab_addr, 2048u);
    const auto dt_acc = TensorAccessor(dt_args, dt_addr, 4096u);
    const auto an_acc = TensorAccessor(an_args, an_addr, 4096u);

    constexpr uint32_t cb_a = 0, cb_b = 1, cb_dt = 2, cb_an = 3;
    cb_reserve_back(cb_a, 1);
    cb_reserve_back(cb_b, 1);
    cb_reserve_back(cb_dt, 1);
    cb_reserve_back(cb_an, 1);

    noc_async_read_page(ab_tile_off, ab_acc, get_write_ptr(cb_a));
    noc_async_read_page(ab_tile_off + 1u, ab_acc, get_write_ptr(cb_b));
    noc_async_read_page(0, dt_acc, get_write_ptr(cb_dt));
    noc_async_read_page(0, an_acc, get_write_ptr(cb_an));
    noc_async_read_barrier();

    cb_push_back(cb_a, 1);
    cb_push_back(cb_b, 1);
    cb_push_back(cb_dt, 1);
    cb_push_back(cb_an, 1);
}
