// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 1-core 0-semaphore GDN gate writer (writes gdec & beta FP32 TILE).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto gdec_args = TensorAccessorArgs<0>();
    constexpr auto beta_args = TensorAccessorArgs<gdec_args.next_compile_time_args_offset()>();

    const uint32_t gdec_addr = get_arg_val<uint32_t>(0);
    const uint32_t beta_addr = get_arg_val<uint32_t>(1);

    const auto gdec_acc = TensorAccessor(gdec_args, gdec_addr, 4096u);
    const auto beta_acc = TensorAccessor(beta_args, beta_addr, 4096u);

    constexpr uint32_t cb_gdec = 16, cb_beta = 17;
    cb_wait_front(cb_gdec, 1);
    noc_async_write_page(0, gdec_acc, get_read_ptr(cb_gdec));
    cb_wait_front(cb_beta, 1);
    noc_async_write_page(0, beta_acc, get_read_ptr(cb_beta));
    noc_async_write_barrier();
    cb_pop_front(cb_gdec, 1);
    cb_pop_front(cb_beta, 1);
}
