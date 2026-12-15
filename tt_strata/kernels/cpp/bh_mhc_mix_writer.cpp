// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore Writer for MHC collapse / fused inject.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n_own = get_arg_val<uint32_t>(2);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t cb_out = 16;
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);

    for (uint32_t i = 0; i < n_own; ++i) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(t0 + i, out_acc, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
