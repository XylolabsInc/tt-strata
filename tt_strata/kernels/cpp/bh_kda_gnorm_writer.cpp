// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore H_loc-core L1 KDA Gated RMSNorm WRITER (NCRISC).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t h      = get_arg_val<uint32_t>(1);
    constexpr uint32_t BF_TILE = 2048;
    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
    constexpr uint32_t cb_y = 19;
    cb_wait_front(cb_y, 4);
    const uint32_t y_ptr = get_read_ptr(cb_y);
    for (uint32_t t = 0; t < 4u; ++t) {
        noc_async_write_page(h * 4u + t, y_acc, y_ptr + t * BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_y, 4);
}
