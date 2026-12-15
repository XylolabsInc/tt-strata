// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore multicore fused slice + clamp + SwiGLU READER (1 core/tile).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto gu_args = TensorAccessorArgs<1>();
    const uint32_t gu_addr = get_arg_val<uint32_t>(0);
    const uint32_t t       = get_arg_val<uint32_t>(1);
    const auto gu_acc = TensorAccessor(gu_args, gu_addr, 2048u);
    constexpr uint32_t cb_g = 0, cb_u = 1;
    cb_reserve_back(cb_g, 1);
    cb_reserve_back(cb_u, 1);
    noc_async_read_page(t, gu_acc, get_write_ptr(cb_g));
    noc_async_read_page(NT + t, gu_acc, get_write_ptr(cb_u));
    noc_async_read_barrier();
    cb_push_back(cb_g, 1);
    cb_push_back(cb_u, 1);
}
