// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Writer for 0-sem fused scalar-sigmoid-gated residual add + dense decode row pack.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t pt = get_arg_val<uint32_t>(1);

    constexpr uint32_t BF_TILE = 2048u;
    constexpr uint32_t cb_out = 16;
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);

    cb_wait_front(cb_out, 1);
    noc_async_write_page(pt, out_acc, get_read_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
