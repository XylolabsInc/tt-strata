// SPDX-License-Identifier: Apache-2.0
// The four-tile, no-weight RMS path in TTNN layernorm. Keep the FP32
// pack/unpack boundaries, including default FPU unpack on rebroadcast.
#include "strata_compat.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

namespace {
template <uint32_t count>
ALWI void publish(DataflowBuffer& buffer) {
    const uint32_t cb = buffer.get_id();
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < count; ++t) pack_tile(t, cb);
    tile_regs_release();
    buffer.push_back(count);
}
}

void kernel_main() {
    constexpr uint32_t x = 0, ones = 1, eps = 2, square = 3, mean = 4, inv = 5, out = 16;
    constexpr uint32_t inv_width = get_compile_time_arg_val(0);
    DataflowBuffer x_buf(x), ones_buf(ones), eps_buf(eps), square_buf(square);
    DataflowBuffer mean_buf(mean), inv_buf(inv), out_buf(out);
    compute_kernel_hw_startup(x, x, square);
    x_buf.wait_front(4);
    square_buf.reserve_back(4);
    mul_init(x, x, false);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) mul_tiles(x, x, t, t, t);
    publish<4>(square_buf);

    ones_buf.wait_front(1);
    mean_buf.reserve_back(1);
    pack_reconfig_data_format(mean);
    tile_regs_acquire();
    // REDUCE_ROW SUM uses the scaler in SrcA and the squares in SrcB.
    reconfig_data_format(ones, square);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(square, ones, mean);
    square_buf.wait_front(4);
    for (uint32_t t = 0; t < 4; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(square, ones, t, 0, 0);
    }
    square_buf.pop_front(4);
    // Scale once in DEST and keep the reduction mask through the mean pack.
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_width);
    publish<1>(mean_buf);
    reduce_uninit();
    ones_buf.pop_front(1);

    mean_buf.wait_front(1);
    eps_buf.wait_front(1);
    inv_buf.reserve_back(1);
    reconfig_data_format(mean, eps);
    add_init(mean, eps);
    pack_reconfig_data_format(inv);
    tile_regs_acquire();
    add_tiles(mean, eps, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile<ckernel::RsqrtMode::Default>(0);
    publish<1>(inv_buf);
    mean_buf.pop_front(1);
    eps_buf.pop_front(1);

    inv_buf.wait_front(1);
    out_buf.reserve_back(4);
    // Column broadcast takes the input in SrcA and the inverse in SrcB.
    reconfig_data_format(x, inv);
    mul_bcast_cols_init(x, inv);
    pack_reconfig_data_format(out);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) mul_tiles_bcast_cols(x, inv, t, 0, t);
    publish<4>(out_buf);
    inv_buf.pop_front(1);
    x_buf.pop_front(4);
}
