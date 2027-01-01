// SPDX-License-Identifier: Apache-2.0
// Mirror _fp32_norm_chunk, including the final FP32-to-BF16 typecast.
#define INP_FLOAT32 1
#include "strata_compat.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"

void kernel_main() {
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t eps = get_compile_time_arg_val(1);
    constexpr uint32_t x = 0, rows = 1, inv = 2, broadcast = 3, out = 16;
    constexpr auto fp32_format = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bf16_format = static_cast<uint32_t>(DataFormat::Float16_b);
    DataflowBuffer x_buf(x), rows_buf(rows), inv_buf(inv), broadcast_buf(broadcast), out_buf(out);
    compute_kernel_hw_startup(x, x, inv);
    copy_init(x);
    inv_buf.reserve_back(1);
    tile_regs_acquire();
    // Accurate TTNN sum(dim=-1) seeds DST0 with tile 0. Each lane sees
    // exactly 207 ordered FP32 adds before the in-tile row reduction.
    // Two SFPU iterations on both top faces cover all of row zero.
    for (uint32_t base = 0; base < 208; base += 4) {
        x_buf.wait_front(4);
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t slot = base + j == 0 ? 0u : 1u;
            copy_tile(x, j, slot);
            square_tile_init();
            square_tile<true, VectorMode::R, 2>(slot);
            if (slot != 0) {
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::Default, true, 2>(0, 1, 0, VectorMode::R);
            }
        }
        x_buf.pop_front(4);
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, 1, 1);

    // FP32 scalar division and epsilon addition, unlike TTNN layernorm's
    // power-of-two head scale and BF16 epsilon column.
    fill_tile_init();
    fill_tile_bitcast(1, width);
    div_binary_tile_init();
    div_binary_tile(0, 1, 0);
    fill_tile_init();
    fill_tile_bitcast(1, eps);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    rsqrt_tile_init();
    rsqrt_tile<ckernel::RsqrtMode::Default>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, inv);
    tile_regs_release();
    inv_buf.push_back(1);

    broadcast_buf.wait_front(1);
    pack_reconfig_data_format(out);
    for (uint32_t i = 0; i < 13; ++i) {
        rows_buf.wait_front(1);
        out_buf.reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(rows);
        copy_init(rows);
        copy_tile(rows, 0, 0);
        reconfig_data_format_srca(broadcast);
        copy_init(broadcast);
        copy_tile(broadcast, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        typecast_tile_init<fp32_format, bf16_format>();
        typecast_tile<fp32_format, bf16_format>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
        out_buf.push_back(1);
        rows_buf.pop_front(1);
    }
    broadcast_buf.pop_front(1);
}
