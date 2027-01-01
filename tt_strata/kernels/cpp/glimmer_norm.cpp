// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
// Each worker keeps 16 complete token rows in L1.
// The accurate FP32 sum folds across tiles before reducing within a tile.
#include <cstdint>

constexpr uint32_t x = 0, gamma_cb = 1, factor = 2, expanded = 3, result = 16;
constexpr uint32_t columns = 208;
// A worker reads either half of every tile into the top two faces.
// Only those 16 rows are written back at the corresponding byte offset.
constexpr uint32_t half_bytes = 1024;

#if defined(GLIMMER_READER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(x_args, get_arg_val<uint32_t>(0), 2048u);
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(1), 2048u);
    const uint32_t first = get_arg_val<uint32_t>(2);
    for (uint32_t i = 0; i < columns; i += 16) {
        cb_reserve_back(x, 16);
        const uint32_t dst = get_write_ptr(x);
        for (uint32_t t = 0; t < 16; ++t) {
            const uint64_t src = input.get_noc_addr(first + i + t) + get_arg_val<uint32_t>(3);
            noc_async_read(src, dst + t * 2048, half_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(x, 16);
    }
    for (uint32_t i = 0; i < columns; i += 16) {
        cb_reserve_back(gamma_cb, 16);
        const uint32_t dst = get_write_ptr(gamma_cb);
        for (uint32_t t = 0; t < 16; ++t) noc_async_read_page(i + t, weights, dst + t * 2048);
        noc_async_read_barrier();
        cb_push_back(gamma_cb, 16);
    }
}

#elif defined(GLIMMER_WRITER)
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048u);
    const uint32_t first = get_arg_val<uint32_t>(1);
    cb_wait_front(factor, 1);
    cb_reserve_back(expanded, 1);
    invalidate_l1_cache();
    const auto* inv = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(factor));
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(expanded));
    // Replicate the FP32 bits along each row without truncating the
    // inverse in a lower-precision broadcast.
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t base = r * 16;
        const uint32_t bits = inv[base];
        for (uint32_t c = 0; c < 16; ++c) {
            dst[base + c] = bits;
            dst[base + c + 256] = bits;
        }
    }
    strata::store_done(dst + 511);
    cb_push_back(expanded, 1);
    cb_pop_front(factor, 1);
    for (uint32_t i = 0; i < columns; i += 8) {
        cb_wait_front(result, 8);
        for (uint32_t t = 0; t < 8; ++t) {
            const uint64_t addr = output.get_noc_addr(first + i + t) + get_arg_val<uint32_t>(2);
            const uint32_t src = get_read_ptr(result) + t * 2048;
            noc_async_write(src, addr, half_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(result, 8);
    }
}

#elif defined(GLIMMER_COMPUTE)
#define INP_FLOAT32 1
#include "strata_compat.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"

void kernel_main() {
    constexpr auto faces = VectorMode::R;
    constexpr auto fp = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bf = static_cast<uint32_t>(DataFormat::Float16_b);
    compute_kernel_hw_startup(x, x, factor);
    copy_init(x);
    cb_reserve_back(factor, 1);
    tile_regs_acquire();
    // Match the accurate sum across columns. Accumulate the 208
    // squares in tile order per lane, then reduce lanes within the row.
    for (uint32_t base = 0; base < columns; base += 16) {
        cb_wait_front(x, base + 16);
        for (uint32_t j = base; j < base + 16; ++j) {
            const uint32_t slot = j == 0 ? 0 : 1;
            copy_tile(x, j, slot);
            square_tile_init();
            square_tile<true, faces, 8>(slot);
            if (j != 0) {
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::Default, true, 8>(0, 1, 0, faces);
            }
        }
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, 1, 1);
    fill_tile_init();
    fill_tile_bitcast(1, get_compile_time_arg_val(0));
    div_binary_tile_init();
    div_binary_tile(0, 1, 0);
    fill_tile_init();
    fill_tile_bitcast(1, get_compile_time_arg_val(1));
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    rsqrt_tile_init();
    rsqrt_tile<ckernel::RsqrtMode::Default>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, factor);
    tile_regs_release();
    cb_push_back(factor, 1);

    // Multiply by the inverse and then the learned scale. Round once.
    cb_wait_front(expanded, 1);
    pack_reconfig_data_format(result);
    for (uint32_t j = 0; j < columns; j += 2) {
        if (j % 16 == 0) cb_wait_front(gamma_cb, 16);
        cb_reserve_back(result, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(expanded);
        copy_init(expanded);
        copy_tile(expanded, 0, 4);
        reconfig_data_format_srca(x);
        copy_init(x);
        for (uint32_t i = 0; i < 2; ++i) {
            copy_tile(x, j + i, i);
            copy_tile(gamma_cb, j % 16 + i, i + 2);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < 2; ++i) {
            mul_binary_tile<true, 8>(i, 4, i, faces);
            mul_binary_tile<true, 8>(i, i + 2, i, faces);
        }
        typecast_tile_init<fp, bf>();
        typecast_tile<fp, bf>(0);
        typecast_tile<fp, bf>(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, result);
        pack_tile(1, result);
        tile_regs_release();
        cb_push_back(result, 2);
        if (j % 16 == 14) cb_pop_front(gamma_cb, 16);
    }
    cb_pop_front(expanded, 1);
    cb_pop_front(x, columns);
}
#endif
