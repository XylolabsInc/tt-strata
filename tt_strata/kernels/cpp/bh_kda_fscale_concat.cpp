// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore BRISC KDA fused f-scale + concat kernel for Blackhole.
// Inputs:
//   conv_3d [1, 1, 3*QL] BF16 TILE (3*QT tiles)
//   f_raw   [1, 1, 1, QL] BF16 TILE (QT tiles)
//   dt_rm   [1, 1, QT, 32] FP32 ROW_MAJOR (128 B/tile)
//   ea_rm   [1, 1, QT, 32] FP32 ROW_MAJOR (128 B/tile)
// Output:
//   x_kda   [1, 1, 4*QL] BF16 TILE (4*QT tiles: [0..3*QT-1]=conv_3d, [3*QT..4*QT-1]=bf16((fp32(f_raw)+dt)*ea))

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {

inline float u32_to_f32(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

inline uint32_t f32_to_u32(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return v.u;
}

inline float bf16_to_f32(uint16_t h) {
    return u32_to_f32(static_cast<uint32_t>(h) << 16);
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t QT = get_compile_time_arg_val(0);
    constexpr auto conv_args = TensorAccessorArgs<1>();
    constexpr auto f_args = TensorAccessorArgs<conv_args.next_compile_time_args_offset()>();
    constexpr auto dt_args = TensorAccessorArgs<f_args.next_compile_time_args_offset()>();
    constexpr auto ea_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ea_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t conv_addr = get_arg_val<uint32_t>(a++);
    const uint32_t f_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dt_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ea_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_tiles = get_arg_val<uint32_t>(a++);
    const uint32_t f_tile_off = get_arg_val<uint32_t>(a++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t C_TILES = 3u * QT;
    const auto conv_acc = TensorAccessor(conv_args, conv_addr, BF_TILE);
    const auto f_acc = TensorAccessor(f_args, f_addr, BF_TILE);
    const auto dt_acc = TensorAccessor(dt_args, dt_addr, 128u);
    const auto ea_acc = TensorAccessor(ea_args, ea_addr, 128u);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);

    // Scratch CB 0: 2 pages of 2048 B:
    //   page 0 [0..2047]:     tile buffer (conv copy or f_out tile)
    //   page 1 [2048..4095]:  dt (128 B) + ea (128 B) + f_row0 staging (128 B)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 2);
    const uint32_t buf_l1 = get_write_ptr(cb_scr);
    const uint32_t dt_l1 = buf_l1 + 2048u;
    const uint32_t ea_l1 = buf_l1 + 2176u;
    const uint32_t f0_l1 = buf_l1 + 2304u;
    const uint32_t f1_l1 = buf_l1 + 2368u;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    for (uint32_t i = 0; i < n_tiles; ++i) {
        const uint32_t t = t0 + i;
        if (t < C_TILES) {
            noc_async_read_page(t, conv_acc, buf_l1);
            noc_async_read_barrier();
            noc_async_write_page(t, out_acc, buf_l1);
            noc_async_write_barrier();
        } else {
            const uint32_t ft = t - C_TILES;
            // Zero output tile then compute row 0 of scaled f
            for (uint32_t zo = 0; zo < BF_TILE; zo += MEM_ZEROS_SIZE) {
                noc_async_read(z, buf_l1 + zo, (BF_TILE - zo < MEM_ZEROS_SIZE) ? (BF_TILE - zo) : MEM_ZEROS_SIZE);
            }
            const uint64_t fa = f_acc.get_noc_addr(f_tile_off + ft);
            noc_async_read(fa, f0_l1, 64u);
            noc_async_read(fa + 512u, f1_l1, 64u);
            noc_async_read(dt_acc.get_noc_addr(ft), dt_l1, 128u);
            noc_async_read(ea_acc.get_noc_addr(ft), ea_l1, 128u);
            noc_async_read_barrier();
            invalidate_l1_cache();

            const volatile tt_l1_ptr uint16_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(f0_l1);
            const volatile tt_l1_ptr uint16_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(f1_l1);
            const volatile tt_l1_ptr float* dtp = reinterpret_cast<const volatile tt_l1_ptr float*>(dt_l1);
            const volatile tt_l1_ptr float* eap = reinterpret_cast<const volatile tt_l1_ptr float*>(ea_l1);
            volatile tt_l1_ptr uint16_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_l1);
            volatile tt_l1_ptr uint16_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_l1 + 512u);
            for (uint32_t c = 0; c < 16u; ++c) {
                d0[c] = f32_to_bf16_rne((bf16_to_f32(s0[c]) + dtp[c]) * eap[c]);
                d1[c] = f32_to_bf16_rne((bf16_to_f32(s1[c]) + dtp[16u + c]) * eap[16u + c]);
            }
            strata::store_done(d1 + 14u);
            noc_async_write_page(t, out_acc, buf_l1);
            noc_async_write_barrier();
        }
    }
}
