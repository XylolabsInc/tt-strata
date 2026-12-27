// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 16-core 0-sem fused scalar-sigmoid-gated residual add:
//   y[0,0,0,0:H] = yr[0,0,0,0:H] + sigmoid(sg_f32[sg_tile_off, 0]) * sh[0,0,0,0:H]
// Replaces shared_gate linear + sigmoid + mul + add (4 ops) with 1 L1 kernel.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
inline float u32_to_f32(uint32_t u) { union { float f; uint32_t u; } v; v.u = u; return v.f; }
inline uint32_t f32_to_u32(float x) { union { float f; uint32_t u; } v; v.f = x; return v.u; }
inline float bf16_to_f32(uint16_t h) { return u32_to_f32(static_cast<uint32_t>(h) << 16); }
inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
// Accurate scalar expf for |x| <= 80 (exact to <1e-6 relative error)
inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) x = 80.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    float kf = x * LOG2E;
    int32_t k = static_cast<int32_t>(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = x - static_cast<float>(k) * LN2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t pow2 = static_cast<uint32_t>(k + 127) << 23;
    return p * u32_to_f32(pow2);
}
inline float scalar_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = fast_expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = fast_expf(x);
        return e / (1.0f + e);
    }
}
}  // namespace

void kernel_main() {
    constexpr bool SG_FP32 = get_compile_time_arg_val(0) != 0;
    constexpr auto yr_args = TensorAccessorArgs<1>();
    constexpr auto sh_args = TensorAccessorArgs<yr_args.next_compile_time_args_offset()>();
    constexpr auto sg_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<sg_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t yr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sh_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sg_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);
    const uint32_t sg_tile_off = get_arg_val<uint32_t>(a++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t SG_TILE = SG_FP32 ? 4096u : 2048u;
    const auto yr_acc = TensorAccessor(yr_args, yr_addr, BF_TILE);
    const auto sh_acc = TensorAccessor(sh_args, sh_addr, BF_TILE);
    const auto sg_acc = TensorAccessor(sg_args, sg_addr, SG_TILE);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t l_sg = scr;                         // 64 B
    const uint32_t l_yr = scr + 64u;                   // n_own * 128 B
    const uint32_t l_sh = l_yr + n_own * 128u;         // n_own * 128 B
    const uint32_t l_out = (l_sh + n_own * 128u + 63u) & ~63u; // n_own * 2048 B

    noc_async_read(sg_acc.get_noc_addr(sg_tile_off), l_sg, 32u);
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint64_t ya = yr_acc.get_noc_addr(t0 + i);
        const uint64_t sa = sh_acc.get_noc_addr(t0 + i);
        noc_async_read(ya, l_yr + i * 128u, 32u);
        noc_async_read(ya + 512u, l_yr + i * 128u + 64u, 32u);
        noc_async_read(sa, l_sh + i * 128u, 32u);
        noc_async_read(sa + 512u, l_sh + i * 128u + 64u, 32u);
    }
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < n_own * BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = n_own * BF_TILE - off;
        noc_async_read(z, l_out + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const float sg_val = SG_FP32
        ? u32_to_f32(*reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_sg))
        : bf16_to_f32(*reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(l_sg));
    const float g = scalar_sigmoid(sg_val);

    for (uint32_t i = 0; i < n_own; ++i) {
        const tt_l1_ptr uint16_t* y0 = reinterpret_cast<const tt_l1_ptr uint16_t*>(l_yr + i * 128u);
        const tt_l1_ptr uint16_t* y1 = reinterpret_cast<const tt_l1_ptr uint16_t*>(l_yr + i * 128u + 64u);
        const tt_l1_ptr uint16_t* s0 = reinterpret_cast<const tt_l1_ptr uint16_t*>(l_sh + i * 128u);
        const tt_l1_ptr uint16_t* s1 = reinterpret_cast<const tt_l1_ptr uint16_t*>(l_sh + i * 128u + 64u);
        const uint32_t dst = l_out + i * BF_TILE;
        auto* d0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        auto* d1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst + 512u);
        for (uint32_t c = 0; c < 16u; ++c) {
            d0[c] = f32_to_bf16_rne(bf16_to_f32(y0[c]) + g * bf16_to_f32(s0[c]));
            d1[c] = f32_to_bf16_rne(bf16_to_f32(y1[c]) + g * bf16_to_f32(s1[c]));
        }
        strata::store_done(d1 + 14u);
        noc_async_write_page(t0 + i, out_acc, dst);
    }
    noc_async_write_barrier();
}
