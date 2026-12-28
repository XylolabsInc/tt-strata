// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Reader for 0-sem fused scalar-sigmoid-gated residual add + dense decode row pack.
// One core per dense output tile (32 input tiles packed into one 32x32 BF16 tile).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
inline float u32_to_f32(uint32_t u) { union { float f; uint32_t u; } v; v.u = u; return v.f; }
inline uint32_t f32_to_u32(float x) { union { float f; uint32_t u; } v; v.f = x; return v.u; }
inline float bf16_to_f32(uint16_t h) { return u32_to_f32(static_cast<uint32_t>(h) << 16); }

// Scalar expf for |x| <= 80 (matches bh_gated_add.cpp, <1e-6 relative error).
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
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr bool SG_FP32 = get_compile_time_arg_val(1) != 0;
    constexpr bool YR_DRAM = get_compile_time_arg_val(2) != 0;
    constexpr bool SH_DRAM = get_compile_time_arg_val(3) != 0;
    constexpr auto yr_args = TensorAccessorArgs<4>();
    constexpr auto sh_args = TensorAccessorArgs<yr_args.next_compile_time_args_offset()>();
    constexpr auto sg_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t yr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sh_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sg_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pt = get_arg_val<uint32_t>(a++);
    const uint32_t sg_tile_off = get_arg_val<uint32_t>(a++);

    constexpr uint32_t BF_TILE = 2048u;
    constexpr uint32_t SG_TILE = SG_FP32 ? 4096u : 2048u;
    const auto yr_acc = TensorAccessor(yr_args, yr_addr, BF_TILE);
    const auto sh_acc = TensorAccessor(sh_args, sh_addr, BF_TILE);
    const auto sg_acc = TensorAccessor(sg_args, sg_addr, SG_TILE);

    constexpr uint32_t cb_yr = 0, cb_sh = 1, cb_g = 2, cb_scr = 3;
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t l_sg = scr;             // 64 B, 64B aligned
    const uint32_t l_yr_odd = scr + 64u;   // 2048 B, 64B aligned
    const uint32_t l_sh_odd = scr + 2112u; // 2048 B, 64B aligned

    cb_reserve_back(cb_yr, 1);
    cb_reserve_back(cb_sh, 1);
    const uint32_t dyr = get_write_ptr(cb_yr);
    const uint32_t dsh = get_write_ptr(cb_sh);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);

    noc_async_read(sg_acc.get_noc_addr(sg_tile_off), l_sg, 32u);

    for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t t = pt * 32u + r;
        const uint32_t row_off = (r >> 4) * 1024u + (r & 15u) * 32u;
        // Stage odd rows into 64B-aligned scratch for DRAM reads; L1 reads directly.
        const uint32_t yr_dst = (YR_DRAM && (r & 1u)) ? (l_yr_odd + row_off - 32u) : (dyr + row_off);
        const uint32_t sh_dst = (SH_DRAM && (r & 1u)) ? (l_sh_odd + row_off - 32u) : (dsh + row_off);
        const uint64_t yr_src = (t < KT) ? yr_acc.get_noc_addr(t) : zero;
        const uint64_t sh_src = (t < KT) ? sh_acc.get_noc_addr(t) : zero;
        noc_async_read(yr_src, yr_dst, 32u);
        noc_async_read((t < KT) ? (yr_src + 512u) : zero, yr_dst + 512u, 32u);
        noc_async_read(sh_src, sh_dst, 32u);
        noc_async_read((t < KT) ? (sh_src + 512u) : zero, sh_dst + 512u, 32u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    if constexpr (YR_DRAM) {
        for (uint32_t off = 0; off < BF_TILE; off += 64u) {
            const auto* src = reinterpret_cast<const tt_l1_ptr uint32_t*>(l_yr_odd + off);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dyr + 32u + off);
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8u; ++i) dst[i] = src[i];
        }
        strata::store_done(dyr + 2044u);
    }
    if constexpr (SH_DRAM) {
        for (uint32_t off = 0; off < BF_TILE; off += 64u) {
            const auto* src = reinterpret_cast<const tt_l1_ptr uint32_t*>(l_sh_odd + off);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dsh + 32u + off);
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8u; ++i) dst[i] = src[i];
        }
        strata::store_done(dsh + 2044u);
    }
    cb_push_back(cb_yr, 1);
    cb_push_back(cb_sh, 1);

    const float sg_val = SG_FP32
        ? u32_to_f32(*reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_sg))
        : bf16_to_f32(*reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(l_sg));
    const uint32_t g_bits = f32_to_u32(scalar_sigmoid(sg_val));

    cb_reserve_back(cb_g, 1);
    const uint32_t dg = get_write_ptr(cb_g);
    auto* gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dg);
    for (uint32_t i = 0; i < 1024u; ++i) {
        gp[i] = g_bits;
    }
    strata::store_done(dg + 4092u);
    cb_push_back(cb_g, 1);
}
