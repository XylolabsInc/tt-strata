// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 1-core BRISC GatedDeltaNet gate kernel for Blackhole.
// Input:  ab_bf16 [1, 1, 1, 2*PAD_V] BF16 TILE (PAD_V == 32: tile 0 = a, tile 1 = b)
//         dt_bias [1, 1, 1, 32] FP32 ROW_MAJOR (128 B)
//         a_neg   [1, 1, 1, 32] FP32 ROW_MAJOR (128 B)
// Output: gdec    [1, 1, 1, 32] FP32 TILE (row 0 cols 0..NV-1 = a_neg * softplus(a + dt_bias))
//         beta    [1, 1, 1, 32] FP32 TILE (row 0 cols 0..NV-1 = sigmoid(b))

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

inline float fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float t = x * 1.4426950408889634f;
    const int32_t k = (t >= 0.0f) ? static_cast<int32_t>(t + 0.5f) : static_cast<int32_t>(t - 0.5f);
    const float r = x - static_cast<float>(k) * 0.6931471805599453f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    const uint32_t s = static_cast<uint32_t>(k + 127) << 23;
    return p * u32_to_f32(s);
}

inline float fast_logf(float v) {
    const uint32_t u = f32_to_u32(v);
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    float m = u32_to_f32((u & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.4142135623730951f) {
        m *= 0.5f;
        e += 1;
    }
    const float z = (m - 1.0f) / (m + 1.0f);
    const float z2 = z * z;
    const float ln_m = 2.0f * z * (1.0f + z2 * (0.333333333f + z2 * 0.2f));
    return ln_m + static_cast<float>(e) * 0.6931471805599453f;
}

inline float fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -10.0f) {
        const float u = fast_expf(x);
        return u * (1.0f - 0.5f * u);
    }
    return fast_logf(1.0f + fast_expf(x));
}

inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + fast_expf(-x));
    }
    const float ex = fast_expf(x);
    return ex / (1.0f + ex);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr auto ab_args = TensorAccessorArgs<1>();
    constexpr auto dt_args = TensorAccessorArgs<ab_args.next_compile_time_args_offset()>();
    constexpr auto an_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto gdec_args = TensorAccessorArgs<an_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<gdec_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t ab_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dt_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t an_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t gdec_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t beta_addr = get_arg_val<uint32_t>(arg++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t FP32_TILE = 4096;
    const auto ab_acc = TensorAccessor(ab_args, ab_addr, BF_TILE);
    const auto dt_acc = TensorAccessor(dt_args, dt_addr, 128u);
    const auto an_acc = TensorAccessor(an_args, an_addr, 128u);
    const auto gdec_acc = TensorAccessor(gdec_args, gdec_addr, FP32_TILE);
    const auto beta_acc = TensorAccessor(beta_args, beta_addr, FP32_TILE);

    // Scratch CB 0: 3 pages of 4096 B:
    //   page 0 [0..4095]:     staging inputs (ab tile0 f0/f1, ab tile1 f0/f1, dt_bias, a_neg)
    //   page 1 [4096..8191]:  gdec FP32 tile (zeroed except row 0)
    //   page 2 [8192..12287]: beta FP32 tile (zeroed except row 0)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 3);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t a_f0 = base + 0u;
    const uint32_t a_f1 = base + 64u;
    const uint32_t b_f0 = base + 128u;
    const uint32_t b_f1 = base + 192u;
    const uint32_t dt_l1 = base + 256u;
    const uint32_t an_l1 = base + 384u;
    const uint32_t gdec_l1 = base + 4096u;
    const uint32_t beta_l1 = base + 8192u;

    // Zero output FP32 tiles via MEM_ZEROS_BASE
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < 8192u; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (8192u - off < MEM_ZEROS_SIZE) ? (8192u - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, gdec_l1 + off, n);
    }

    const uint64_t a0 = ab_acc.get_noc_addr(0);
    const uint64_t a1 = ab_acc.get_noc_addr(1);
    noc_async_read(a0, a_f0, 64u);
    noc_async_read(a0 + 512u, a_f1, 64u);
    noc_async_read(a1, b_f0, 64u);
    noc_async_read(a1 + 512u, b_f1, 64u);
    noc_async_read(dt_acc.get_noc_addr(0), dt_l1, 128u);
    noc_async_read(an_acc.get_noc_addr(0), an_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint16_t* af0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(a_f0);
    const volatile tt_l1_ptr uint16_t* af1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(a_f1);
    const volatile tt_l1_ptr uint16_t* bf0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(b_f0);
    const volatile tt_l1_ptr uint16_t* bf1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(b_f1);
    const volatile tt_l1_ptr float* dtp = reinterpret_cast<const volatile tt_l1_ptr float*>(dt_l1);
    const volatile tt_l1_ptr float* anp = reinterpret_cast<const volatile tt_l1_ptr float*>(an_l1);
    volatile tt_l1_ptr float* gp0 = reinterpret_cast<volatile tt_l1_ptr float*>(gdec_l1);
    volatile tt_l1_ptr float* gp1 = reinterpret_cast<volatile tt_l1_ptr float*>(gdec_l1 + 1024u);
    volatile tt_l1_ptr float* bp0 = reinterpret_cast<volatile tt_l1_ptr float*>(beta_l1);
    volatile tt_l1_ptr float* bp1 = reinterpret_cast<volatile tt_l1_ptr float*>(beta_l1 + 1024u);

    for (uint32_t j = 0; j < NV; ++j) {
        const float av = bf16_to_f32((j < 16u) ? af0[j] : af1[j - 16u]);
        const float bv = bf16_to_f32((j < 16u) ? bf0[j] : bf1[j - 16u]);
        const float gv = anp[j] * fast_softplus(av + dtp[j]);
        const float sv = fast_sigmoid(bv);
        if (j < 16u) {
            gp0[j] = gv;
            bp0[j] = sv;
        } else {
            gp1[j - 16u] = gv;
            bp1[j - 16u] = sv;
        }
    }

    if constexpr (NV > 0u) {
        strata::store_done(NV <= 16u ? bp0 + (NV - 1u) : bp1 + (NV - 17u));
    }
    noc_async_write_page(0, gdec_acc, gdec_l1);
    noc_async_write_page(0, beta_acc, beta_l1);
    noc_async_write_barrier();
}
