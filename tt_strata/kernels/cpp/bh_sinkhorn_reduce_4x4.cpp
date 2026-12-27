// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 1-core BRISC Reduce + RMS-Scale + Q3.29 Fixed-Point Sinkhorn-Knopp (20 iters).
// Replaces mhc_rms_flat + projection + soft-float Sinkhorn with fixed-point reduce+Sinkhorn.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {

inline uint32_t f32_to_u32(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return v.u;
}

inline float u32_to_f32(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Convert Q3.29 fixed-point integer (x / 2^29, x in [0, 2^30]) directly to BF16 RNE using ZERO soft-float!
inline uint16_t q29_to_bf16_rne(uint32_t x) {
    if (x == 0u) return 0u;
    int lz = __builtin_clz(x);  // MSB at bit (31 - lz)
    int exp_unb = (31 - lz) - 29;
    // Shift so MSB lands at bit 31 (32-bit normalized mantissa: bit 31 = implicit 1, bits 30..24 = 7 mantissa bits)
    uint32_t norm = x << lz;
    uint32_t mant7 = (norm >> 24) & 0x7Fu;
    uint32_t rem = norm & 0xFFFFFFu;
    if (rem > 0x800000u || (rem == 0x800000u && (mant7 & 1u))) {
        mant7 += 1u;
        if (mant7 >= 128u) {
            mant7 = 0u;
            exp_unb += 1;
        }
    }
    uint32_t exp_b = static_cast<uint32_t>(exp_unb + 127);
    return static_cast<uint16_t>((exp_b << 7) | mant7);
}

// IEEE-754 fast rsqrt (<1e-7 rel err, 3 Newton-Raphson iterations)
inline float fast_rsqrtf(float x) {
    float xhalf = 0.5f * x;
    uint32_t i = 0x5f375a86u - (f32_to_u32(x) >> 1);
    float y = u32_to_f32(i);
    y = y * (1.5f - xhalf * y * y);
    y = y * (1.5f - xhalf * y * y);
    y = y * (1.5f - xhalf * y * y);
    return y;
}

inline float fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float t = x * 1.4426950408889634f;
    const int32_t k = (t >= 0.0f) ? static_cast<int32_t>(t + 0.5f) : static_cast<int32_t>(t - 0.5f);
    const float r = x - static_cast<float>(k) * 0.6931471805599453f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * 0.16666667f));
    const uint32_t s = static_cast<uint32_t>(k + 127) << 23;
    return p * u32_to_f32(s);
}

inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + fast_expf(-x));
    } else {
        float e = fast_expf(x);
        return e / (1.0f + e);
    }
}

inline uint32_t q29_div_recip(uint32_t d, int& sh_out) {
    static constexpr uint32_t kLut[32] = {
        0x7E07E07Eu, 0x7A44C6B0u, 0x76B981DBu, 0x73615A24u,
        0x70381C0Eu, 0x6D3A06D4u, 0x6A63BD82u, 0x67B23A54u,
        0x6522C3F3u, 0x62B2E43Eu, 0x60606060u, 0x5E293206u,
        0x5C0B8170u, 0x5A05A05Au, 0x58160581u, 0x563B48C2u,
        0x54741FACu, 0x52BF5A81u, 0x511BE196u, 0x4F88B2F4u,
        0x4E04E04Eu, 0x4C8F8D29u, 0x4B27ED36u, 0x49CD42E2u,
        0x487EDE05u, 0x473C1AB7u, 0x46046046u, 0x44D72045u,
        0x43B3D5B0u, 0x429A042Au, 0x4189374Cu, 0x40810204u,
    };
    int sh = __builtin_clz(d);
    uint32_t dn = d << sh;  // in [2^31, 2^32 - 1]
    sh_out = 32 - sh;       // in [1, 32]
    uint32_t x = kLut[(dn >> 26) & 31u];
    // 3 Newton-Raphson iterations in Q2.30 (max 1 ULP err in Q3.29, zero 64-bit divisions!)
    uint32_t prod = static_cast<uint32_t>((static_cast<uint64_t>(dn) * x) >> 32);
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * (0x80000000u - prod)) >> 30);
    prod = static_cast<uint32_t>((static_cast<uint64_t>(dn) * x) >> 32);
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * (0x80000000u - prod)) >> 30);
    prod = static_cast<uint32_t>((static_cast<uint64_t>(dn) * x) >> 32);
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * (0x80000000u - prod)) >> 30);
    return (x + 1u) >> 1;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t N_PART = get_compile_time_arg_val(0);  // 16
    constexpr uint32_t ITERS = get_compile_time_arg_val(1);   // 20
    constexpr auto part_args = TensorAccessorArgs<2>();
    constexpr auto param_args = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();
    constexpr auto pre_args = TensorAccessorArgs<param_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t part_addr = get_arg_val<uint32_t>(a++);
    const uint32_t param_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pre_addr = get_arg_val<uint32_t>(a++);
    const uint32_t post_addr = get_arg_val<uint32_t>(a++);
    const uint32_t comb_addr = get_arg_val<uint32_t>(a++);
    const float inv_n_elem = u32_to_f32(get_arg_val<uint32_t>(a++));
    const float rms_eps = u32_to_f32(get_arg_val<uint32_t>(a++));

    constexpr uint32_t PAGE_BYTES = 128;
    constexpr uint32_t BF16_TILE = 2048;

    const auto part_acc = TensorAccessor(part_args, part_addr, PAGE_BYTES);
    const auto param_acc = TensorAccessor(param_args, param_addr, PAGE_BYTES);
    const auto pre_acc = TensorAccessor(pre_args, pre_addr, BF16_TILE);
    const auto post_acc = TensorAccessor(post_args, post_addr, BF16_TILE);
    const auto comb_acc = TensorAccessor(comb_args, comb_addr, BF16_TILE);

    // Scratch CB 0: 3 pages of 4096 B (12 KiB)
    //   [0..2047]     part_l1 (16 * 128 B = 2048 B)
    //   [2048..2175]  param_l1 (128 B)
    //   [4096..6143]  pre_l1 (2048 B)
    //   [6144..8191]  post_l1 (2048 B)
    //   [8192..10239] comb_l1 (2048 B)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 4);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t part_l1 = base;
    const uint32_t param_l1 = base + 4096u;
    const uint32_t pre_l1 = base + 6144u;
    const uint32_t post_l1 = base + 8192u;
    const uint32_t comb_l1 = base + 10240u;

    for (uint32_t i = 0; i < N_PART; ++i) {
        noc_async_read_page(i, part_acc, part_l1 + i * PAGE_BYTES);
    }
    noc_async_read_page(0, param_acc, param_l1);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < 6144u; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (6144u - off < MEM_ZEROS_SIZE) ? (6144u - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, pre_l1 + off, n);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const float* pt = reinterpret_cast<const float*>(part_l1);
    const float* par = reinterpret_cast<const float*>(param_l1);

    float pv[24];
    for (uint32_t j = 0; j < 24u; ++j) pv[j] = pt[j];
    float sum_sq = pt[24];
    for (uint32_t i = 1; i < N_PART; ++i) {
        const float* row = pt + i * 32u;
        for (uint32_t j = 0; j < 24u; ++j) pv[j] += row[j];
        sum_sq += row[24];
    }

    const float inv_rms = fast_rsqrtf(sum_sq * inv_n_elem + rms_eps);
    const float pre_s = par[24] * inv_rms;
    const float post_s = par[25] * inv_rms;
    const float comb_s = par[26] * inv_rms;
    const float hc_eps = par[27];

    float pre[4], post[4];
    for (uint32_t i = 0; i < 4u; ++i) {
        pre[i] = fast_sigmoid(pv[i] * pre_s + par[i]) + hc_eps;
        post[i] = 2.0f * fast_sigmoid(pv[4u + i] * post_s + par[4u + i]);
    }

    // Initial row-softmax -> convert to Q3.29 fixed-point for 100x faster hardware integer Sinkhorn!
    constexpr float Q29_SCALE = 536870912.0f;  // 2^29
    const uint32_t eps_q = static_cast<uint32_t>(hc_eps * Q29_SCALE + 0.5f);
    uint32_t cq[4][4];
    for (uint32_t r = 0; r < 4u; ++r) {
        float rv[4];
        float mx = -1e30f;
        for (uint32_t c = 0; c < 4u; ++c) {
            float v = pv[8u + r * 4u + c] * comb_s + par[8u + r * 4u + c];
            rv[c] = v;
            if (v > mx) mx = v;
        }
        float s = 0.0f;
        for (uint32_t c = 0; c < 4u; ++c) {
            rv[c] = fast_expf(rv[c] - mx);
            s += rv[c];
        }
        float inv_s = Q29_SCALE / s;
        for (uint32_t c = 0; c < 4u; ++c) {
            cq[r][c] = static_cast<uint32_t>(rv[c] * inv_s + 0.5f) + eps_q;
        }
    }

    // Q3.29 integer Sinkhorn-Knopp: first col-norm, then (ITERS - 1) x (row-norm + col-norm)
    for (uint32_t c = 0; c < 4u; ++c) {
        uint32_t d = cq[0][c] + cq[1][c] + cq[2][c] + cq[3][c] + eps_q;
        int sh;
        uint32_t inv_q = q29_div_recip(d, sh);
        for (uint32_t r = 0; r < 4u; ++r) {
            cq[r][c] = static_cast<uint32_t>((static_cast<uint64_t>(cq[r][c]) * inv_q) >> sh);
        }
    }
    for (uint32_t it = 1; it < ITERS; ++it) {
        for (uint32_t r = 0; r < 4u; ++r) {
            uint32_t d = cq[r][0] + cq[r][1] + cq[r][2] + cq[r][3] + eps_q;
            int sh;
            uint32_t inv_q = q29_div_recip(d, sh);
            for (uint32_t c = 0; c < 4u; ++c) {
                cq[r][c] = static_cast<uint32_t>((static_cast<uint64_t>(cq[r][c]) * inv_q) >> sh);
            }
        }
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = cq[0][c] + cq[1][c] + cq[2][c] + cq[3][c] + eps_q;
            int sh;
            uint32_t inv_q = q29_div_recip(d, sh);
            for (uint32_t r = 0; r < 4u; ++r) {
                cq[r][c] = static_cast<uint32_t>((static_cast<uint64_t>(cq[r][c]) * inv_q) >> sh);
            }
        }
    }

    volatile tt_l1_ptr uint16_t* o_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pre_l1);
    volatile tt_l1_ptr uint16_t* o_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(post_l1);
    volatile tt_l1_ptr uint16_t* o_comb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(comb_l1);
    for (uint32_t i = 0; i < 4u; ++i) {
        o_pre[i] = f32_to_bf16_rne(pre[i]);
        o_post[i * 16u] = f32_to_bf16_rne(post[i]);
    }
    for (uint32_t r = 0; r < 4u; ++r) {
        for (uint32_t c = 0; c < 4u; ++c) {
            o_comb[r * 16u + c] = q29_to_bf16_rne(cq[c][r]);
        }
    }

    strata::store_done(o_comb + 50u);
    noc_async_write(pre_l1, pre_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write(post_l1, post_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write(comb_l1, comb_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write_barrier();
}
