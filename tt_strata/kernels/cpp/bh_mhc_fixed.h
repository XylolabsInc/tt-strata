// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#pragma once

#include <cstdint>

namespace mhc_fixed {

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
