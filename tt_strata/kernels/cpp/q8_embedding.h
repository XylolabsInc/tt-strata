// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#pragma once

#include <cstdint>

inline uint16_t expand_q8_embedding(int32_t code, uint32_t scale) {
    const uint32_t sign = (scale & 0x8000u) ^ (code < 0 ? 0x8000u : 0u);
    const uint32_t exponent = (scale >> 7) & 255u;
    const uint32_t significand = (scale & 127u) + (exponent ? 128u : 0u);
    const uint32_t product = (code < 0 ? -code : code) * significand;
    if (product < 128u) {
        return sign | product;  // Signed zero or an exact subnormal.
    }
    const uint32_t shift = 24u - __builtin_clz(product);
    const uint32_t rounded =
        shift ? (product + (1u << (shift - 1)) - 1u + ((product >> shift) & 1u)) >> shift : product;
    // The rounded significand includes the hidden bit and can carry into the next exponent.
    const uint32_t magnitude = ((exponent ? exponent - 1u : 0u) + shift) * 128u + rounded;
    return sign | (magnitude < 0x7F80u ? magnitude : 0x7F80u);
}
