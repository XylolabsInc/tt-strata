// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#pragma once
#include <cstdint>

namespace wave2 {
struct CodeWord {
    uint32_t low_index, low_shift, high_index, high_shift, count;
};

template <uint32_t IT>
constexpr CodeWord code_word(uint32_t col, uint32_t cols, uint32_t block) {
    static_assert(IT == 40u || IT == 48u || IT == 64u);
    constexpr uint32_t full16 = IT / 16u, full32 = IT / 32u, rem = IT % 16u;
    CodeWord out{};
    out.count = block < full16 ? 16u : rem;
    if (block < full16) out.low_index = block * cols + col;
    else {
        constexpr uint32_t per = rem ? 16u / rem : 1u;
        out.low_index = full16 * cols + col / per;
        out.low_shift = 2u * (col % per) * rem;
    }
    if (block < full32 * 2u) {
        out.high_index = (block / 2u) * cols + col;
        out.high_shift = (block % 2u) * 16u;
    } else if (block < full16) {
        out.high_index = full32 * cols + col / 2u;
        out.high_shift = (col % 2u) * 16u;
    } else {
        constexpr uint32_t per = rem ? 32u / rem : 1u;
        out.high_index = full32 * cols + ((full16 % 2u) ? (cols + 1u) / 2u : 0u) + col / per;
        out.high_shift = (col % per) * rem;
    }
    return out;
}
}  // namespace wave2
