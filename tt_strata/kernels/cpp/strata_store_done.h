// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#pragma once

#include <stdint.h>
#include <type_traits>
#include "strata_cb_order.h"

namespace strata {

template <bool Ordered, typename Word>
using CbPayload = std::conditional_t<Ordered, volatile Word, Word>;


// On Blackhole, reading the aligned word overlapping the last L1 store
// orders this core's earlier L1 stores before a NoC command or CB credit.
// Consume the load in EX1 before the following register store can issue.
template <typename Address>
__attribute__((always_inline)) inline void store_done(Address last_word) {
    using Word [[gnu::may_alias]] = uint32_t;
    asm volatile("" ::: "memory");
    const uint32_t value = *reinterpret_cast<const volatile Word*>(last_word);
    asm volatile("addi zero, %0, 0" :: "r"(value) : "memory");
}

}  // namespace strata
