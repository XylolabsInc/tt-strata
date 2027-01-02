// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
// 4-slot Dual-TRID pipelined circular-buffer producer for cb_code (S2_K / S3_K).
// Requires CB capacity == 4 * STEP pages.
#pragma once
#include <cstdint>

template <uint32_t CB, uint32_t STEP, uint32_t TILE_BYTES, bool STORE_DONE = false>
struct StrataCodePipe {
    uint32_t cb_limit = 0;
    uint32_t parity = 0;
    uint32_t prev_done_addr = 0;
    bool inflight = false;

    inline void init() {
        cb_limit = get_write_ptr(CB) + 4u * STEP * TILE_BYTES;
        parity = 0;
        prev_done_addr = 0;
        inflight = false;
    }

    inline uint32_t begin() {
        cb_reserve_back(CB, inflight ? (2u * STEP) : STEP);
        uint32_t dst = get_write_ptr(CB);
        if (inflight) {
            dst += STEP * TILE_BYTES;
            if (dst >= cb_limit) {
                dst -= 4u * STEP * TILE_BYTES;
            }
        }
        noc_async_read_set_trid(1u + (parity & 1u));
        return dst;
    }

    inline void end(uint32_t done_addr = 0) {
        if (inflight) {
            noc_async_read_barrier_with_trid(2u - (parity & 1u));
            if constexpr (STORE_DONE) {
                strata::store_done(prev_done_addr);
            }
            cb_push_back(CB, STEP);
        }
        prev_done_addr = done_addr;
        inflight = true;
        ++parity;
    }

    inline void finish() {
        if (inflight) {
            noc_async_read_barrier_with_trid(2u - (parity & 1u));
            if constexpr (STORE_DONE) {
                strata::store_done(prev_done_addr);
            }
            cb_push_back(CB, STEP);
            inflight = false;
        }
        noc_async_read_set_trid(0);
    }
};
