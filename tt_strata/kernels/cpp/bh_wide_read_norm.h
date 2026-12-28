// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#pragma once

#include <cstdint>

namespace wide_read_norm {

constexpr uint32_t num_streams = 3;
constexpr uint32_t span = 8;
constexpr uint32_t bf_tile = 2048;
constexpr uint32_t fp_tile = 4096;
constexpr uint32_t row_bytes = 32;
constexpr uint32_t last_row_word_offset = row_bytes - sizeof(uint32_t);
constexpr uint32_t staging_pages = 2;

// Lockstep control CB allocated first on all cores. On RMS reducer cores,
// cb_mail is allocated immediately after it at ctrl_base + control_bytes.
constexpr uint32_t cb_control = 30;
constexpr uint32_t cb_mail = 31;
constexpr uint32_t control_bytes = 1024;

// Worker CB indices. Slots 10..15 and 18 stay free so a future fused step
// can add residual-write inputs and outputs without renumbering.
constexpr uint32_t cb_s_in = 0;
constexpr uint32_t cb_scr = 1;
constexpr uint32_t cb_fac = 2;
constexpr uint32_t cb_mul = 3;
constexpr uint32_t cb_add = 4;
constexpr uint32_t cb_gamma = 5;
constexpr uint32_t cb_inv = 6;
constexpr uint32_t cb_mix = 7;
constexpr uint32_t cb_mix_send = 8;
constexpr uint32_t cb_norm_out = 16;
constexpr uint32_t cb_wscr = 17;

// RMS reducer CB indices.
constexpr uint32_t cb_one = 19;
constexpr uint32_t cb_rms_sq = 20;
constexpr uint32_t cb_rms_rows = 21;
constexpr uint32_t cb_rms_inv = 22;

// Semaphores on all cores, reset to 0 before each kernel returns.
constexpr uint32_t mix0_ready = 0;
constexpr uint32_t inv0_ready = 1;
constexpr uint32_t mix1_ready = 2;
constexpr uint32_t inv1_ready = 3;

constexpr uint32_t inv_offset(uint32_t branch) {
    return branch * row_bytes;
}

constexpr uint32_t dense_left_offset(uint32_t tile_idx) {
    const uint32_t pt = tile_idx >> 5;
    const uint32_t r = tile_idx & 31u;
    return pt * bf_tile + (r < 16u ? 0u : 1024u) + (r & 15u) * row_bytes;
}

constexpr uint32_t dense_right_offset(uint32_t tile_idx) {
    return dense_left_offset(tile_idx) + 512u;
}

}  // namespace wide_read_norm
