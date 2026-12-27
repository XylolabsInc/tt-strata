// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace stream_prepare {
constexpr uint32_t parts = 16;
constexpr uint32_t groups = 6;
constexpr uint32_t width_tiles = 128;
constexpr uint32_t span = width_tiles / parts;
constexpr uint32_t bf_tile = 2048;
constexpr uint32_t fp_tile = 4096;
constexpr uint32_t row_bytes = 32;

// The lockstep control CB has one address on all cores. On the RMS core
// the four-page mailbox is allocated directly after it.
constexpr uint32_t cb_control = 30, cb_mail = 31;
constexpr uint32_t control_bytes = 1024;
constexpr uint32_t params_offset = parts * row_bytes;
constexpr uint32_t send_offset = params_offset + 128;
constexpr uint32_t pre_offset = send_offset + groups * row_bytes;
constexpr uint32_t inv_offset = pre_offset + row_bytes;
constexpr uint32_t rows_offset = inv_offset + row_bytes;
static_assert(rows_offset + 4 * row_bytes <= control_bytes);  // Control CB capacity.

constexpr uint32_t cb_one = 3, cb_projection = 16, cb_square = 17;
constexpr uint32_t cb_hyper = 0, cb_hyper_rows = 4;  // Projection storage reused for collapse.
constexpr uint32_t cb_pre = 9, cb_gamma = 10, cb_collapsed = 11;
constexpr uint32_t collapse_pages = 2;
static_assert(span % collapse_pages == 0);
constexpr uint32_t cb_local = 12, cb_inv = 13, cb_normalized = 14, cb_norm_scratch = 15;
constexpr uint32_t cb_rms_square = 19, cb_rms_rows = 20, cb_rms_inv = 21;

constexpr uint32_t projection_ready = 0, pre_ready = 1, norm_ready = 2, rows_ready = 3;

constexpr uint32_t left_row(uint32_t row) {
    return (row / 32) * bf_tile + ((row % 32) / 16) * 1024 + (row % 16) * row_bytes;
}

constexpr uint32_t right_row(uint32_t row) {
    return left_row(row) + 512;
}
}  // namespace stream_prepare
