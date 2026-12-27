// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#include "api/dataflow/dataflow_api.h"
#include "q8_embedding.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(2);
    constexpr auto ids_args = TensorAccessorArgs<3>();
    constexpr auto code_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<code_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(0));
    const auto codes = TensorAccessor(code_args, get_common_arg_val<uint32_t>(1));
    const auto scales = TensorAccessor(scale_args, get_common_arg_val<uint32_t>(2));
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(3));

    constexpr uint32_t code_bytes = tiles == 1 ? 64 : 128;
    constexpr uint32_t read_rows = rows < 32 ? rows : 32;
    constexpr uint32_t stripes = groups / tiles;
    cb_reserve_back(0, 1);
    const uint32_t ids_l1 = get_write_ptr(0);
    const uint32_t codes_l1 = ids_l1 + 128;
    const uint32_t scales_l1 = codes_l1 + read_rows * code_bytes;
    const uint32_t out_l1 = scales_l1 + read_rows * 64;
    const auto* token = reinterpret_cast<const uint32_t*>(ids_l1);
    const uint32_t end = get_arg_val<uint32_t>(1);
    for (uint32_t work = get_arg_val<uint32_t>(0); work < end; ++work) {
        const uint32_t row_tile = work / stripes;
        const uint32_t row = row_tile * 32;
        const uint32_t group = (work % stripes) * tiles;
        const uint32_t count = rows - row < 32 ? rows - row : 32;
        const uint32_t code_offset = group * 32;
        const uint32_t scale_offset = group * 2;
        noc_async_read(ids.get_noc_addr(0, row * 4), ids_l1, count * 4);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < count; ++r) {
            if (r && token[r] == token[r - 1]) continue;
            noc_async_read(codes.get_noc_addr(token[r], code_offset & ~63u), codes_l1 + r * code_bytes, code_bytes);
            noc_async_read(scales.get_noc_addr(token[r], scale_offset & ~63u), scales_l1 + r * 64, 64);
        }
        noc_async_read_barrier();

        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t tile_l1 = out_l1 + t * 2048;
            auto* dst = reinterpret_cast<volatile uint16_t*>(tile_l1);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t face_row = (r / 16) * 512 + (r % 16) * 16;
                if (r < count && r && token[r] == token[r - 1]) {
                    const uint32_t prev = ((r - 1) / 16) * 512 + ((r - 1) % 16) * 16;
                    for (uint32_t c = 0; c < 16; ++c) {
                        dst[face_row + c] = dst[prev + c];
                        dst[face_row + 256 + c] = dst[prev + 256 + c];
                    }
                } else if (r < count) {
                    const auto* q = reinterpret_cast<const int8_t*>(
                        codes_l1 + r * code_bytes + (code_offset & 63u) + t * 32);
                    const auto* s = reinterpret_cast<const uint16_t*>(
                        scales_l1 + r * 64 + (scale_offset & 63u) + t * 2);
                    for (uint32_t c = 0; c < 16; ++c) {
                        dst[face_row + c] = expand_q8_embedding(q[c], *s);
                        dst[face_row + 256 + c] = expand_q8_embedding(q[c + 16], *s);
                    }
                } else {
                    for (uint32_t c = 0; c < 16; ++c) {
                        dst[face_row + c] = 0;
                        dst[face_row + 256 + c] = 0;
                    }
                }
            }
            strata::store_done(tile_l1 + 2044u);
            noc_async_write_page(row_tile * groups + group + t, out, tile_l1);
        }
        noc_async_write_barrier();
    }
    cb_push_back(0, 1);
    cb_wait_front(0, 1);
    cb_pop_front(0, 1);
}
