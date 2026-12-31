// SPDX-License-Identifier: Apache-2.0
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

constexpr uint32_t kt = get_compile_time_arg_val(0);
constexpr uint32_t np = get_compile_time_arg_val(1);
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, face_row_bytes = 32;
constexpr uint32_t cb_y01 = 0, cb_y23 = 1, cb_res = 2, cb_post = 3, cb_pre = 4, cb_one = 5;
constexpr uint32_t cb_out_x = 16, cb_out_h = 17, cb_staging = 18;

inline void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t src = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes != 0) {
        const uint32_t chunk = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(src, dst, chunk);
        dst += chunk;
        bytes -= chunk;
    }
}

template <typename Accessor>
inline void read_pair(const Accessor& input, uint32_t first_rank, uint32_t dst) {
    for (uint32_t rank = first_rank; rank < first_rank + 2; ++rank) {
        for (uint32_t p = 0; p < np; ++p, dst += tile_bytes) {
            const uint32_t page = rank * np + p;
            if (kt % 32u == 0 || p + 1 < np) {
                noc_async_read_page(page, input, dst);
                continue;
            }
            // A packed fast_linear partial may leave the last tile's padding
            // unspecified. Never include those rows in either sum of squares.
            const uint64_t src = input.get_noc_addr(page);
            for (uint32_t face = 0; face < 4; ++face) {
                const int remaining = static_cast<int>(kt % 32u) - static_cast<int>((face / 2) * 16u);
                const uint32_t rows = remaining < 0 ? 0 : (remaining > 16 ? 16 : remaining);
                const uint32_t bytes = rows * face_row_bytes;
                const uint32_t offset = face * face_bytes;
                if (bytes) {
                    noc_async_read(src + offset, dst + offset, bytes);
                }
                zero(dst + offset + bytes, face_bytes - bytes);
            }
        }
    }
}

constexpr auto y_args = TensorAccessorArgs<2>();

#ifdef GLIMMER_NORM_READER
void kernel_main() {
    constexpr auto res_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto res = TensorAccessor(res_args, get_arg_val<uint32_t>(1), tile_bytes);

    cb_reserve_back(cb_y01, 2 * np);
    cb_reserve_back(cb_res, np);
    read_pair(y, 0, get_write_ptr(cb_y01));
    const uint32_t res_dst = get_write_ptr(cb_res);
    for (uint32_t p = 0; p < np; ++p) {
        noc_async_read_page(p, res, res_dst + p * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_y01, 2 * np);
    cb_push_back(cb_res, np);
}
#endif

#ifdef GLIMMER_NORM_WRITER
void kernel_main() {
    constexpr auto post_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto pre_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto post = TensorAccessor(post_args, get_arg_val<uint32_t>(1), tile_bytes);
    const auto pre = TensorAccessor(pre_args, get_arg_val<uint32_t>(2), tile_bytes);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(3), tile_bytes);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(4), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);

    cb_reserve_back(cb_y23, 2 * np);
    cb_reserve_back(cb_post, np);
    cb_reserve_back(cb_pre, 1);
    cb_reserve_back(cb_one, 1);
    cb_reserve_back(cb_staging, 2);
    read_pair(y, 2, get_write_ptr(cb_y23));
    const uint32_t post_dst = get_write_ptr(cb_post);
    for (uint32_t p = 0; p < np; ++p) {
        noc_async_read_page(p, post, post_dst + p * tile_bytes);
    }
    noc_async_read_page(first / 32u, pre, get_write_ptr(cb_pre));
    const uint32_t staging = get_write_ptr(cb_staging);
    zero(staging, count * tile_bytes);

    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); ++i) {
        ones[i] = 0x3f803f80u;
    }
    strata::store_done(ones + tile_bytes / sizeof(uint32_t) - 1);
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();
    cb_push_back(cb_y23, 2 * np);
    cb_push_back(cb_post, np);
    cb_push_back(cb_pre, 1);

    const bool write_residual = first % 32u == 0;
    if (write_residual) {
        cb_wait_front(cb_out_x, 1);
        noc_async_write_page(first / 32u, x, get_read_ptr(cb_out_x));
    }
    cb_wait_front(cb_out_h, 1);
    invalidate_l1_cache();
    const uint32_t packed = get_read_ptr(cb_out_h);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t row = (first + i) % 32u;
        const uint32_t offset = (row / 16u) * 2 * face_bytes + (row % 16u) * face_row_bytes;
        const uint32_t tile = staging + i * tile_bytes;
        const auto* src_l = reinterpret_cast<const tt_l1_ptr uint32_t*>(packed + offset);
        const auto* src_r = reinterpret_cast<const tt_l1_ptr uint32_t*>(packed + offset + face_bytes);
        auto* dst_l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
        auto* dst_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + face_bytes);
        for (uint32_t word = 0; word < face_row_bytes / sizeof(uint32_t); ++word) {
            dst_l[word] = src_l[word];
            dst_r[word] = src_r[word];
        }
        strata::store_done(dst_r + face_row_bytes / sizeof(uint32_t) - 1);
        noc_async_write_page(first + i, h, tile);
    }
    noc_async_write_barrier();
    if (write_residual) {
        cb_pop_front(cb_out_x, 1);
    }
    cb_pop_front(cb_out_h, 1);
}
#endif
