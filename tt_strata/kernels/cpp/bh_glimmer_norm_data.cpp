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

#if defined(GLIMMER_NORM_TILES_READER) || defined(GLIMMER_NORM_TILES_WRITER)
constexpr uint32_t fp32_tile_bytes = 4096;
constexpr uint32_t mail_slot_bytes = 64;
constexpr uint32_t cb_ssq_post = 11, cb_all_post = 12, cb_ssq_next = 13, cb_all_next = 14, cb_mail = 15;
constexpr uint32_t stg_tiles = 16;

template <typename Accessor>
inline void read_tile_masked(const Accessor& input, uint32_t page, uint32_t dst) {
    constexpr uint32_t rem = kt % 32u;
    if constexpr (rem == 0u) {
        noc_async_read_page(page, input, dst);
        return;
    }
    const uint64_t src = input.get_noc_addr(page);
    if constexpr (rem == 16u) {
        noc_async_read(src, dst, 2u * face_bytes);
        zero(dst + 2u * face_bytes, 2u * face_bytes);
    } else if constexpr (rem < 16u) {
        const uint32_t bytes = rem * face_row_bytes;
        const uint32_t zbytes = face_bytes - bytes;
        noc_async_read(src, dst, bytes);
        zero(dst + bytes, zbytes);
        noc_async_read(src + face_bytes, dst + face_bytes, bytes);
        zero(dst + face_bytes + bytes, zbytes);
        zero(dst + 2u * face_bytes, 2u * face_bytes);
    } else {
        const uint32_t bytes = (rem - 16u) * face_row_bytes;
        const uint32_t zbytes = face_bytes - bytes;
        noc_async_read(src, dst, 2u * face_bytes);
        noc_async_read(src + 2u * face_bytes, dst + 2u * face_bytes, bytes);
        zero(dst + 2u * face_bytes + bytes, zbytes);
        noc_async_read(src + 3u * face_bytes, dst + 3u * face_bytes, bytes);
        zero(dst + 3u * face_bytes + bytes, zbytes);
    }
}

template <typename Accessor>
inline void read_owned_pair(const Accessor& input, uint32_t first_rank, uint32_t p, uint32_t dst) {
    for (uint32_t rank = first_rank; rank < first_rank + 2u; ++rank, dst += tile_bytes) {
        const uint32_t page = rank * np + p;
        if (kt % 32u == 0u || p + 1u < np) {
            noc_async_read_page(page, input, dst);
        } else {
            read_tile_masked(input, page, dst);
        }
    }
}
#endif

#ifdef GLIMMER_NORM_TILES_READER
inline void exchange_ssq(
    uint32_t ssq_cb,
    uint32_t all_cb,
    uint32_t mail_base,
    uint32_t mail_off,
    uint32_t sem_id,
    uint32_t my_p,
    const uint32_t* peer_xy
) {
    cb_wait_front(ssq_cb, 1);
    const uint32_t ssq_ptr = get_read_ptr(ssq_cb);
    if constexpr (np > 1u) {
        const uint32_t dst_addr = mail_base + mail_off + my_p * mail_slot_bytes;
        for (uint32_t q = 0; q < np; ++q) {
            if (q == my_p) continue;
            const uint32_t xy = peer_xy[q];
            noc_async_write(ssq_ptr, get_noc_addr(xy >> 16, xy & 0xFFFFu, dst_addr), mail_slot_bytes);
        }
        noc_async_write_barrier();
        const uint32_t sem_addr = get_semaphore(sem_id);
        for (uint32_t q = 0; q < np; ++q) {
            if (q == my_p) continue;
            const uint32_t xy = peer_xy[q];
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, sem_addr), 1u);
        }
        noc_async_atomic_barrier();
    }
    noc_async_read_barrier();
    if constexpr (np > 1u) {
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
        noc_semaphore_wait(sem, np - 1u);
        noc_semaphore_set(sem, 0u);
        strata::store_done(sem);
    }
    invalidate_l1_cache();
    const uint32_t all_ptr = get_write_ptr(all_cb);
    const auto* own = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ssq_ptr);
    const uint32_t mail_ptr = mail_base + mail_off;
    for (uint32_t q = 0; q < np; ++q) {
        const uint32_t word = (q == my_p)
            ? own[0]
            : *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mail_ptr + q * mail_slot_bytes);
        const uint32_t off = (q < 16u) ? (q * 4u) : (1024u + (q - 16u) * 4u);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(all_ptr + off) = word;
    }
    constexpr uint32_t last_off = (np - 1u < 16u) ? ((np - 1u) * 4u) : (1024u + (np - 1u - 16u) * 4u);
    strata::store_done(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(all_ptr + last_off));
    cb_push_back(all_cb, 1);
    cb_pop_front(ssq_cb, 1);
}

void kernel_main() {
    static_assert(np >= 1u && np <= 32u, "glimmer_norm_tiles np");
    constexpr auto res_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto res = TensorAccessor(res_args, get_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t my_p = get_arg_val<uint32_t>(2);
    uint32_t peer_xy[np];
    for (uint32_t q = 0; q < np; ++q) {
        peer_xy[q] = get_arg_val<uint32_t>(3u + q);
    }

    cb_reserve_back(cb_y01, 2);
    cb_reserve_back(cb_res, 1);
    read_owned_pair(y, 0u, my_p, get_write_ptr(cb_y01));
    if (kt % 32u == 0u || my_p + 1u < np) {
        noc_async_read_page(my_p, res, get_write_ptr(cb_res));
    } else {
        read_tile_masked(res, my_p, get_write_ptr(cb_res));
    }
    noc_async_read_barrier();
    cb_push_back(cb_y01, 2);
    cb_push_back(cb_res, 1);

    // Zero both reduction input tiles while compute runs phase 1.
    cb_reserve_back(cb_all_post, 1);
    cb_reserve_back(cb_all_next, 1);
    zero(get_write_ptr(cb_all_post), fp32_tile_bytes);
    zero(get_write_ptr(cb_all_next), fp32_tile_bytes);

    const uint32_t mail_base = get_write_ptr(cb_mail);
    exchange_ssq(cb_ssq_post, cb_all_post, mail_base, 0u, 0u, my_p, peer_xy);
    exchange_ssq(cb_ssq_next, cb_all_next, mail_base, np * mail_slot_bytes, 1u, my_p, peer_xy);
}
#endif

#ifdef GLIMMER_NORM_TILES_WRITER
void kernel_main() {
    static_assert(np >= 1u && np <= 32u, "glimmer_norm_tiles np");
    constexpr auto norm_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto norm = TensorAccessor(norm_args, get_arg_val<uint32_t>(1), tile_bytes);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(2), tile_bytes);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(3), tile_bytes);
    const uint32_t my_p = get_arg_val<uint32_t>(4);
    const uint32_t post_base = get_arg_val<uint32_t>(5);
    const uint32_t next_base = get_arg_val<uint32_t>(6);
    const uint32_t first = my_p * 32u;
    const uint32_t count = (kt - first < 32u) ? (kt - first) : 32u;

    cb_reserve_back(cb_y23, 2);
    cb_reserve_back(cb_post, 1);
    cb_reserve_back(cb_pre, 1);
    cb_reserve_back(cb_one, 1);
    cb_reserve_back(cb_staging, stg_tiles);
    read_owned_pair(y, 2u, my_p, get_write_ptr(cb_y23));
    noc_async_read_page(post_base + my_p, norm, get_write_ptr(cb_post));
    noc_async_read_page(next_base + my_p, norm, get_write_ptr(cb_pre));

#if defined(STRATA_GLIM_NORM_ONES)
    noc_async_read_page(get_arg_val<uint32_t>(7) + my_p, norm, get_write_ptr(cb_one));
    noc_async_read_barrier();
    cb_push_back(cb_one, 1);
#else
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); ++i) {
        ones[i] = 0x3f803f80u;
    }
    strata::store_done(ones + tile_bytes / sizeof(uint32_t) - 1);
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();
#endif
    cb_push_back(cb_y23, 2);
    cb_push_back(cb_post, 1);
    cb_push_back(cb_pre, 1);

    // Zero staging after unblocking compute so it overlaps both norm phases.
    const uint32_t staging = get_write_ptr(cb_staging);
    zero(staging, stg_tiles * tile_bytes);

    cb_wait_front(cb_out_x, 1);
    noc_async_write_page(my_p, x, get_read_ptr(cb_out_x));

    noc_async_read_barrier();
    cb_wait_front(cb_out_h, 1);
#if !defined(STRATA_GLIM_NORM_DMA)
    invalidate_l1_cache();
#endif
    const uint32_t packed = get_read_ptr(cb_out_h);
    for (uint32_t base = 0; base < count; base += stg_tiles) {
        const uint32_t batch = (count - base < stg_tiles) ? (count - base) : stg_tiles;
        for (uint32_t j = 0; j < batch; ++j) {
            const uint32_t i = base + j;
            const uint32_t offset = (i >> 4) * 2u * face_bytes + (i & 15u) * face_row_bytes;
            const uint32_t tile = staging + j * tile_bytes;
#if defined(STRATA_GLIM_NORM_DMA)
            const uint64_t src = get_noc_addr(packed + offset);
            noc_async_read(src, tile, face_row_bytes);
            noc_async_read(src + face_bytes, tile + face_bytes, face_row_bytes);
#else
            const auto* src_l = reinterpret_cast<const tt_l1_ptr uint32_t*>(packed + offset);
            const auto* src_r = reinterpret_cast<const tt_l1_ptr uint32_t*>(packed + offset + face_bytes);
            auto* dst_l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
            auto* dst_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + face_bytes);
#pragma GCC unroll 8
            for (uint32_t word = 0; word < face_row_bytes / sizeof(uint32_t); ++word) {
                dst_l[word] = src_l[word];
                dst_r[word] = src_r[word];
            }
            strata::store_done(dst_r + face_row_bytes / sizeof(uint32_t) - 1);
            noc_async_write_page(first + i, h, tile);
#endif
        }
#if defined(STRATA_GLIM_NORM_DMA)
        noc_async_read_barrier();
        for (uint32_t j = 0; j < batch; ++j) {
            noc_async_write_page(first + base + j, h, staging + j * tile_bytes);
        }
#endif
        noc_async_write_barrier();
    }
    cb_pop_front(cb_out_x, 1);
    cb_pop_front(cb_out_h, 1);
}
#endif
