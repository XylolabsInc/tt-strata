// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// A worker keeps its output stripe in FP32 L1 across 16-tile K panels.
// Both input groups use the same scaled weights. The group boundary
// only affects reads, never the K order or the L1 accumulation cadence.
#include <cstdint>

constexpr uint32_t cb_x = 0, cb_level = 1, cb_scale = 2, cb_weight = 3;
constexpr uint32_t cb_acc = 4, cb_ids = 5, cb_local = 6, cb_second = 7, cb_out = 16;
#ifdef GLIMMER_DOWN
constexpr uint32_t kt = 40, bank_cols = 26, slots = 2, rounds = 4;
#else
constexpr uint32_t kt = 208, bank_cols = 10, slots = 4, rounds = 1;
#endif
constexpr uint32_t k_tiles(uint32_t q) { return kt - q < 16 ? kt - q : 16; }
constexpr uint32_t scale_passes = (kt + 63) / 64;
constexpr uint32_t scales = slots * 2 * scale_passes;
// Two workers cover the same column pairs in adjacent banks. One
// covers the first stripe and the other the second, when present.
constexpr uint32_t prompt_rows = GLIMMER_TILE_ROWS;
constexpr uint32_t rows = prompt_rows <= 4 ? prompt_rows : prompt_rows / 2;
constexpr uint32_t block_rows = rows < 4 ? rows : 4;
constexpr uint32_t stripe = rows * 4, panel = block_rows * 16;
constexpr uint32_t slot_bank(uint32_t bank, uint32_t i) { return (bank & ~1u) + (i & 1); }
constexpr uint32_t first_row(uint32_t bank) { return (bank & 1) * rows; }
constexpr uint32_t bf = 2048;

#if defined(GLIMMER_READER) || defined(GLIMMER_WRITER)
#include "api/dataflow/dataflow_api.h"

// The two NoCs deliver alternating groups of four tile rows.
template <uint32_t cb, typename T>
inline void read_input(const T& x, uint32_t base_row, uint32_t q) {
    cb_reserve_back(cb, panel);
    const uint32_t dst = get_write_ptr(cb);
    for (uint32_t r = 0; r < block_rows; ++r) {
        for (uint32_t k = 0; k < k_tiles(q); ++k) {
            noc_async_read_page((base_row + r) * kt + q + k, x, dst + (r * 16 + k) * bf);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb, panel);
}
#endif

#if defined(GLIMMER_READER)

inline void fetch(uint32_t bank, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, bytes, noc_index, bank & 3u);
}

inline void read_scales(uint32_t bank, uint32_t base, uint32_t pair, uint32_t dst) {
    for (uint32_t p = 0; p < scale_passes; ++p) {
        const uint32_t rows = p + 1 == scale_passes ? kt / 2 - p * 32 : 32;
        const uint32_t src = base + p * bank_cols * bf + pair * 2 * rows * 64;
        if (rows == 32) {
            fetch(bank, src, dst, 2 * bf);
        } else {
            // The last scale page omits inactive rows in each 16x16 face.
            for (uint32_t c = 0; c < 2; ++c) {
                const uint32_t s = src + c * rows * 64, d = dst + c * bf;
                const uint32_t top = rows > 16 ? 512 : rows * 32;
                fetch(bank, s, d, top);
                fetch(bank, s + top, d + 512, top);
                if (rows > 16) {
                    const uint32_t bottom = (rows - 16) * 32;
                    fetch(bank, s + 1024, d + 1024, bottom);
                    fetch(bank, s + 1024 + bottom, d + 1536, bottom);
                }
            }
        }
        dst += 2 * bf;
    }
}

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0), bf);
    const uint32_t w = get_arg_val<uint32_t>(1);
    const uint32_t bank = get_arg_val<uint32_t>(2), j = get_arg_val<uint32_t>(3);
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t pair = rounds == 4 ? j : j % 5;
        const uint32_t expert = rounds == 4 ? round : (j / 5) * 2;
        const uint32_t base_row = round * prompt_rows + first_row(bank);
        constexpr uint32_t stride = bank_cols * kt * (576 + 32);
        cb_reserve_back(cb_scale, scales);
        for (uint32_t i = 0; i < slots; ++i) {
            read_scales(slot_bank(bank, i), w + (expert + i / 2) * stride + bank_cols * kt * 576, pair,
                        get_write_ptr(cb_scale) + i * scale_passes * 2 * bf);
        }
        noc_async_read_barrier();
        cb_push_back(cb_scale, scales);

        for (uint32_t q = 0; q < kt; q += 16) {
            cb_reserve_back(cb_level, slots * 32);
            for (uint32_t i = 0; i < slots; ++i) {
                for (uint32_t c = 0; c < 2; ++c) {
                    const uint32_t page = (pair * 2 + c) * kt + q;
                    fetch(slot_bank(bank, i), w + (expert + i / 2) * stride + page * 576,
                          get_write_ptr(cb_level) + (i * 2 + c) * 16 * 576, k_tiles(q) * 576);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_level, slots * 32);
            read_input<cb_x>(x, base_row, q);
        }
    }
}

#elif defined(GLIMMER_WRITER)

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr auto id_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<id_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(4), bf);
    const uint32_t bank = get_arg_val<uint32_t>(2), j = get_arg_val<uint32_t>(3);
    if constexpr (rows > 4) {
        for (uint32_t round = 0; round < rounds; ++round) {
            for (uint32_t q = 0; q < kt; q += 16) {
                read_input<cb_second>(x, round * prompt_rows + first_row(bank) + 4, q);
            }
        }
    }
    constexpr uint32_t out_bytes = bf;
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(0), out_bytes);

#ifdef GLIMMER_DOWN
    for (uint32_t first = 0; first < stripe; first += 4) {
        cb_wait_front(cb_out, 4);
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t row = first_row(bank) + (first + t) / 2 % rows;
            const uint32_t b = slot_bank(bank, (first + t) / (rows * 2));
            const uint32_t page = row * 208 + b * 26 + j * 2 + (t % 2);
            noc_async_write_page(page, y, get_read_ptr(cb_out) + t * out_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
#else
    const auto ids = TensorAccessor(id_args, get_arg_val<uint32_t>(1), 64u);
    cb_reserve_back(cb_ids, 1);
    const uint32_t ptr = get_write_ptr(cb_ids);
    noc_async_read(ids.get_noc_addr(0), ptr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < slots; ++i) {
        const uint32_t expert = (j / 5) * 2 + i / 2;
        const uint32_t eid = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ptr)[expert];
        // GU rotates pairs by global expert id before placing them in banks.
        const uint32_t col = ((slot_bank(bank, i) + 8 - eid % 8) % 8) * 5 + j % 5;
        for (uint32_t r = 0; r < rows; r += block_rows) {
            cb_wait_front(cb_out, block_rows);
            for (uint32_t t = 0; t < block_rows; ++t) {
                noc_async_write_page((expert * prompt_rows + first_row(bank) + r + t) * 40 + col, y,
                                     get_read_ptr(cb_out) + t * bf);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, block_rows);
        }
    }
#endif
}

#elif defined(GLIMMER_COMPUTE)
#define INP_FLOAT32 1
#include "strata_compat.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

ALWI void dequant(uint32_t q) {
    reconfig_data_format(cb_level, cb_scale);
    pack_reconfig_data_format(cb_weight);
    mul_bcast_rows_init(cb_level, cb_scale);
    cb_wait_front(cb_level, slots * 32);
    cb_reserve_back(cb_weight, slots * 32);
    for (uint32_t i = 0; i < slots; ++i) {
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t scale = (i * scale_passes + q / 64) * 2 + c;
            for (uint32_t k = 0; k < k_tiles(q); k += 8) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < 8; ++t) {
                    mul_tiles_bcast_rows(cb_level, cb_scale, (i * 2 + c) * 16 + k + t,
                                         scale, t, ((q + k + t) / 2) % 32);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 8; ++t) {
                    pack_tile<true>(t, cb_weight, i * 32 + (k + t) * 2 + c);
                }
                tile_regs_release();
            }
        }
    }
    cb_push_back(cb_weight, slots * 32);
    cb_pop_front(cb_level, slots * 32);
}

ALWI void project_stripe() {
    cb_wait_front(cb_scale, scales);
    cb_reserve_back(cb_acc, slots * rows * 2);
    for (uint32_t q = 0; q < kt; q += 16) {
        dequant(q);
        reconfig_data_format(cb_weight, cb_x);
        pack_reconfig_data_format(cb_acc);
        sm_ops::mm_init_short(cb_x, cb_weight, 2, block_rows, 16);
        cb_wait_front(cb_weight, slots * 32);
        for (uint32_t half = 0; half < rows; half += block_rows) {
            const uint32_t src = (half & 4) ? cb_second : cb_x;
            cb_wait_front(src, panel);
            for (uint32_t i = 0; i < slots; ++i) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < k_tiles(q); ++k) {
                    matmul_block(src, cb_weight, k, i * 32 + k * 2, 0, 0, 2, block_rows, 16);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(q != 0);
                for (uint32_t t = 0; t < 2 * block_rows; ++t) {
                    pack_tile<true>(t, cb_acc, (i * rows + half) * 2 + t);
                }
                pack_reconfig_l1_acc(0);
                tile_regs_release();
            }
            cb_pop_front(src, panel);
        }
        cb_pop_front(cb_weight, slots * 32);
    }
    cb_pop_front(cb_scale, scales);
    cb_push_back(cb_acc, slots * rows * 2);
}

#ifdef GLIMMER_DOWN
// Round each expert result exactly where the original down writer did.
// All four stripes stay local until the ordered FP32 scatter is complete.
void kernel_main() {
    sm_ops::mm_init(cb_x, cb_weight, cb_acc, 2, block_rows, 16);
    cb_reserve_back(cb_local, 4 * stripe);
    for (uint32_t e = 0; e < 4; ++e) {
        project_stripe();
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_local);
        sm_ops::copy_init(cb_acc);
        cb_wait_front(cb_acc, stripe);
        constexpr uint32_t copy_rows = stripe < 8 ? stripe : 8;
        for (uint32_t p = 0; p < stripe; p += copy_rows) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < copy_rows; ++t) copy_tile(cb_acc, p + t, t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < copy_rows; ++t) pack_tile(t, cb_local);
            tile_regs_release();
        }
        cb_pop_front(cb_acc, stripe);
    }
    cb_push_back(cb_local, 4 * stripe);
    cb_wait_front(cb_local, 4 * stripe);
    reconfig_data_format_srca(cb_local);
    pack_reconfig_data_format(cb_out);
    sm_ops::copy_init(cb_local);
    for (uint32_t p = 0; p < stripe; p += 4) {
        cb_reserve_back(cb_out, 4);
        for (uint32_t t = 0; t < 4; t += 2) {
            tile_regs_acquire();
            for (uint32_t e = 0; e < 4; ++e) {
                copy_tile(cb_local, e * stripe + p + t, e);
                copy_tile(cb_local, e * stripe + p + t + 1, 4 + e);
            }
            binop_with_scalar_tile_init();
            add_unary_tile(0, 0u);
            add_unary_tile(4, 0u);
            add_binary_tile_init();
            for (uint32_t e = 1; e < 4; ++e) {
                add_binary_tile(0, e, 0);
                add_binary_tile(4, 4 + e, 4);
            }
            // A direct BF16 pack rounds halfway cases differently from
            // ordered_sum. Use the explicit FP32-to-BF16 conversion first.
            constexpr auto fp = static_cast<uint32_t>(DataFormat::Float32);
            constexpr auto bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
            typecast_tile_init<fp, bf16>();
            typecast_tile<fp, bf16>(0);
            typecast_tile<fp, bf16>(4);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(4, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, 4);
    }
    cb_pop_front(cb_local, 4 * stripe);
}
#else
void kernel_main() {
    sm_ops::mm_init(cb_x, cb_weight, cb_acc, 2, block_rows, 16);
    project_stripe();
    reconfig_data_format_srca(cb_acc);
    pack_reconfig_data_format(cb_out);
    sm_ops::copy_init(cb_acc);
    cb_wait_front(cb_acc, slots * rows * 2);
    for (uint32_t r = 0; r < slots * rows; r += block_rows) {
        cb_reserve_back(cb_out, block_rows);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 2 * block_rows; ++t) copy_tile(cb_acc, r * 2 + t, t);
        silu_tile_init();
        for (uint32_t t = 0; t < 2 * block_rows; t += 2) silu_tile(t);
        mul_binary_tile_init();
        for (uint32_t t = 0; t < 2 * block_rows; t += 2) mul_binary_tile(t, t + 1, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 2 * block_rows; t += 2) pack_tile(t, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, block_rows);
    }
    cb_pop_front(cb_acc, slots * rows * 2);
}
#endif
#endif
