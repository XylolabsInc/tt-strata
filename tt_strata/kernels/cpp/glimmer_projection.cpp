// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
// A worker keeps its output stripe in FP32 L1 across 16-tile K panels.
// Both input halves use the same scaled weights. The half-panel boundary
// only affects reads, never the K order or the L1 accumulation cadence.
#include <cstdint>

constexpr uint32_t cb_x = 0, cb_level = 1, cb_scale = 2, cb_weight = 3;
constexpr uint32_t cb_acc = 4, cb_ids = 5, cb_out = 16;
constexpr uint32_t kt = 208, bank_cols = 10, slots = 2;
constexpr uint32_t scale_passes = (kt + 63) / 64;
constexpr uint32_t scales = slots * 2 * scale_passes;
constexpr uint32_t stripe = 16 * 2, panel = 8 * 16;
constexpr uint32_t bf = 2048;

#if defined(GLIMMER_READER)
#include "api/dataflow/dataflow_api.h"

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
    const uint32_t pair = j % 5, expert = (j / 5) * 2;
    constexpr uint32_t stride = bank_cols * kt * (576 + 32);
    cb_reserve_back(cb_scale, scales);
    for (uint32_t i = 0; i < slots; ++i) {
        read_scales(bank, w + (expert + i) * stride + bank_cols * kt * 576, pair,
                    get_write_ptr(cb_scale) + i * scale_passes * 2 * bf);
    }
    noc_async_read_barrier();
    cb_push_back(cb_scale, scales);

    for (uint32_t q = 0; q < kt; q += 16) {
        cb_reserve_back(cb_level, slots * 32);
        for (uint32_t i = 0; i < slots; ++i) {
            for (uint32_t c = 0; c < 2; ++c) {
                const uint32_t page = (pair * 2 + c) * kt + q;
                fetch(bank, w + (expert + i) * stride + page * 576,
                      get_write_ptr(cb_level) + (i * 2 + c) * 16 * 576, 16 * 576);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_level, slots * 32);
        for (uint32_t half = 0; half < 16; half += 8) {
            cb_reserve_back(cb_x, panel);
            const uint32_t dst = get_write_ptr(cb_x);
            for (uint32_t r = 0; r < 8; ++r) {
                for (uint32_t k = 0; k < 16; ++k) {
                    noc_async_read_page((half + r) * kt + q + k, x, dst + (r * 16 + k) * bf);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, panel);
        }
    }
}

#elif defined(GLIMMER_WRITER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr auto id_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(args, get_arg_val<uint32_t>(0), bf);
    const auto ids = TensorAccessor(id_args, get_arg_val<uint32_t>(1), 64u);
    const uint32_t bank = get_arg_val<uint32_t>(2), j = get_arg_val<uint32_t>(3);
    cb_reserve_back(cb_ids, 1);
    const uint32_t ptr = get_write_ptr(cb_ids);
    noc_async_read(ids.get_noc_addr(0), ptr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < slots; ++i) {
        const uint32_t expert = (j / 5) * 2 + i;
        const uint32_t eid = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ptr)[expert];
        // GU rotates pairs by global expert id before placing them in banks.
        const uint32_t col = ((bank + 8 - eid % 8) % 8) * 5 + j % 5;
        for (uint32_t r = 0; r < 16; r += 4) {
            cb_wait_front(cb_out, 4);
            for (uint32_t t = 0; t < 4; ++t) {
                noc_async_write_page((expert * 16 + r + t) * 40 + col, y, get_read_ptr(cb_out) + t * bf);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 4);
        }
    }
}

#elif defined(GLIMMER_COMPUTE)
#include "strata_compat.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

ALWI void dequant(uint32_t q) {
    reconfig_data_format(cb_level, cb_scale);
    pack_reconfig_data_format(cb_weight);
    mul_bcast_rows_init(cb_level, cb_scale);
    cb_wait_front(cb_level, slots * 32);
    cb_reserve_back(cb_weight, slots * 32);
    for (uint32_t i = 0; i < slots; ++i) {
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t scale = (i * scale_passes + q / 64) * 2 + c;
            for (uint32_t k = 0; k < 16; k += 8) {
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
    cb_reserve_back(cb_acc, slots * stripe);
    for (uint32_t q = 0; q < kt; q += 16) {
        dequant(q);
        reconfig_data_format(cb_weight, cb_x);
        pack_reconfig_data_format(cb_acc);
        sm_ops::mm_init_short(cb_x, cb_weight, 2, 4, 16);
        cb_wait_front(cb_weight, slots * 32);
        for (uint32_t half = 0; half < 16; half += 8) {
            cb_wait_front(cb_x, panel);
            for (uint32_t i = 0; i < slots; ++i) {
                for (uint32_t r = 0; r < 8; r += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 16; ++k) {
                        matmul_block(cb_x, cb_weight, r * 16 + k, i * 32 + k * 2, 0, 0, 2, 4, 16);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(q != 0);
                    for (uint32_t t = 0; t < 8; ++t) {
                        pack_tile<true>(t, cb_acc, i * stripe + (half + r) * 2 + t);
                    }
                    pack_reconfig_l1_acc(0);
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_x, panel);
        }
        cb_pop_front(cb_weight, slots * 32);
    }
    cb_pop_front(cb_scale, scales);
    cb_push_back(cb_acc, slots * stripe);
}

void kernel_main() {
    sm_ops::mm_init(cb_x, cb_weight, cb_acc, 2, 4, 16);
    project_stripe();
    reconfig_data_format_srca(cb_acc);
    pack_reconfig_data_format(cb_out);
    sm_ops::copy_init(cb_acc);
    cb_wait_front(cb_acc, slots * stripe);
    for (uint32_t r = 0; r < slots * 16; r += 4) {
        cb_reserve_back(cb_out, 4);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 8; ++t) copy_tile(cb_acc, r * 2 + t, t);
        silu_tile_init();
        for (uint32_t t = 0; t < 8; t += 2) silu_tile(t);
        mul_binary_tile_init();
        for (uint32_t t = 0; t < 8; t += 2) mul_binary_tile(t, t + 1, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 8; t += 2) pack_tile(t, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }
    cb_pop_front(cb_acc, slots * stripe);
}
#endif
