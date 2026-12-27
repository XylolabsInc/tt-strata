// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 18-core 0-semaphore Fused MLA Prep+RoPE+RMSNorm+ShardPack for Blackhole:
//   - Core (0,0) [KV role]:   RMSNorm(c_raw[512], w, eps) + RoPE(k_pe[64]) -> writes 18 tiles directly into
//                             1-core HEIGHT_SHARDED L1 kv_sh at kv_addr (zero NOC write!)
//   - 1 core [QROPE role]:    RoPE on 8 heads q_rope[8, 64] -> writes tiles 16, 17 of q_in [1, 1, 8, 576] L1
//   - 16 cores [QCOPY role]:  Each core t=0..15 packs 8 heads row-0 of q_abs tile t -> writes tile t of q_in L1

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;

#if defined(STRATA_MLA_QCOPY_READER)
#include "api/dataflow/dataflow_api.h"

inline void mla_zero_tile(uint64_t z, uint32_t dst) {
    for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = BF_TILE - off;
        noc_async_read(z, dst + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    constexpr uint32_t H_LOC = get_compile_time_arg_val(0);   // 8 (or 16 for GLM-5.3 pack_rows!)
    constexpr uint32_t STRIDE_T = get_compile_time_arg_val(1); // 18 for Ling-3.2, 16 for GLM-5.3
    constexpr auto in_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_col = get_arg_val<uint32_t>(2);  // 0..15

    const auto in_acc = TensorAccessor(in_args, in_addr, BF_TILE);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 1);
    const uint32_t dst = get_write_ptr(cb_scr);
    // Zero 1 tile (2048 B) and read H_LOC (<= 16) head rows directly into Face 0 & Face 1 rows 0..H_LOC-1!
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    mla_zero_tile(z, dst);
    noc_async_read_barrier();

    for (uint32_t h = 0; h < H_LOC; ++h) {
        const uint64_t sa = in_acc.get_noc_addr(h * STRIDE_T + tile_col);
        noc_async_read(sa, dst + h * 32u, 32u);
        noc_async_read(sa + 512u, dst + 512u + h * 32u, 32u);
    }
    noc_async_read_barrier();
    noc_async_write_page(tile_col, out_acc, dst);
    noc_async_write_barrier();
}

#elif defined(STRATA_MLA_QROPE_READER)
#include "api/dataflow/dataflow_api.h"

inline void mla_zero_tile(uint64_t z, uint32_t dst) {
    for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = BF_TILE - off;
        noc_async_read(z, dst + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    constexpr uint32_t H_LOC = get_compile_time_arg_val(0);    // 8
    constexpr uint32_t STRIDE_T = get_compile_time_arg_val(1); // 18
    constexpr uint32_t ROPE_OFF = get_compile_time_arg_val(2); // 16
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto cos_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);

    const auto in_acc = TensorAccessor(in_args, in_addr, BF_TILE);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, BF_TILE);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, BF_TILE);

    constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_cos = 2, cb_sin = 3;
    cb_reserve_back(cb_x0, 1);
    cb_reserve_back(cb_x1, 1);
    cb_reserve_back(cb_cos, 1);
    cb_reserve_back(cb_sin, 1);

    const uint32_t p0 = get_write_ptr(cb_x0);
    const uint32_t p1 = get_write_ptr(cb_x1);
    const uint32_t pc = get_write_ptr(cb_cos);
    const uint32_t ps = get_write_ptr(cb_sin);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    mla_zero_tile(z, p0);
    mla_zero_tile(z, p1);
    mla_zero_tile(z, pc);
    mla_zero_tile(z, ps);
    noc_async_read_barrier();

    const uint64_t ca = cos_acc.get_noc_addr(0);
    const uint64_t sa = sin_acc.get_noc_addr(0);
    for (uint32_t h = 0; h < H_LOC; ++h) {
        const uint64_t a0 = in_acc.get_noc_addr(h * STRIDE_T + ROPE_OFF);
        const uint64_t a1 = in_acc.get_noc_addr(h * STRIDE_T + ROPE_OFF + 1u);
        noc_async_read(a0, p0 + h * 32u, 32u);
        noc_async_read(a0 + 512u, p0 + 512u + h * 32u, 32u);
        noc_async_read(a1, p1 + h * 32u, 32u);
        noc_async_read(a1 + 512u, p1 + 512u + h * 32u, 32u);
        noc_async_read(ca, pc + h * 32u, 32u);
        noc_async_read(ca + 512u, pc + 512u + h * 32u, 32u);
        noc_async_read(sa, ps + h * 32u, 32u);
        noc_async_read(sa + 512u, ps + 512u + h * 32u, 32u);
    }
    noc_async_read_barrier();

    cb_push_back(cb_x0, 1);
    cb_push_back(cb_x1, 1);
    cb_push_back(cb_cos, 1);
    cb_push_back(cb_sin, 1);
}

#elif defined(STRATA_MLA_QROPE_COMPUTE)
#pragma GCC optimize("O2")
#include "dense_ops.h"

constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_cos = 2, cb_sin = 3, cb_out = 16;

ALWI void load_cb(uint32_t cb, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, 0, d);
}

void kernel_main() {
    compute_kernel_hw_startup(cb_x0, cb_cos, cb_out);
    cb_wait_front(cb_x0, 1);
    cb_wait_front(cb_x1, 1);
    cb_wait_front(cb_cos, 1);
    cb_wait_front(cb_sin, 1);
    cb_reserve_back(cb_out, 2);
    pack_reconfig_data_format(cb_out);

    // out0 = x0 * cos - x1 * sin
    tile_regs_acquire();
    load_cb(cb_x0, 0);
    load_cb(cb_cos, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_x1, 1);
    load_cb(cb_sin, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();

    // out1 = x1 * cos + x0 * sin
    tile_regs_acquire();
    load_cb(cb_x1, 0);
    load_cb(cb_cos, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_x0, 1);
    load_cb(cb_sin, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();

    cb_push_back(cb_out, 2);
    cb_pop_front(cb_x0, 1);
    cb_pop_front(cb_x1, 1);
    cb_pop_front(cb_cos, 1);
    cb_pop_front(cb_sin, 1);
}

#elif defined(STRATA_MLA_QROPE_WRITER)
#include "api/dataflow/dataflow_api.h"

inline void mla_zero_tile(uint64_t z, uint32_t dst) {
    for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = BF_TILE - off;
        noc_async_read(z, dst + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    constexpr uint32_t ROPE_OFF = get_compile_time_arg_val(0); // 16
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);

    constexpr uint32_t cb_out = 16;
    cb_wait_front(cb_out, 2);
    const uint32_t rd = get_read_ptr(cb_out);
    noc_async_write_page(ROPE_OFF, out_acc, rd);
    noc_async_write_page(ROPE_OFF + 1u, out_acc, rd + BF_TILE);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 2);
}

#elif defined(STRATA_MLA_KV_READER)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_MLA_KV_ONES || STRATA_CB_MLA_KV_PACK)
#include "strata_store_done.h"
#endif

inline void mla_zero_tile(uint64_t z, uint32_t dst) {
    for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = BF_TILE - off;
        noc_async_read(z, dst + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    constexpr uint32_t KV_TILE_OFF = get_compile_time_arg_val(0); // 144 (4608/32) or 64 (2048/32)
    constexpr uint32_t L_TILES = get_compile_time_arg_val(1);     // 16 (kv_lora=512 -> 16 tiles <= 32!)
    constexpr bool HAS_ROPE = get_compile_time_arg_val(2) != 0;   // 1 for Ling-3.2, 0 for GLM-5.3
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto w_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_arg_val<uint32_t>(3);

    const auto in_acc = TensorAccessor(in_args, in_addr, BF_TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64u);

    constexpr uint32_t cb_pack = 0, cb_w = 1, cb_one = 2, cb_scr = 3;
    constexpr uint32_t cb_x0 = 4, cb_x1 = 5, cb_cos = 6, cb_sin = 7;

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);
    const uint32_t lwscr = lscr + L_TILES * 128u;

    for (uint32_t t = 0; t < L_TILES; ++t) {
        const uint64_t sa = in_acc.get_noc_addr(KV_TILE_OFF + t);
        noc_async_read(sa, lscr + t * 128u, 32u);
        noc_async_read(sa + 512u, lscr + t * 128u + 64u, 32u);
        noc_async_read(w_acc.get_noc_addr(t), lwscr + t * 64u, 64u);
    }

    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) op[i] = 0x3F803F80u;
#if STRATA_CB_MLA_KV_ONES
    strata::store_done(op + 511u);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_one, 1);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_pack, 1);
    cb_reserve_back(cb_w, 1);
    const uint32_t lp = get_write_ptr(cb_pack);
    const uint32_t lw = get_write_ptr(cb_w);
    mla_zero_tile(z, lp);
    mla_zero_tile(z, lw);

    uint32_t p0 = 0, p1 = 0, pc = 0, ps = 0;
    if constexpr (HAS_ROPE) {
        cb_reserve_back(cb_x0, 1);
        cb_reserve_back(cb_x1, 1);
        cb_reserve_back(cb_cos, 1);
        cb_reserve_back(cb_sin, 1);
        p0 = get_write_ptr(cb_x0);
        p1 = get_write_ptr(cb_x1);
        pc = get_write_ptr(cb_cos);
        ps = get_write_ptr(cb_sin);
        mla_zero_tile(z, p0);
        mla_zero_tile(z, p1);
        mla_zero_tile(z, pc);
        mla_zero_tile(z, ps);
    }
    noc_async_read_barrier();

    if constexpr (HAS_ROPE) {
        const auto cos_acc = TensorAccessor(cos_args, cos_addr, BF_TILE);
        const auto sin_acc = TensorAccessor(sin_args, sin_addr, BF_TILE);
        const uint64_t a0 = in_acc.get_noc_addr(KV_TILE_OFF + L_TILES);
        const uint64_t a1 = in_acc.get_noc_addr(KV_TILE_OFF + L_TILES + 1u);
        const uint64_t ca = cos_acc.get_noc_addr(0);
        const uint64_t sa = sin_acc.get_noc_addr(0);
        noc_async_read(a0, p0, 32u); noc_async_read(a0 + 512u, p0 + 512u, 32u);
        noc_async_read(a1, p1, 32u); noc_async_read(a1 + 512u, p1 + 512u, 32u);
        noc_async_read(ca, pc, 32u); noc_async_read(ca + 512u, pc + 512u, 32u);
        noc_async_read(sa, ps, 32u); noc_async_read(sa + 512u, ps + 512u, 32u);
    }

    invalidate_l1_cache();
    for (uint32_t t = 0; t < L_TILES; ++t) {
        const uint32_t fl = (t < 16u) ? 0u : 2u;
        const uint32_t fr = t & 15u;
        const uint32_t off_l = fl * 512u + fr * 32u;
        const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * 128u);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * 128u + 64u);
        const tt_l1_ptr uint32_t* sw = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + t * 64u);
        STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t* dpl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t*>(lp + off_l);
        STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t* dpr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t*>(lp + off_r);
        STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t* dwl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t*>(lw + off_l);
        STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t* dwr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_MLA_KV_PACK) tt_l1_ptr uint32_t*>(lw + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dpl[q] = sl[q];
            dpr[q] = sr[q];
            dwl[q] = sw[q];
            dwr[q] = sw[8u + q];
        }
    }
    if constexpr (HAS_ROPE) {
        noc_async_read_barrier();
    }
#if STRATA_CB_MLA_KV_PACK
    if constexpr (L_TILES > 0u) {
        constexpr uint32_t last_row = L_TILES - 1u;
        constexpr uint32_t right_face = last_row < 16u ? 1u : 3u;
        strata::store_done(lw + right_face * 512u + (last_row & 15u) * 32u + 28u);
    }
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_pack, 1);
    cb_push_back(cb_w, 1);
    if constexpr (HAS_ROPE) {
        cb_push_back(cb_x0, 1);
        cb_push_back(cb_x1, 1);
        cb_push_back(cb_cos, 1);
        cb_push_back(cb_sin, 1);
    }
}

#elif defined(STRATA_MLA_KV_COMPUTE)
#pragma GCC optimize("O2")
#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_pack = 0, cb_w = 1, cb_one = 2;
constexpr uint32_t cb_x0 = 4, cb_x1 = 5, cb_cos = 6, cb_sin = 7;
constexpr uint32_t cb_sq = 8, cb_rsum = 9, cb_f = 10;
constexpr uint32_t cb_out_c = 16, cb_out_k = 17;

ALWI void load_cb(uint32_t cb, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, 0, d);
}

void kernel_main() {
    constexpr bool HAS_ROPE = get_compile_time_arg_val(0) != 0;
    const uint32_t eps_bits = get_arg_val<uint32_t>(0);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_pack, cb_pack, cb_sq);
    cb_wait_front(cb_pack, 1);
    cb_wait_front(cb_one, 1);

    // 1. RMSNorm of c_raw (1 dense tile, rows 0..15 = 512 elements, rows 16..31 = 0)
    cb_reserve_back(cb_sq, 1);
    pack_reconfig_data_format(cb_sq);
    tile_regs_acquire();
    load_cb(cb_pack, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 1);

    cb_wait_front(cb_sq, 1);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    matmul_tiles(cb_sq, cb_one, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_sq, 1);

    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_k_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    cb_push_back(cb_f, 1);
    cb_pop_front(cb_rsum, 1);
    cb_pop_front(cb_one, 1);

    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_w, 1);
    cb_reserve_back(cb_out_c, 1);
    pack_reconfig_data_format(cb_out_c);
    tile_regs_acquire();
    load_cb(cb_pack, 0);
    load_cb(cb_f, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_w, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_c);
    tile_regs_release();
    cb_push_back(cb_out_c, 1);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_pack, 1);
    cb_pop_front(cb_w, 1);

    if constexpr (HAS_ROPE) {
        cb_wait_front(cb_x0, 1);
        cb_wait_front(cb_x1, 1);
        cb_wait_front(cb_cos, 1);
        cb_wait_front(cb_sin, 1);
        cb_reserve_back(cb_out_k, 2);
        pack_reconfig_data_format(cb_out_k);

        tile_regs_acquire();
        load_cb(cb_x0, 0); load_cb(cb_cos, 1); mul_binary_tile_init(); mul_binary_tile(0, 1, 0);
        load_cb(cb_x1, 1); load_cb(cb_sin, 2); mul_binary_tile_init(); mul_binary_tile(1, 2, 1);
        sub_binary_tile_init(); sub_binary_tile(0, 1, 0); tk::round_full(0);
        tile_regs_commit(); tile_regs_wait(); pack_tile(0, cb_out_k); tile_regs_release();

        tile_regs_acquire();
        load_cb(cb_x1, 0); load_cb(cb_cos, 1); mul_binary_tile_init(); mul_binary_tile(0, 1, 0);
        load_cb(cb_x0, 1); load_cb(cb_sin, 2); mul_binary_tile_init(); mul_binary_tile(1, 2, 1);
        add_binary_tile_init(); add_binary_tile(0, 1, 0); tk::round_full(0);
        tile_regs_commit(); tile_regs_wait(); pack_tile(0, cb_out_k); tile_regs_release();

        cb_push_back(cb_out_k, 2);
        cb_pop_front(cb_x0, 1);
        cb_pop_front(cb_x1, 1);
        cb_pop_front(cb_cos, 1);
        cb_pop_front(cb_sin, 1);
    }
}

#elif defined(STRATA_MLA_KV_WRITER)
#include "api/dataflow/dataflow_api.h"

inline void mla_zero_tile(uint64_t z, uint32_t dst) {
    for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = BF_TILE - off;
        noc_async_read(z, dst + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    // Runs on logical core (0,0) where 1-core HEIGHT_SHARDED L1 kv_sh lives -> direct local L1 writes!
    constexpr uint32_t L_TILES = get_compile_time_arg_val(0);   // 16
    constexpr bool HAS_ROPE = get_compile_time_arg_val(1) != 0;
    const uint32_t kv_addr = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_out_c = 16, cb_out_k = 17;
    const uint32_t n_tot = HAS_ROPE ? (L_TILES + 2u) : L_TILES;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < n_tot * BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t rem = n_tot * BF_TILE - off;
        noc_async_read(z, kv_addr + off, (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    cb_wait_front(cb_out_c, 1);
    invalidate_l1_cache();
    const uint32_t rdc = get_read_ptr(cb_out_c);
    for (uint32_t t = 0; t < L_TILES; ++t) {
        const uint32_t fl = (t < 16u) ? 0u : 2u;
        const uint32_t fr = t & 15u;
        const uint32_t off_l = fl * 512u + fr * 32u;
        const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
        const uint32_t dst = kv_addr + t * BF_TILE;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rdc + off_l);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rdc + off_r);
        tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
        tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
    cb_pop_front(cb_out_c, 1);

    if constexpr (HAS_ROPE) {
        cb_wait_front(cb_out_k, 2);
        invalidate_l1_cache();
        const uint32_t rdk = get_read_ptr(cb_out_k);
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t src = rdk + k * BF_TILE;
            const uint32_t dst = kv_addr + (L_TILES + k) * BF_TILE;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(src + 512u);
            tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
            tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
        cb_pop_front(cb_out_k, 2);
    }
    asm volatile("fence" ::: "memory");
}
#endif
