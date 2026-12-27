// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore H_loc-core 1-PASS fused KDA + GatedRMSNorm READER (BRISC).
// 1 core per head (4x less NOC traffic than 4-cores/head, zero duplicated Q/K/F/B reads!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
inline void zero_l1_bytes(uint32_t dst, uint32_t nbytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < nbytes; off += MEM_ZEROS_SIZE) {
        uint32_t chunk = (nbytes - off < MEM_ZEROS_SIZE) ? (nbytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, chunk);
    }
}
inline void build_win_and_shift_slim(uint32_t cs_l1, uint32_t in_l1, uint32_t win_l1) {
    for (uint32_t face = 0; face < 2u; ++face) {
        volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs_l1 + face * 128u);
        volatile tt_l1_ptr uint32_t* wn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win_l1 + face * 512u);
        const tt_l1_ptr uint32_t* xi    = reinterpret_cast<const tt_l1_ptr uint32_t*>(in_l1 + face * 64u);
        for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t r0 = cs[j];
            uint32_t r1 = cs[8u + j];
            uint32_t r2 = cs[16u + j];
            uint32_t r3 = xi[j];
            wn[j]       = r0;
            wn[8u + j]  = r1;
            wn[16u + j] = r2;
            wn[24u + j] = r3;
            cs[j]       = r1;
            cs[8u + j]  = r2;
            cs[16u + j] = r3;
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t QT = get_compile_time_arg_val(0);
    constexpr auto all6_args   = TensorAccessorArgs<1>();
    constexpr auto cstate_args = TensorAccessorArgs<all6_args.next_compile_time_args_offset()>();
    constexpr auto taps_args   = TensorAccessorArgs<cstate_args.next_compile_time_args_offset()>();
    constexpr auto dt_args     = TensorAccessorArgs<taps_args.next_compile_time_args_offset()>();
    constexpr auto ea_args     = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto ow_args     = TensorAccessorArgs<ea_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t all6_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t cstate_addr = get_arg_val<uint32_t>(a++);
    const uint32_t taps_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t dt_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t ea_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t ow_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t h           = get_arg_val<uint32_t>(a++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t FP32_TILE = 4096;

    const auto all6_acc   = TensorAccessor(all6_args, all6_addr, BF_TILE);
    const auto cstate_acc = TensorAccessor(cstate_args, cstate_addr, BF_TILE);
    const auto taps_acc   = TensorAccessor(taps_args, taps_addr, BF_TILE);
    const auto dt_acc     = TensorAccessor(dt_args, dt_addr, FP32_TILE);
    const auto ea_acc     = TensorAccessor(ea_args, ea_addr, FP32_TILE);
    const auto ow_acc     = TensorAccessor(ow_args, ow_addr, BF_TILE);

    constexpr uint32_t cb_win = 1, cb_tap = 2, cb_f = 3, cb_dt = 4, cb_ea = 5;
    constexpr uint32_t cb_b = 6, cb_c = 7, cb_scr = 8, cb_g = 9, cb_ow = 10;

    cb_reserve_back(cb_scr, 1);
    cb_reserve_back(cb_win, 12);
    cb_reserve_back(cb_tap, 12);
    cb_reserve_back(cb_f, 4);
    cb_reserve_back(cb_dt, 4);
    cb_reserve_back(cb_ea, 4);
    cb_reserve_back(cb_b, 1);
    cb_reserve_back(cb_c, 3);
    cb_reserve_back(cb_g, 4);
    cb_reserve_back(cb_ow, 4);

    const uint32_t scr_ptr = get_write_ptr(cb_scr);
    const uint32_t l_cs    = scr_ptr;           // 12 * 256 = 3072 B
    const uint32_t l_in    = scr_ptr + 3072u;   // 13 * 128 = 1664 B (total 4736 <= 5120)
    const uint32_t win_ptr = get_write_ptr(cb_win);
    const uint32_t tap_ptr = get_write_ptr(cb_tap);
    const uint32_t f_ptr   = get_write_ptr(cb_f);
    const uint32_t dt_ptr  = get_write_ptr(cb_dt);
    const uint32_t ea_ptr  = get_write_ptr(cb_ea);
    const uint32_t b_ptr   = get_write_ptr(cb_b);
    const uint32_t c_ptr   = get_write_ptr(cb_c);
    const uint32_t g_ptr   = get_write_ptr(cb_g);
    const uint32_t ow_ptr  = get_write_ptr(cb_ow);

    const uint32_t q_base = h * 4u;
    const uint32_t k_base = QT + h * 4u;
    const uint32_t v_base = 2u * QT + h * 4u;
    const uint32_t f_base = 3u * QT + h * 4u;
    const uint32_t g_base = 4u * QT + h * 4u;
    const uint32_t b_tile = 5u * QT;

    auto read_row0_bf16 = [&](uint32_t tid, uint32_t dst) {
        uint64_t na = all6_acc.get_noc_addr(tid);
        noc_async_read(na, dst, 32u);
        noc_async_read(na + 512u, dst + 64u, 32u);
    };
    auto read_rows03_slim = [&](const auto& acc, uint32_t tid, uint32_t dst256) {
        uint64_t na = acc.get_noc_addr(tid);
        noc_async_read(na, dst256, 128u);
        noc_async_read(na + 512u, dst256 + 128u, 128u);
    };
    auto read_rows03_tile = [&](const auto& acc, uint32_t tid, uint32_t tile_dst) {
        uint64_t na = acc.get_noc_addr(tid);
        noc_async_read(na, tile_dst, 128u);
        noc_async_read(na + 512u, tile_dst + 512u, 128u);
    };
    auto read_row0_bf16_tile = [&](const auto& acc, uint32_t tid, uint32_t tile_dst) {
        uint64_t na = acc.get_noc_addr(tid);
        noc_async_read(na, tile_dst, 32u);
        noc_async_read(na + 512u, tile_dst + 512u, 32u);
    };
    auto read_row0_f32_tile = [&](const auto& acc, uint32_t tid, uint32_t tile_dst) {
        uint64_t na = acc.get_noc_addr(tid);
        noc_async_read(na, tile_dst, 64u);
        noc_async_read(na + 1024u, tile_dst + 1024u, 64u);
    };

    // Overlap: issue cstate + all6 scratch reads FIRST, then zero tile buffers concurrently!
    for (uint32_t t = 0; t < 4u; ++t) {
        read_rows03_slim(cstate_acc, q_base + t, l_cs + t * 256u);
        read_rows03_slim(cstate_acc, k_base + t, l_cs + (4u + t) * 256u);
        read_rows03_slim(cstate_acc, v_base + t, l_cs + (8u + t) * 256u);
        read_row0_bf16(q_base + t, l_in + t * 128u);
        read_row0_bf16(k_base + t, l_in + (4u + t) * 128u);
        read_row0_bf16(v_base + t, l_in + (8u + t) * 128u);
    }
    read_row0_bf16(b_tile, l_in + 12u * 128u);

    zero_l1_bytes(win_ptr, 12u * BF_TILE);
    zero_l1_bytes(tap_ptr, 12u * BF_TILE);
    zero_l1_bytes(f_ptr, 4u * BF_TILE);
    zero_l1_bytes(dt_ptr, 4u * FP32_TILE);
    zero_l1_bytes(ea_ptr, 4u * FP32_TILE);
    zero_l1_bytes(b_ptr, BF_TILE);
    zero_l1_bytes(c_ptr, 3u * FP32_TILE);
    zero_l1_bytes(g_ptr, 4u * BF_TILE);
    zero_l1_bytes(ow_ptr, 4u * BF_TILE);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Now issue slim reads into zeroed tiles AND build cb_c/cb_b/cb_win concurrently!
    for (uint32_t t = 0; t < 4u; ++t) {
        read_rows03_tile(taps_acc, q_base + t, tap_ptr + t * BF_TILE);
        read_rows03_tile(taps_acc, k_base + t, tap_ptr + (4u + t) * BF_TILE);
        read_rows03_tile(taps_acc, v_base + t, tap_ptr + (8u + t) * BF_TILE);
        read_row0_bf16_tile(all6_acc, f_base + t, f_ptr + t * BF_TILE);
        read_row0_f32_tile(dt_acc, h * 4u + t, dt_ptr + t * FP32_TILE);
        read_row0_f32_tile(ea_acc, h * 4u + t, ea_ptr + t * FP32_TILE);
        read_row0_bf16_tile(all6_acc, g_base + t, g_ptr + t * BF_TILE);
        read_row0_bf16_tile(ow_acc, t, ow_ptr + t * BF_TILE);
    }

    constexpr uint32_t ONE_F32 = 0x3F800000u;
    volatile tt_l1_ptr uint32_t* c0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr);
    c0[0] = ONE_F32; c0[1] = ONE_F32; c0[2] = ONE_F32; c0[3] = ONE_F32;
    volatile tt_l1_ptr uint32_t* c1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + FP32_TILE);
    volatile tt_l1_ptr uint32_t* c1_f2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + FP32_TILE + 2048u);
    for (uint32_t r = 0; r < 16u; ++r) { c1_f0[r * 16u] = ONE_F32; c1_f2[r * 16u] = ONE_F32; }
    volatile tt_l1_ptr uint32_t* c2_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + 2u * FP32_TILE);
    volatile tt_l1_ptr uint32_t* c2_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + 2u * FP32_TILE + 1024u);
    for (uint32_t c = 0; c < 16u; ++c) { c2_f0[c] = ONE_F32; c2_f1[c] = ONE_F32; }

    const uint32_t b_off = (h < 16u) ? (h * 2u) : (64u + (h - 16u) * 2u);
    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b_ptr) = *reinterpret_cast<const tt_l1_ptr uint16_t*>(l_in + 12u * 128u + b_off);

    for (uint32_t i = 0; i < 12u; ++i) {
        build_win_and_shift_slim(l_cs + i * 256u, l_in + i * 128u, win_ptr + i * BF_TILE);
    }
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");

    cb_push_back(cb_c, 3);
    cb_push_back(cb_win, 12);
    cb_push_back(cb_tap, 12);
    cb_push_back(cb_f, 4);
    cb_push_back(cb_dt, 4);
    cb_push_back(cb_ea, 4);
    cb_push_back(cb_b, 1);
    cb_push_back(cb_g, 4);
    cb_push_back(cb_ow, 4);

    // Async slim writeback of all 12 updated conv_state tiles while TRISC computes!
    strata::store_done(l_cs + 11u * 256u + 128u + 23u * sizeof(uint32_t));
    auto write_rows03_slim = [&](uint32_t tid, uint32_t src256) {
        uint64_t na = cstate_acc.get_noc_addr(tid);
        noc_async_write(src256, na, 128u);
        noc_async_write(src256 + 128u, na + 512u, 128u);
    };
    for (uint32_t t = 0; t < 4u; ++t) {
        write_rows03_slim(q_base + t, l_cs + t * 256u);
        write_rows03_slim(k_base + t, l_cs + (4u + t) * 256u);
        write_rows03_slim(v_base + t, l_cs + (8u + t) * 256u);
    }
    noc_async_write_barrier();
}
