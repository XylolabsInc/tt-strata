// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Fused Blackhole Gated DeltaProduct (GDP) decode step READER (BRISC).
// One core per local head (10 cores for H_loc=10, Dk=128, Dv=64, U=3, conv_k=4).
// Zero semaphores, zero cross-core NoC traffic, trace-safe in-place conv_ring shift.
//
// Dataflow:
//   1. Zero staging slots and output CB padding via local MEM_ZEROS_BASE reads.
//   2. Batch all DRAM reads (qkv_raw, conv_ring[0..2], packed conv_taps, dec, bet,
//      neg_exp_a, dt_bias, gate_row, o_norm_w, consts) behind one barrier.
//   3. Push consts/taps/gate/norm_w, fill cb_g_in and cb_bet_in, pack 22 channel
//      tiles into 4 BF16 window tiles (cb_win), then issue in-place conv_ring writes.
//   4. Wait on cb_conv_out (1 BF16 tile), scatter q/k0/k1/k2 to cb_qk_raw (4 tiles)
//      and v0/v1/v2 to cb_v (6 tiles).
//   5. Wait on cb_qk_norm (4 FP32 tiles), scatter q_n to cb_q (4 tiles) and stream
//      k_u (u in U_ORD[0..2]) into cb_k (4 tiles, reused 3 times).
//   6. Wait for all conv_ring DRAM writes before returning.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {

constexpr uint32_t BF_TILE   = 2048u;
constexpr uint32_t FP32_TILE = 4096u;
constexpr uint32_t N_CONV    = 22u;   // 4 (q) + 12 (k0..k2) + 6 (v0..v2)

// CB plan (must match bh_gdp_step.py and bh_gdp_step_compute.cpp).
constexpr uint32_t cb_win      = 1u;
constexpr uint32_t cb_tap      = 2u;
constexpr uint32_t cb_g_in     = 3u;
constexpr uint32_t cb_bet_in   = 4u;
constexpr uint32_t cb_const    = 5u;
constexpr uint32_t cb_qscale   = 6u;
constexpr uint32_t cb_gate     = 7u;
constexpr uint32_t cb_norm_w   = 8u;
constexpr uint32_t cb_qk_raw   = 9u;
constexpr uint32_t cb_v        = 10u;
constexpr uint32_t cb_q        = 11u;
constexpr uint32_t cb_k        = 12u;
constexpr uint32_t cb_conv_out = 13u;
constexpr uint32_t cb_qk_norm  = 14u;
constexpr uint32_t cb_scr      = 15u;

// Element (r, c) offset in a 32x32 tile of four 16x16 row-major faces.
FORCE_INLINE uint32_t tidx(uint32_t r, uint32_t c) {
    return ((r >> 4u) << 9u) + ((r & 15u) << 4u) + ((c >> 4u) << 8u) + (c & 15u);
}

inline void zero_l1_bytes(uint32_t dst, uint32_t nbytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0u; off < nbytes; off += MEM_ZEROS_SIZE) {
        const uint32_t chunk = (nbytes - off < MEM_ZEROS_SIZE) ? (nbytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, chunk);
    }
}

template <uint32_t N>
FORCE_INLINE void copy_faces(
    const volatile tt_l1_ptr uint32_t* s0,
    const volatile tt_l1_ptr uint32_t* s1,
    volatile tt_l1_ptr uint32_t* d0,
    volatile tt_l1_ptr uint32_t* d1) {
    uint32_t a[N], b[N];
#pragma GCC unroll 16
    for (uint32_t w = 0u; w < N; ++w) {
        a[w] = s0[w];
    }
#pragma GCC unroll 16
    for (uint32_t w = 0u; w < N; ++w) {
        b[w] = s1[w];
    }
#pragma GCC unroll 16
    for (uint32_t w = 0u; w < N; ++w) {
        d0[w] = a[w];
    }
#pragma GCC unroll 16
    for (uint32_t w = 0u; w < N; ++w) {
        d1[w] = b[w];
    }
}

// Copy row rs of a BF16 tile at src into row rd of a BF16 tile at dst.
FORCE_INLINE void move_row_bf16(uint32_t src, uint32_t rs, uint32_t dst, uint32_t rd) {
    const volatile tt_l1_ptr uint32_t* s0 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src + tidx(rs, 0u) * 2u);
    const volatile tt_l1_ptr uint32_t* s1 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src + tidx(rs, 16u) * 2u);
    volatile tt_l1_ptr uint32_t* d0 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + tidx(rd, 0u) * 2u);
    volatile tt_l1_ptr uint32_t* d1 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + tidx(rd, 16u) * 2u);
    copy_faces<8u>(s0, s1, d0, d1);
}

// Copy a 128-byte slim BF16 row slot (face 0 at +0, face 1 at +64) into row rd of a BF16 tile.
FORCE_INLINE void pack_slim_row_bf16(uint32_t slot128, uint32_t dst_tile, uint32_t rd) {
    const volatile tt_l1_ptr uint32_t* s0 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(slot128);
    const volatile tt_l1_ptr uint32_t* s1 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(slot128 + 64u);
    volatile tt_l1_ptr uint32_t* d0 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + tidx(rd, 0u) * 2u);
    volatile tt_l1_ptr uint32_t* d1 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + tidx(rd, 16u) * 2u);
    copy_faces<8u>(s0, s1, d0, d1);
}

// Copy row rs of an FP32 tile at src into row rd of an FP32 tile at dst.
FORCE_INLINE void move_row_f32(uint32_t src, uint32_t rs, uint32_t dst, uint32_t rd) {
    const volatile tt_l1_ptr uint32_t* s0 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src + tidx(rs, 0u) * 4u);
    const volatile tt_l1_ptr uint32_t* s1 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src + tidx(rs, 16u) * 4u);
    volatile tt_l1_ptr uint32_t* d0 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + tidx(rd, 0u) * 4u);
    volatile tt_l1_ptr uint32_t* d1 =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + tidx(rd, 16u) * 4u);
    copy_faces<8u>(s0, s1, d0, d1);
    copy_faces<8u>(s0 + 8u, s1 + 8u, d0 + 8u, d1 + 8u);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t H_LOC = get_compile_time_arg_val(0);
    constexpr uint32_t U0    = get_compile_time_arg_val(1);
    constexpr uint32_t U1    = get_compile_time_arg_val(2);
    constexpr uint32_t U2    = get_compile_time_arg_val(3);
    constexpr uint32_t U_ORD[3] = {U0, U1, U2};

    constexpr auto qkv_args   = TensorAccessorArgs<4>();
    constexpr auto r0_args    = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto r1_args    = TensorAccessorArgs<r0_args.next_compile_time_args_offset()>();
    constexpr auto r2_args    = TensorAccessorArgs<r1_args.next_compile_time_args_offset()>();
    constexpr auto tap_args   = TensorAccessorArgs<r2_args.next_compile_time_args_offset()>();
    constexpr auto dec_args   = TensorAccessorArgs<tap_args.next_compile_time_args_offset()>();
    constexpr auto bet_args   = TensorAccessorArgs<dec_args.next_compile_time_args_offset()>();
    constexpr auto nea_args   = TensorAccessorArgs<bet_args.next_compile_time_args_offset()>();
    constexpr auto dt_args    = TensorAccessorArgs<nea_args.next_compile_time_args_offset()>();
    constexpr auto gate_args  = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto normw_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto const_args = TensorAccessorArgs<normw_args.next_compile_time_args_offset()>();

    uint32_t a = 0u;
    const uint32_t qkv_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t r0_addr    = get_arg_val<uint32_t>(a++);
    const uint32_t r1_addr    = get_arg_val<uint32_t>(a++);
    const uint32_t r2_addr    = get_arg_val<uint32_t>(a++);
    const uint32_t tap_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t dec_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t bet_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t nea_addr   = get_arg_val<uint32_t>(a++);
    const uint32_t dt_addr    = get_arg_val<uint32_t>(a++);
    const uint32_t gate_addr  = get_arg_val<uint32_t>(a++);
    const uint32_t normw_addr = get_arg_val<uint32_t>(a++);
    const uint32_t const_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h          = get_arg_val<uint32_t>(a++);

    const auto qkv_acc   = TensorAccessor(qkv_args, qkv_addr, BF_TILE);
    const auto r0_acc    = TensorAccessor(r0_args, r0_addr, BF_TILE);
    const auto r1_acc    = TensorAccessor(r1_args, r1_addr, BF_TILE);
    const auto r2_acc    = TensorAccessor(r2_args, r2_addr, BF_TILE);
    const auto tap_acc   = TensorAccessor(tap_args, tap_addr, BF_TILE);
    const auto dec_acc   = TensorAccessor(dec_args, dec_addr, FP32_TILE);
    const auto bet_acc   = TensorAccessor(bet_args, bet_addr, FP32_TILE);
    const auto nea_acc   = TensorAccessor(nea_args, nea_addr, FP32_TILE);
    const auto dt_acc    = TensorAccessor(dt_args, dt_addr, FP32_TILE);
    const auto gate_acc  = TensorAccessor(gate_args, gate_addr, BF_TILE);
    const auto normw_acc = TensorAccessor(normw_args, normw_addr, FP32_TILE);
    const auto const_acc = TensorAccessor(const_args, const_addr, FP32_TILE);

    // 64-byte aligned scratch layout inside cb_scr (12,288 B total).
    // l_raw, l_r1, l_r2 are contiguous (3 * 22 * 128 = 8,448 B) so one zero clears them.
    const uint32_t scr   = (get_write_ptr(cb_scr) + 63u) & ~63u;
    const uint32_t l_raw = scr;                       // 22 * 128 = 2,816 B
    const uint32_t l_r1  = l_raw + N_CONV * 128u;     // 22 * 128 = 2,816 B
    const uint32_t l_r2  = l_r1  + N_CONV * 128u;     // 22 * 128 = 2,816 B
    const uint32_t l_r0  = l_r2  + N_CONV * 128u;     // 22 * 128 = 2,816 B
    const uint32_t l_dec = l_r0  + N_CONV * 128u;     // 128 B
    const uint32_t l_dt  = l_dec + 128u;              // 128 B
    const uint32_t l_nea = l_dt  + 128u;              // 128 B
    const uint32_t l_b0  = l_nea + 128u;              // 128 B
    const uint32_t l_b1  = l_b0  + 128u;              // 128 B (total 11,904 B)

    cb_reserve_back(cb_win, 4u);
    cb_reserve_back(cb_tap, 4u);
    cb_reserve_back(cb_g_in, 3u);
    cb_reserve_back(cb_bet_in, 3u);
    cb_reserve_back(cb_const, 1u);
    cb_reserve_back(cb_qscale, 1u);
    cb_reserve_back(cb_gate, 2u);
    cb_reserve_back(cb_norm_w, 2u);

    const uint32_t win_ptr    = get_write_ptr(cb_win);
    const uint32_t tap_ptr    = get_write_ptr(cb_tap);
    const uint32_t gin_ptr    = get_write_ptr(cb_g_in);
    const uint32_t bet_ptr    = get_write_ptr(cb_bet_in);
    const uint32_t const_ptr  = get_write_ptr(cb_const);
    const uint32_t qscale_ptr = get_write_ptr(cb_qscale);
    const uint32_t gate_ptr   = get_write_ptr(cb_gate);
    const uint32_t normw_ptr  = get_write_ptr(cb_norm_w);

    // Phase 1a: zero buffers that will receive partial (row-0) DRAM reads so row 1..31 stay 0.
    zero_l1_bytes(l_raw, 3u * N_CONV * 128u);
    zero_l1_bytes(gate_ptr, 2u * BF_TILE);
    zero_l1_bytes(normw_ptr, 2u * FP32_TILE);
    noc_async_read_barrier();

    // Phase 1b: overlap zeroing of packed/scattered CBs with all DRAM reads in one barrier.
    zero_l1_bytes(win_ptr, 4u * BF_TILE);
    zero_l1_bytes(gin_ptr, 3u * FP32_TILE);
    zero_l1_bytes(bet_ptr, 3u * FP32_TILE);
    zero_l1_bytes(get_write_ptr(cb_qk_raw), 4u * BF_TILE);
    zero_l1_bytes(get_write_ptr(cb_v), 6u * BF_TILE);
    zero_l1_bytes(get_write_ptr(cb_q), 4u * FP32_TILE);
    zero_l1_bytes(get_write_ptr(cb_k), 4u * FP32_TILE);

    auto conv_tid = [&](uint32_t c) -> uint32_t {
        if (c < 4u) {
            return h * 4u + c;
        }
        if (c < 16u) {
            return H_LOC * 4u + h * 12u + (c - 4u);
        }
        return H_LOC * 16u + h * 6u + (c - 16u);
    };

    // Row 0 of a BF16 tile: face 0 (32 B at +0) and face 1 (32 B at +512), both 64B-aligned.
    auto read_row0_bf16_slim = [&](const auto& acc, uint32_t tid, uint32_t dst128) {
        const uint64_t na = acc.get_noc_addr(tid);
        noc_async_read(na, dst128, 32u);
        noc_async_read(na + 512u, dst128 + 64u, 32u);
    };
    // Row 0 of an FP32 tile: face 0 (64 B at +0) and face 1 (64 B at +1024), both 64B-aligned.
    auto read_row0_f32_slim = [&](const auto& acc, uint32_t tid, uint32_t dst128) {
        const uint64_t na = acc.get_noc_addr(tid);
        noc_async_read(na, dst128, 64u);
        noc_async_read(na + 1024u, dst128 + 64u, 64u);
    };

    // Static constants and pre-packed conv taps for head h.
    noc_async_read_page(0u, const_acc, const_ptr);
    noc_async_read_page(1u, const_acc, qscale_ptr);
    for (uint32_t j = 0u; j < 4u; ++j) {
        noc_async_read_page(h * 4u + j, tap_acc, tap_ptr + j * BF_TILE);
    }

    // Conv inputs (22 channel tiles of qkv_raw and conv_ring[0..2]).
    for (uint32_t c = 0u; c < N_CONV; ++c) {
        const uint32_t tid = conv_tid(c);
        read_row0_bf16_slim(qkv_acc, tid, l_raw + c * 128u);
        read_row0_bf16_slim(r0_acc, tid, l_r0 + c * 128u);
        read_row0_bf16_slim(r1_acc, tid, l_r1 + c * 128u);
        read_row0_bf16_slim(r2_acc, tid, l_r2 + c * 128u);
    }

    // Scalar gate inputs for head h.
    const uint32_t dec_t = h >> 5u;
    const uint32_t dec_c = h & 31u;
    read_row0_f32_slim(dec_acc, dec_t, l_dec);
    read_row0_f32_slim(dt_acc, dec_t, l_dt);
    read_row0_f32_slim(nea_acc, dec_t, l_nea);

    const uint32_t bet_t0 = (h * 3u) >> 5u;
    const uint32_t bet_t1 = (h * 3u + 2u) >> 5u;
    read_row0_f32_slim(bet_acc, bet_t0, l_b0);
    if (bet_t1 != bet_t0) {
        read_row0_f32_slim(bet_acc, bet_t1, l_b1);
    }

    // Output gate (2 BF16 tiles) and per-head RMSNorm weight (2 FP32 tiles), row 0 only.
    for (uint32_t vt = 0u; vt < 2u; ++vt) {
        const uint64_t ga = gate_acc.get_noc_addr(h * 2u + vt);
        noc_async_read(ga, gate_ptr + vt * BF_TILE, 32u);
        noc_async_read(ga + 512u, gate_ptr + vt * BF_TILE + 512u, 32u);

        const uint64_t wa = normw_acc.get_noc_addr(h * 2u + vt);
        noc_async_read(wa, normw_ptr + vt * FP32_TILE, 64u);
        noc_async_read(wa + 1024u, normw_ptr + vt * FP32_TILE + 1024u, 64u);
    }

    noc_async_read_barrier();
    invalidate_l1_cache();

    // Push DRAM-filled CBs immediately.
    cb_push_back(cb_const, 1u);
    cb_push_back(cb_qscale, 1u);
    cb_push_back(cb_tap, 4u);
    cb_push_back(cb_gate, 2u);
    cb_push_back(cb_norm_w, 2u);

    // Phase 2: fill cb_g_in (words 0..63 of all 4 faces = rows 0..3 per face) and cb_bet_in (row 0).
    const uint32_t dec_bits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_dec)[dec_c];
    const uint32_t dt_bits  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_dt)[dec_c];
    const uint32_t nea_bits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_nea)[dec_c];
    const uint32_t g_vals[3] = {dec_bits, dt_bits, nea_bits};
    for (uint32_t k = 0u; k < 3u; ++k) {
        for (uint32_t f = 0u; f < 4u; ++f) {
            volatile tt_l1_ptr uint32_t* p =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gin_ptr + k * FP32_TILE + f * 1024u);
            const uint32_t v = g_vals[k];
            for (uint32_t w = 0u; w < 64u; ++w) {
                p[w] = v;
            }
        }
    }
    strata::store_done(gin_ptr + 2u * FP32_TILE + 3u * 1024u + 63u * 4u);
    cb_push_back(cb_g_in, 3u);

    for (uint32_t u = 0u; u < 3u; ++u) {
        const uint32_t bi = h * 3u + u;
        const uint32_t bt = bi >> 5u;
        const uint32_t bc = bi & 31u;
        const uint32_t src_b = (bt == bet_t0) ? l_b0 : l_b1;
        const uint32_t v = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b)[bc];
        volatile tt_l1_ptr uint32_t* p0 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bet_ptr + u * FP32_TILE);
        volatile tt_l1_ptr uint32_t* p1 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bet_ptr + u * FP32_TILE + 1024u);
        for (uint32_t c = 0u; c < 16u; ++c) {
            p0[c] = v;
            p1[c] = v;
        }
    }
    strata::store_done(bet_ptr + 2u * FP32_TILE + 1024u + 15u * 4u);
    cb_push_back(cb_bet_in, 3u);

    // Phase 3: pack 22 channel tiles into 4 BF16 window tiles (ring[0..2], qkv_raw).
    for (uint32_t c = 0u; c < N_CONV; ++c) {
        pack_slim_row_bf16(l_r0 + c * 128u, win_ptr + 0u * BF_TILE, c);
        pack_slim_row_bf16(l_r1 + c * 128u, win_ptr + 1u * BF_TILE, c);
        pack_slim_row_bf16(l_r2 + c * 128u, win_ptr + 2u * BF_TILE, c);
        pack_slim_row_bf16(l_raw + c * 128u, win_ptr + 3u * BF_TILE, c);
    }
    strata::store_done(win_ptr + 3u * BF_TILE + tidx(N_CONV - 1u, 16u) * 2u + 28u);
    cb_push_back(cb_win, 4u);

    // Phase 4: wait on conv+SiLU tile and scatter into cb_qk_raw (rows 0..3) and cb_v (row 0).
    // Runs before conv_ring writeback so TRISC is not stalled waiting for BRISC NoC write issue.
    cb_wait_front(cb_conv_out, 1u);
    invalidate_l1_cache();
    cb_reserve_back(cb_qk_raw, 4u);
    cb_reserve_back(cb_v, 6u);
    const uint32_t co_ptr = get_read_ptr(cb_conv_out);
    const uint32_t qkr_ptr = get_write_ptr(cb_qk_raw);
    const uint32_t v_ptr   = get_write_ptr(cb_v);
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        move_row_bf16(co_ptr, 0u + kt, qkr_ptr + kt * BF_TILE, 0u);   // q
        move_row_bf16(co_ptr, 4u + kt, qkr_ptr + kt * BF_TILE, 1u);   // k0
        move_row_bf16(co_ptr, 8u + kt, qkr_ptr + kt * BF_TILE, 2u);   // k1
        move_row_bf16(co_ptr, 12u + kt, qkr_ptr + kt * BF_TILE, 3u);  // k2
    }
    for (uint32_t vi = 0u; vi < 6u; ++vi) {
        move_row_bf16(co_ptr, 16u + vi, v_ptr + vi * BF_TILE, 0u);    // v0, v1, v2
    }
    strata::store_done(v_ptr + 5u * BF_TILE + tidx(0u, 16u) * 2u + 28u);
    cb_push_back(cb_qk_raw, 4u);
    cb_push_back(cb_v, 6u);
    cb_pop_front(cb_conv_out, 1u);

    // Phase 5: wait on batched L2 norm (cb_qk_norm), push cb_q and stream cb_k per step.
    cb_wait_front(cb_qk_norm, 4u);
    invalidate_l1_cache();
    const uint32_t qkn_ptr = get_read_ptr(cb_qk_norm);

    cb_reserve_back(cb_q, 4u);
    const uint32_t q_ptr = get_write_ptr(cb_q);
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        move_row_f32(qkn_ptr + kt * FP32_TILE, 0u, q_ptr + kt * FP32_TILE, 0u);
    }
    strata::store_done(q_ptr + 3u * FP32_TILE + tidx(0u, 16u) * 4u + 60u);
    cb_push_back(cb_q, 4u);

    for (uint32_t s = 0u; s < 3u; ++s) {
        const uint32_t row = 1u + U_ORD[s];
        cb_reserve_back(cb_k, 4u);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            move_row_f32(qkn_ptr + kt * FP32_TILE, row, k_ptr + kt * FP32_TILE, 0u);
        }
        strata::store_done(k_ptr + 3u * FP32_TILE + tidx(0u, 16u) * 4u + 60u);
        cb_push_back(cb_k, 4u);
    }
    cb_pop_front(cb_qk_norm, 4u);

    // Phase 6: issue in-place conv_ring shift writes (r0 <- r1, r1 <- r2, r2 <- qkv_raw)
    // while TRISC finishes step u=2, q @ S, and RMSNorm. Both address and 64B length are aligned;
    // bytes 32..63 and 96..127 of l_r1/l_r2/l_raw were zeroed in Phase 1a (row 1 stays 0).
    auto write_row0_bf16_slim = [&](const auto& acc, uint32_t tid, uint32_t src128) {
        const uint64_t na = acc.get_noc_addr(tid);
        noc_async_write(src128, na, 64u);
        noc_async_write(src128 + 64u, na + 512u, 64u);
    };
    for (uint32_t c = 0u; c < N_CONV; ++c) {
        const uint32_t tid = conv_tid(c);
        write_row0_bf16_slim(r0_acc, tid, l_r1 + c * 128u);
        write_row0_bf16_slim(r1_acc, tid, l_r2 + c * 128u);
        write_row0_bf16_slim(r2_acc, tid, l_raw + c * 128u);
    }

    // Ensure all conv_ring DRAM writes finish before ending the kernel.
    noc_async_write_barrier();
}
