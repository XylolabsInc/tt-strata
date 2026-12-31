// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Fused single-token decode attention for DeepSeek-V4.1-Flash on Blackhole.
// Zero-semaphore multi-core program (H_PER heads per worker core, D = 512, R = 64):
//   1. Reads dynamic pos, sliding-window start, current kv_row, cos/sin, masks and sinks from device tensors.
//   2. Applies trailing-64 interleaved RoPE to Q heads and the current KV row (on SFPU in FP32).
//   3. Streams sliding-window pages (substituting the new rotated KV row at kv_row) and compressed pages,
//      computing online FP32 softmax attention with per-head sink (max taken before exp).
//   4. Applies inverse trailing-64 interleaved RoPE to the result and writes grouped [1, 1, 1, G_h * 512] rows
//      for wo_a (and core 0 writes rotated kv_rot [1, 1, 1, 512] for the separate cache write_row op).

#include <cstdint>

constexpr uint32_t BF_TILE = 2048u;
constexpr uint32_t FP32_TILE = 4096u;
constexpr uint32_t DT = 16u;       // head_dim / 32 = 512 / 32
constexpr uint32_t RT = 2u;        // rope_dim / 32 = 64 / 32
constexpr uint32_t ROPE_T0 = 14u;  // trailing-64 starts at tile 14 (dim 448)

// Circular buffer indices (28 base CBs plus two optional counts, strictly 1 producer and 1 consumer per CB).
#ifdef STRATA_LIVE_RATE
constexpr uint32_t cb_count_c = 28u;
constexpr uint32_t cb_count_w = 29u;
#endif
#if defined(DS_SPLIT_QK) || defined(DS_SPLIT_PV)
constexpr uint32_t cb_compute_count = 28u;
constexpr uint32_t cb_writer_count = 29u;
#endif

constexpr uint32_t cb_q = 0u;             // 16 BF16: rotated Q (rows 0..H_PER-1)
constexpr uint32_t cb_kv = 1u;            // 32 BF16: double-buffered KV block (2 * 16 tiles)
constexpr uint32_t cb_kt = 2u;            // 16 BF16: transposed K_b^T
constexpr uint32_t cb_mask = 3u;          //  2 BF16: double-buffered block mask
constexpr uint32_t cb_fwd_x = 4u;         //  2 BF16: forward RoPE input (rows 0..H_PER-1=Q, row H_PER=kv)
constexpr uint32_t cb_fwd_j = 5u;         //  2 BF16: forward RoPE (x @ J_64)
constexpr uint32_t cb_cos = 6u;           //  2 BF16: cos_rm[pos] broadcast
constexpr uint32_t cb_sin = 7u;           //  2 BF16: sin_rm[pos] broadcast
constexpr uint32_t cb_one = 8u;           //  1 BF16: all-ones tile (1.0 BF16)
constexpr uint32_t cb_scores_w = 9u;      //  1 FP32 (Default): scores S_b -> NCRISC
constexpr uint32_t cb_mnew = 10u;         //  1 FP32 (UnpackToDestFp32): m_new broadcast
constexpr uint32_t cb_mdiff = 11u;        //  1 FP32 (UnpackToDestFp32): (m_old - m_new) broadcast
constexpr uint32_t cb_eb = 12u;           //  1 FP32 (Default): exp(S_b - m_new) for FPU matmuls
constexpr uint32_t cb_rho = 13u;          //  1 FP32 (UnpackToDestFp32): exp(m_old - m_new)
constexpr uint32_t cb_z_a = 14u;          //  1 FP32 (UnpackToDestFp32): running Z ping
constexpr uint32_t cb_invz = 15u;         //  1 FP32 (UnpackToDestFp32): 1 / Z broadcast
constexpr uint32_t cb_acc_a = 16u;        // 16 FP32 (UnpackToDestFp32): running A ping
constexpr uint32_t cb_acc_b = 17u;        // 16 FP32 (UnpackToDestFp32): running A pong
constexpr uint32_t cb_fwd_rope_out = 18u; //  2 BF16: forward RoPE output -> BRISC
constexpr uint32_t cb_out = 19u;          // 16 BF16: normalized O -> NCRISC
constexpr uint32_t cb_rscr = 20u;         //  1 x 8192 B: BRISC aligned scratch
constexpr uint32_t cb_wscr = 21u;         //  1 x 4096 B: NCRISC aligned scratch
constexpr uint32_t cb_scores_c = 22u;     //  2 FP32 (UnpackToDestFp32): scaled/masked scores S_b -> TRISC
constexpr uint32_t cb_inv_rope_out = 23u; //  2 BF16: inverse RoPE output -> NCRISC
constexpr uint32_t cb_inv_x = 24u;        //  2 BF16: inverse RoPE input -> TRISC
constexpr uint32_t cb_inv_j = 25u;        //  2 BF16: inverse RoPE (o @ J_64) -> TRISC
constexpr uint32_t cb_z_b = 26u;          //  1 FP32 (UnpackToDestFp32): running Z pong
constexpr uint32_t cb_z_out = 27u;        //  1 FP32 (Default): final Z -> NCRISC

#if defined(STRATA_DS_ATTN_READER) || defined(STRATA_DS_ATTN_WRITER)
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace ds_attn {

FORCE_INLINE void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0u; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

FORCE_INLINE void copy32(uint32_t dst, uint32_t src) {
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        d[i] = s[i];
    }
}

// Compute (u @ J_64) on 16 BF16 values (8 uint32 words):
// For each pair (u_{2k}, u_{2k+1}) packed in word w: (-u_{2k+1}, +u_{2k}).
FORCE_INLINE void copy32_j64(uint32_t dst, uint32_t src) {
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t w = s[i];
        d[i] = ((w >> 16u) ^ 0x8000u) | ((w & 0xFFFFu) << 16u);
    }
}

// Aligned read of one 32-bit word at `offset` within `bytes` from page `page`.
// Places the L1 destination at the same offset modulo 64 as the source address.
template <typename Acc>
FORCE_INLINE uint32_t read_word(const Acc& acc, uint32_t page, uint32_t offset, uint32_t l1_scratch, uint32_t bytes) {
    const uint64_t src = acc.get_noc_addr(page, 0u);
    const uint32_t at = l1_scratch + ((static_cast<uint32_t>(src) - l1_scratch) & 63u);
    noc_async_read(src, at, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(at + offset)[0];
}

FORCE_INLINE uint32_t bf16_row_off(uint32_t r) {
    return (r >> 4u) * 1024u + (r & 15u) * 32u;
}

#if defined(STRATA_DS_ATTN_READER) && (defined(DS_SPLIT_QK) || defined(DS_SPLIT_PV))
// The same count goes to both consumers, including zero on idle QK workers.
// Partial pages stay in the trace with the original per-key mask.
inline uint32_t publish_work(uint32_t pos, uint32_t lane) {
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr uint32_t rate = get_compile_time_arg_val(3);
    const uint32_t filled = ((pos + 1u) / rate + 31u) / 32u;
    const uint32_t blocks = W + (filled < C ? filled : C);
#ifdef DS_SPLIT_QK
    constexpr uint32_t lanes = get_compile_time_arg_val(4);
    const uint32_t count = (blocks + lanes - 1u - lane) / lanes;
#else
    const uint32_t count = blocks;
#endif
    cb_reserve_back(cb_compute_count, 1);
    cb_reserve_back(cb_writer_count, 1);
    auto cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_compute_count));
    auto wr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_writer_count));
    cp[0] = count;
    cp[1] = lane;
    wr[0] = count;
    strata::store_done(cp + 1);
    strata::store_done(wr);
    cb_push_back(cb_compute_count, 1);
    cb_push_back(cb_writer_count, 1);
    return count;
}
#endif
#if defined(STRATA_DS_ATTN_WRITER) && (defined(DS_SPLIT_QK) || defined(DS_SPLIT_PV))
inline uint32_t writer_count() {
    cb_wait_front(cb_writer_count, 1);
    invalidate_l1_cache();
    const uint32_t n = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_writer_count));
    cb_pop_front(cb_writer_count, 1);
    return n;
}
#endif

}  // namespace ds_attn
#endif

#if defined(STRATA_DS_ATTN_READER) && defined(DS_SPLIT_PV)

void kernel_main() {
    constexpr uint32_t heads = get_compile_time_arg_val(0);
    constexpr auto pa = TensorAccessorArgs<5>();
    constexpr auto fa = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ra = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto va = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto wa = TensorAccessorArgs<va.next_compile_time_args_offset()>();
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(0), 4u);
    const auto first = TensorAccessor(fa, get_arg_val<uint32_t>(1), BF_TILE);
    const auto row = TensorAccessor(ra, get_arg_val<uint32_t>(2), 4u);
    const auto cos_tab = TensorAccessor(ca, get_arg_val<uint32_t>(3), 128u);
    const auto sin_tab = TensorAccessor(sa, get_arg_val<uint32_t>(4), 128u);
    const auto values = TensorAccessor(va, get_arg_val<uint32_t>(5), BF_TILE);
    const auto window = TensorAccessor(wa, get_arg_val<uint32_t>(6), BF_TILE);
    const uint32_t h0 = get_arg_val<uint32_t>(7);
    const uint32_t lane = get_arg_val<uint32_t>(8);
    cb_reserve_back(cb_rscr, 1);
    const uint32_t tmp = get_write_ptr(cb_rscr);
    const uint32_t p = ds_attn::read_word(pos, 0, 0, tmp, 4);
    const uint32_t blocks = ds_attn::publish_work(p, lane);
    uint32_t target = 0, block = blocks;
    if (h0 == 0) {
        target = ds_attn::read_word(row, 0, 0, tmp, 4) / 32u;
        block = target - ds_attn::read_word(first, 0, 8, tmp, 16) / 32u;
    }
    cb_reserve_back(cb_one, 1);
    auto one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < BF_TILE / 4; ++i) one[i] = 0x3f803f80u;
    strata::store_done(one + BF_TILE / 4 - 1);
    cb_push_back(cb_one, 1);

    if (lane == 7u) {
        cb_reserve_back(cb_cos, RT);
        cb_reserve_back(cb_sin, RT);
        const uint32_t c = get_write_ptr(cb_cos), s = get_write_ptr(cb_sin);
        ds_attn::zero_l1(get_noc_addr(MEM_ZEROS_BASE), c, RT * BF_TILE);
        ds_attn::zero_l1(get_noc_addr(MEM_ZEROS_BASE), s, RT * BF_TILE);
        noc_async_read_page(p, cos_tab, tmp);
        noc_async_read_page(p, sin_tab, tmp + 128u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t k = 0; k < 4; ++k) {
            for (uint32_t r = 0; r < heads; ++r) {
                const uint32_t off = (k / 2) * BF_TILE + (k % 2) * 512u + r * 32u;
                ds_attn::copy32(c + off, tmp + k * 32u);
                ds_attn::copy32(s + off, tmp + 128u + k * 32u);
            }
        }
        strata::store_done(c + BF_TILE + 512u + heads * 32u - 4u);
        strata::store_done(s + BF_TILE + 512u + heads * 32u - 4u);
        cb_push_back(cb_cos, RT);
        cb_push_back(cb_sin, RT);
    }
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_reserve_back(cb_kv, 2);
        const uint32_t v = get_write_ptr(cb_kv);
        for (uint32_t k = 0; k < 2; ++k)
            noc_async_read_page(b * DT + lane * 2 + k, values, v + k * BF_TILE);
        noc_async_read_barrier();
        // One team commits the substituted page. No other program reads the
        // window between QK and PV. Each stripe owns two disjoint tiles.
        if (b == block) {
            for (uint32_t k = 0; k < 2; ++k)
                noc_async_write_page(target * DT + lane * 2 + k, window, v + k * BF_TILE);
            noc_async_write_barrier();
        }
        cb_push_back(cb_kv, 2);
    }
}

#elif defined(STRATA_DS_ATTN_READER)

void kernel_main() {
    constexpr uint32_t H_PER = get_compile_time_arg_val(0);
    constexpr uint32_t W_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t C_TILES = get_compile_time_arg_val(2);
#ifndef STRATA_LIVE_RATE
    constexpr uint32_t TOTAL_TILES = W_TILES + C_TILES;
#endif

#ifdef DS_SPLIT_QK
    constexpr uint32_t lanes = get_compile_time_arg_val(4);
    constexpr auto qb_args = TensorAccessorArgs<5>();
#else
    constexpr auto qb_args = TensorAccessorArgs<3>();
#endif
    constexpr auto kv_args = TensorAccessorArgs<qb_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto first_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto kvrow_args = TensorAccessorArgs<first_args.next_compile_time_args_offset()>();
    constexpr auto kvp_args = TensorAccessorArgs<kvrow_args.next_compile_time_args_offset()>();
    constexpr auto compp_args = TensorAccessorArgs<kvp_args.next_compile_time_args_offset()>();
    constexpr auto wmask_args = TensorAccessorArgs<compp_args.next_compile_time_args_offset()>();
    constexpr auto cmask_args = TensorAccessorArgs<wmask_args.next_compile_time_args_offset()>();
    constexpr auto kvrot_args = TensorAccessorArgs<cmask_args.next_compile_time_args_offset()>();

    uint32_t a = 0u;
    const uint32_t qb_addr = get_arg_val<uint32_t>(a++);
    const uint32_t kv_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cos_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sin_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    const uint32_t first_addr = get_arg_val<uint32_t>(a++);
    const uint32_t kvrow_addr = get_arg_val<uint32_t>(a++);
    const uint32_t kvp_addr = get_arg_val<uint32_t>(a++);
    const uint32_t compp_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wmask_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cmask_addr = get_arg_val<uint32_t>(a++);
    const uint32_t kvrot_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h0 = get_arg_val<uint32_t>(a++);
#ifdef DS_SPLIT_QK
    const uint32_t lane = get_arg_val<uint32_t>(a++);
#else
    const uint32_t write_kv_rot = get_arg_val<uint32_t>(a++);
#endif

    const auto qb_acc = TensorAccessor(qb_args, qb_addr, BF_TILE);
    const auto kv_acc = TensorAccessor(kv_args, kv_addr, BF_TILE);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, 128u);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, 128u);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, 4u);
    const auto first_acc = TensorAccessor(first_args, first_addr, 2048u);
    const auto kvrow_acc = TensorAccessor(kvrow_args, kvrow_addr, 4u);
    const auto kvp_acc = TensorAccessor(kvp_args, kvp_addr, BF_TILE);
    const auto compp_acc = TensorAccessor(compp_args, compp_addr, BF_TILE);
    const auto wmask_acc = TensorAccessor(wmask_args, wmask_addr, BF_TILE);
    const auto cmask_acc = TensorAccessor(cmask_args, cmask_addr, BF_TILE);
    const auto kvrot_acc = TensorAccessor(kvrot_args, kvrot_addr, BF_TILE);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch layout inside cb_rscr (8192 B, 12288 B for split QK, offsets aligned to 64 B):
    //   [0..127]     word read scratch (128 B, handles arbitrary src % 64)
    //   [192..319]   cos_rm[pos] (128 B)
    //   [320..447]   sin_rm[pos] (128 B)
    //   [448..575]   mask row staging (128 B: face0 at +0, face1 at +64)
    //   [576..1599]  kv_rot compact (16 * 64 = 1024 B: tile tc face0 at +tc*64, face1 at +tc*64+32)
    //   [1600..3647] row0 read staging (16 * 128 = 2048 B)
    //   [1600..7743] up to three zero-padded tiles for kv_rot_out
    cb_reserve_back(cb_rscr, 1);
    const uint32_t scr = get_write_ptr(cb_rscr);
    const uint32_t word_scr = scr;
    const uint32_t cos_buf = scr + 192u;
    const uint32_t sin_buf = scr + 320u;
    const uint32_t mask_stage = scr + 448u;
    const uint32_t kv_rot_l1 = scr + 576u;
    const uint32_t row_stage = scr + 1600u;

    // 1. Read dynamic per-token position, window start, and current cache row.
    const uint32_t pos = ds_attn::read_word(pos_acc, 0u, 0u, word_scr, 4u);
#ifdef STRATA_LIVE_RATE
    // Drop only whole, causally invisible suffix blocks. Keep the index mask
    // and the final partial block. Every role must finish on the same block.
    const uint32_t filled = ((pos + 1u) / STRATA_LIVE_RATE + 31u) / 32u;
    const uint32_t TOTAL_TILES = W_TILES + (filled < C_TILES ? filled : C_TILES);
    cb_reserve_back(cb_count_c, 1);
    cb_reserve_back(cb_count_w, 1);
    const uint32_t cc = get_write_ptr(cb_count_c);
    const uint32_t cw = get_write_ptr(cb_count_w);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cc) = TOTAL_TILES;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cw) = TOTAL_TILES;
    strata::store_done(cw);
    cb_push_back(cb_count_c, 1);
    cb_push_back(cb_count_w, 1);
#endif
#ifdef DS_SPLIT_QK
    const uint32_t count = ds_attn::publish_work(pos, lane);
    if (!count) return;
#endif
    const uint32_t first_row = ds_attn::read_word(first_acc, 0u, 8u, word_scr, 16u);
    const int32_t kv_row = static_cast<int32_t>(ds_attn::read_word(kvrow_acc, 0u, 0u, word_scr, 4u));
    const uint32_t first_tr = first_row >> 5u;

#ifndef DS_SPLIT_QK
    // 2. Push all-ones tile to cb_one while reading cos/sin and zeroing RoPE/Q buffers.
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* one_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0u; i < BF_TILE / 4u; ++i) {
        one_p[i] = 0x3F803F80u;
    }
    strata::store_done(one_p + BF_TILE / 4u - 1u);
    cb_push_back(cb_one, 1);
#endif

    cb_reserve_back(cb_cos, RT);
    cb_reserve_back(cb_sin, RT);
    cb_reserve_back(cb_fwd_x, RT);
    cb_reserve_back(cb_fwd_j, RT);
    cb_reserve_back(cb_q, DT);

    const uint32_t cos_ptr = get_write_ptr(cb_cos);
    const uint32_t sin_ptr = get_write_ptr(cb_sin);
    const uint32_t fx_ptr = get_write_ptr(cb_fwd_x);
    const uint32_t fj_ptr = get_write_ptr(cb_fwd_j);
    const uint32_t q_ptr = get_write_ptr(cb_q);

    ds_attn::zero_l1(z, cos_ptr, RT * BF_TILE);
    ds_attn::zero_l1(z, sin_ptr, RT * BF_TILE);
    ds_attn::zero_l1(z, fx_ptr, RT * BF_TILE);
    ds_attn::zero_l1(z, fj_ptr, RT * BF_TILE);
    ds_attn::zero_l1(z, q_ptr, DT * BF_TILE);

    noc_async_read_page(pos, cos_acc, cos_buf);
    noc_async_read_page(pos, sin_acc, sin_buf);
#ifdef DS_SPLIT_QK
    // One lane per team substitutes this token. All four query rows share
    // the barrier with cos/sin and that lane's KV read. End offset 11840.
    const bool current = ((static_cast<uint32_t>(kv_row) >> 5u) - first_tr) % lanes == lane;
    const uint32_t queries = row_stage + DT * 128u;
    for (uint32_t j = 0; j < H_PER * DT; ++j) {
        const uint64_t qa = qb_acc.get_noc_addr(h0 * DT + j);
        noc_async_read(qa, queries + j * 128u, 32u);
        noc_async_read(qa + 512u, queries + j * 128u + 64u, 32u);
    }
#else
    constexpr bool current = true;
#endif
    if (current) {
        // Read current kv row (16 tiles, row 0 left/right halves at 64-byte aligned staging).
        for (uint32_t tc = 0u; tc < DT; ++tc) {
            const uint64_t ka = kv_acc.get_noc_addr(tc);
            noc_async_read(ka, row_stage + tc * 128u, 32u);
            noc_async_read(ka + 512u, row_stage + tc * 128u + 64u, 32u);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Fill cb_cos and cb_sin (rows 0..H_PER, both faces) from cos_buf / sin_buf.
    for (uint32_t r = 0u; r <= H_PER; ++r) {
        const uint32_t off = r * 32u;
        ds_attn::copy32(cos_ptr + off, cos_buf);
        ds_attn::copy32(cos_ptr + 512u + off, cos_buf + 32u);
        ds_attn::copy32(cos_ptr + BF_TILE + off, cos_buf + 64u);
        ds_attn::copy32(cos_ptr + BF_TILE + 512u + off, cos_buf + 96u);

        ds_attn::copy32(sin_ptr + off, sin_buf);
        ds_attn::copy32(sin_ptr + 512u + off, sin_buf + 32u);
        ds_attn::copy32(sin_ptr + BF_TILE + off, sin_buf + 64u);
        ds_attn::copy32(sin_ptr + BF_TILE + 512u + off, sin_buf + 96u);
    }
    strata::store_done(cos_ptr + BF_TILE + 512u + H_PER * 32u + 28u);
    strata::store_done(sin_ptr + BF_TILE + 512u + H_PER * 32u + 28u);
    cb_push_back(cb_cos, RT);
    cb_push_back(cb_sin, RT);

    if (current) {
        // Save unrotated kv tiles 0..13 into kv_rot_l1, and stage kv tiles 14..15 into row H_PER of cb_fwd_x/j.
        for (uint32_t tc = 0u; tc < ROPE_T0; ++tc) {
            ds_attn::copy32(kv_rot_l1 + tc * 64u, row_stage + tc * 128u);
            ds_attn::copy32(kv_rot_l1 + tc * 64u + 32u, row_stage + tc * 128u + 64u);
        }
        for (uint32_t k = 0u; k < RT; ++k) {
            const uint32_t tc = ROPE_T0 + k;
            const uint32_t off = H_PER * 32u;
            ds_attn::copy32(fx_ptr + k * BF_TILE + off, row_stage + tc * 128u);
            ds_attn::copy32(fx_ptr + k * BF_TILE + 512u + off, row_stage + tc * 128u + 64u);
            ds_attn::copy32_j64(fj_ptr + k * BF_TILE + off, row_stage + tc * 128u);
            ds_attn::copy32_j64(fj_ptr + k * BF_TILE + 512u + off, row_stage + tc * 128u + 64u);
        }
    }

    // 3. Read this core's H_PER heads from qb_flat -> cb_q[0..13] and cb_fwd_x/j[0..1].
    for (uint32_t r = 0u; r < H_PER; ++r) {
#ifdef DS_SPLIT_QK
        const uint32_t q_stage = queries + r * DT * 128u;
#else
        const uint32_t h = h0 + r;
        const uint32_t base_t = h * DT;
        for (uint32_t tc = 0u; tc < DT; ++tc) {
            const uint64_t qa = qb_acc.get_noc_addr(base_t + tc);
            noc_async_read(qa, row_stage + tc * 128u, 32u);
            noc_async_read(qa + 512u, row_stage + tc * 128u + 64u, 32u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t q_stage = row_stage;
#endif
        const uint32_t off = r * 32u;
        for (uint32_t tc = 0u; tc < ROPE_T0; ++tc) {
            ds_attn::copy32(q_ptr + tc * BF_TILE + off, q_stage + tc * 128u);
            ds_attn::copy32(q_ptr + tc * BF_TILE + 512u + off, q_stage + tc * 128u + 64u);
        }
        for (uint32_t k = 0u; k < RT; ++k) {
            const uint32_t tc = ROPE_T0 + k;
            ds_attn::copy32(fx_ptr + k * BF_TILE + off, q_stage + tc * 128u);
            ds_attn::copy32(fx_ptr + k * BF_TILE + 512u + off, q_stage + tc * 128u + 64u);
            ds_attn::copy32_j64(fj_ptr + k * BF_TILE + off, q_stage + tc * 128u);
            ds_attn::copy32_j64(fj_ptr + k * BF_TILE + 512u + off, q_stage + tc * 128u + 64u);
        }
    }
    strata::store_done(fx_ptr + BF_TILE + 512u + (H_PER - 1u) * 32u + 28u);
    strata::store_done(fj_ptr + BF_TILE + 512u + (H_PER - 1u) * 32u + 28u);
    cb_push_back(cb_fwd_x, RT);
    cb_push_back(cb_fwd_j, RT);

    // 4. Wait for TRISC forward RoPE output -> finish cb_q[14..15] and kv_rot_l1[14..15].
    cb_wait_front(cb_fwd_rope_out, RT);
    invalidate_l1_cache();
    const uint32_t fro_ptr = get_read_ptr(cb_fwd_rope_out);
    for (uint32_t k = 0u; k < RT; ++k) {
        const uint32_t tc = ROPE_T0 + k;
        const uint32_t src_t = fro_ptr + k * BF_TILE;
        const uint32_t dst_q = q_ptr + tc * BF_TILE;
        for (uint32_t r = 0u; r < H_PER; ++r) {
            const uint32_t off = r * 32u;
            ds_attn::copy32(dst_q + off, src_t + off);
            ds_attn::copy32(dst_q + 512u + off, src_t + 512u + off);
        }
        const uint32_t kv_off = H_PER * 32u;
        ds_attn::copy32(kv_rot_l1 + tc * 64u, src_t + kv_off);
        ds_attn::copy32(kv_rot_l1 + tc * 64u + 32u, src_t + 512u + kv_off);
    }
    cb_pop_front(cb_fwd_rope_out, RT);
    strata::store_done(q_ptr + (DT - 1u) * BF_TILE + 512u + (H_PER - 1u) * 32u + 28u);
    cb_push_back(cb_q, DT);

    // 5. Stream sliding-window KV blocks (0..W_TILES-1) and compressed KV blocks (W_TILES..TOTAL_TILES-1).
#ifdef DS_SPLIT_QK
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t b = lane + lanes * i;
#else
    for (uint32_t b = 0u; b < TOTAL_TILES; ++b) {
#endif
        cb_reserve_back(cb_kv, DT);
        cb_reserve_back(cb_mask, 1);
        const uint32_t kv_ptr = get_write_ptr(cb_kv);
        const uint32_t mask_ptr = get_write_ptr(cb_mask);

        if (b < W_TILES) {
            const uint32_t tr = first_tr + b;
            for (uint32_t tc = 0u; tc < DT; ++tc) {
                noc_async_read_page(tr * DT + tc, kvp_acc, kv_ptr + tc * BF_TILE);
            }
            const uint64_t ma = wmask_acc.get_noc_addr(b);
            noc_async_read(ma, mask_stage, 32u);
            noc_async_read(ma + 512u, mask_stage + 64u, 32u);
        } else {
            const uint32_t ctr = b - W_TILES;
            for (uint32_t tc = 0u; tc < DT; ++tc) {
                noc_async_read_page(ctr * DT + tc, compp_acc, kv_ptr + tc * BF_TILE);
            }
            const uint64_t ma = cmask_acc.get_noc_addr(ctr);
            noc_async_read(ma, mask_stage, 32u);
            noc_async_read(ma + 512u, mask_stage + 64u, 32u);
        }
#ifdef DS_SPLIT_QK
        if (i < 2u) {
#else
        if (b < 2u) {
#endif
            ds_attn::zero_l1(z, mask_ptr, BF_TILE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        // Substitute newly rotated kv_rot into the window tile row holding kv_row.
        if (b < W_TILES && kv_row >= 0 && static_cast<uint32_t>(kv_row >> 5u) == (first_tr + b)) {
            const uint32_t cur_r = static_cast<uint32_t>(kv_row) & 31u;
            const uint32_t ro = ds_attn::bf16_row_off(cur_r);
            for (uint32_t tc = 0u; tc < DT; ++tc) {
                const uint32_t dst_t = kv_ptr + tc * BF_TILE;
                ds_attn::copy32(dst_t + ro, kv_rot_l1 + tc * 64u);
                ds_attn::copy32(dst_t + ro + 512u, kv_rot_l1 + tc * 64u + 32u);
            }
            strata::store_done(kv_ptr + (DT - 1u) * BF_TILE + ro + 540u);
        }

#ifdef DS_SPLIT_QK
        if (h0 == 0) {
            for (uint32_t k = 0; k < DT; ++k)
                noc_async_write_page(b * DT + k, kvrot_acc, kv_ptr + k * BF_TILE);
            noc_async_write_barrier();
        }
#endif
        for (uint32_t r = 0u; r < H_PER; ++r) {
            const uint32_t off = r * 32u;
            ds_attn::copy32(mask_ptr + off, mask_stage);
            ds_attn::copy32(mask_ptr + 512u + off, mask_stage + 64u);
        }
        strata::store_done(mask_ptr + 512u + (H_PER - 1u) * 32u + 28u);
        cb_push_back(cb_kv, DT);
        cb_push_back(cb_mask, 1);
    }

#ifndef DS_SPLIT_QK
    // 6. Core 0 writes rotated kv_rot [1, 1, 1, 512] for the separate paged_update_cache write_row op.
    if (write_kv_rot != 0u) {
#ifdef STRATA_SINGLE_HEAD_IO
        constexpr uint32_t batch = 3u;
        ds_attn::zero_l1(z, row_stage, batch * BF_TILE);
        noc_async_read_barrier();
        for (uint32_t tc = 0u; tc < DT; ++tc) {
            const uint32_t dst = row_stage + (tc % batch) * BF_TILE;
            ds_attn::copy32(dst, kv_rot_l1 + tc * 64u);
            ds_attn::copy32(dst + 512u, kv_rot_l1 + tc * 64u + 32u);
            strata::store_done(dst + 540u);
            noc_async_write_page(tc, kvrot_acc, dst);
            if ((tc + 1u) % batch == 0u || tc + 1u == DT) {
                noc_async_write_barrier();
            }
        }
#else
        ds_attn::zero_l1(z, row_stage, BF_TILE);
        noc_async_read_barrier();
        for (uint32_t tc = 0u; tc < DT; ++tc) {
            ds_attn::copy32(row_stage, kv_rot_l1 + tc * 64u);
            ds_attn::copy32(row_stage + 512u, kv_rot_l1 + tc * 64u + 32u);
            strata::store_done(row_stage + 540u);
            noc_async_write_page(tc, kvrot_acc, row_stage);
            noc_async_write_barrier();
        }
#endif
    }
#endif
}

#elif defined(STRATA_DS_ATTN_COMPUTE)
#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#if defined(TRISC_MATH)
namespace ckernel::sfpu {

// Clamp exponent arguments below -85.0f to -85.0f so huge negative masks (-1e9..-3e9)
// never overflow integer range reduction in exp_tile.
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void ds_clamp_exp_arg() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        v_if(x < -85.0f) { x = -85.0f; }
        v_endif;
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

// Flush exp(-85.0f) (~1.22e-37f) and smaller to exact 0.0f so masked keys with extreme
// values (up to BF16 max ~3.39e38) contribute identically zero.
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void ds_zero_tiny_exp() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        v_if(x < 2.0e-37f) { x = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace ds_comp {

ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

ALWI void clamp_exp_arg_full(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ds_clamp_exp_arg, (DST_ACCUM_MODE, 8), idst, VectorMode::RC));
}

ALWI void zero_tiny_exp_full(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ds_zero_tiny_exp, (DST_ACCUM_MODE, 8), idst, VectorMode::RC));
}

}  // namespace ds_comp

void kernel_main() {
#if !defined(DS_SPLIT_QK) && !defined(DS_SPLIT_PV) && !defined(STRATA_LIVE_RATE)
    constexpr uint32_t TOTAL_TILES = get_compile_time_arg_val(0);
#endif
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(1);
#ifdef DS_SPLIT_PV
    compute_kernel_hw_startup(cb_kv, cb_one, cb_out);
    constexpr uint32_t width = 2;
#else
    compute_kernel_hw_startup(cb_fwd_x, cb_cos, cb_fwd_rope_out);
    constexpr uint32_t width = DT;
#endif
#if defined(DS_SPLIT_QK) || defined(DS_SPLIT_PV)
    cb_wait_front(cb_compute_count, 1);
    const uint32_t TOTAL_TILES = read_tile_value(cb_compute_count, 0, 0);
#ifdef DS_SPLIT_PV
    const uint32_t lane = read_tile_value(cb_compute_count, 0, 1);
#endif
    cb_pop_front(cb_compute_count, 1);
    if (!TOTAL_TILES) return;
#elif defined(STRATA_LIVE_RATE)
    cb_wait_front(cb_count_c, 1);
    const uint32_t TOTAL_TILES = read_tile_value(cb_count_c, 0, 0);
    cb_pop_front(cb_count_c, 1);
#endif
#ifndef DS_SPLIT_PV

    // 1. Forward trailing-64 interleaved RoPE: x * cos + (x @ J_64) * sin (tiles 14..15).
    cb_wait_front(cb_cos, RT);
    cb_wait_front(cb_sin, RT);
    cb_wait_front(cb_fwd_x, RT);
    cb_wait_front(cb_fwd_j, RT);
    cb_reserve_back(cb_fwd_rope_out, RT);
    pack_reconfig_data_format(cb_fwd_rope_out);
    for (uint32_t k = 0u; k < RT; ++k) {
        tile_regs_acquire();
        ds_comp::load(cb_fwd_x, k, 0);
        ds_comp::load(cb_cos, k, 1);
        ds_comp::load(cb_fwd_j, k, 2);
        ds_comp::load(cb_sin, k, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(2, 3, 2);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_fwd_rope_out);
        tile_regs_release();
    }
    cb_push_back(cb_fwd_rope_out, RT);
    cb_pop_front(cb_fwd_x, RT);
    cb_pop_front(cb_fwd_j, RT);

    // 2. Online FP32 softmax attention over TOTAL_TILES KV blocks (32 keys per block).
#ifndef DS_SPLIT_QK
    cb_wait_front(cb_one, 1);
#endif
    cb_wait_front(cb_q, DT);
#else
    cb_wait_front(cb_one, 1);
#endif

    uint32_t z_cur = cb_z_a;
    uint32_t z_nxt = cb_z_b;
    uint32_t acc_cur = cb_acc_a;
    uint32_t acc_nxt = cb_acc_b;

    for (uint32_t b = 0u; b < TOTAL_TILES; ++b) {
        cb_wait_front(cb_kv, width);
#ifndef DS_SPLIT_PV
        cb_wait_front(cb_mask, 1);

        // 2a. Transpose K_b (16 BF16 tiles) -> cb_kt.
        cb_reserve_back(cb_kt, DT);
        reconfig_data_format_srca(cb_kv);
        transpose_init(cb_kv);
        pack_reconfig_data_format(cb_kt);
        for (uint32_t g = 0u; g < DT; g += 4u) {
            tile_regs_acquire();
            for (uint32_t u = 0u; u < 4u; ++u) {
                transpose_tile(cb_kv, g + u, u);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t u = 0u; u < 4u; ++u) {
                pack_tile(u, cb_kt);
            }
            tile_regs_release();
        }
        cb_push_back(cb_kt, DT);

        // 2b. S_b = scale * (Q @ K_b^T) + mask_b in FP32 -> cb_scores_w (NCRISC) and cb_scores_c (TRISC).
        // Split into two locks (matmul+scale, then copy+add) to avoid copy_init after matmul_init in one Dst lock.
        cb_wait_front(cb_kt, DT);
        cb_reserve_back(cb_scores_c, 1);
        reconfig_data_format(cb_kt, cb_q);
        matmul_init(cb_q, cb_kt, 0);
        tile_regs_acquire();
        for (uint32_t tc = 0u; tc < DT; ++tc) {
            matmul_tiles(cb_q, cb_kt, tc, tc, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, SCALE_BITS);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scores_c);
        pack_tile(0, cb_scores_c);
        tile_regs_release();
        cb_push_back(cb_scores_c, 1);
        cb_pop_front(cb_kt, DT);

        cb_wait_front(cb_scores_c, 1);
        cb_reserve_back(cb_scores_w, 1);
#ifndef DS_SPLIT_QK
        cb_reserve_back(cb_scores_c, 1);
#endif
        tile_regs_acquire();
        ds_comp::load(cb_scores_c, 0, 0);
        ds_comp::load(cb_mask, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scores_w);
        pack_tile(0, cb_scores_w);
#ifndef DS_SPLIT_QK
        pack_tile(0, cb_scores_c);
#endif
        tile_regs_release();
        cb_pop_front(cb_scores_c, 1);
        cb_pop_front(cb_mask, 1);
        cb_push_back(cb_scores_w, 1);
#ifndef DS_SPLIT_QK
        cb_push_back(cb_scores_c, 1);
#endif
#endif
#ifndef DS_SPLIT_QK

        // 2c. E_b = exp(S_b - m_new) and rho = exp(m_old - m_new) in FP32.
        cb_wait_front(cb_scores_c, 1);
        cb_wait_front(cb_mnew, 1);
        cb_wait_front(cb_mdiff, 1);
        cb_reserve_back(cb_eb, 1);
        cb_reserve_back(cb_rho, 1);
        tile_regs_acquire();
        ds_comp::load(cb_scores_c, 0, 0);
        ds_comp::load(cb_mnew, 0, 1);
        ds_comp::load(cb_mdiff, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        ds_comp::clamp_exp_arg_full(0);
        ds_comp::clamp_exp_arg_full(2);
        exp_tile_init();
        exp_tile(0);
        exp_tile(2);
        binop_with_scalar_tile_init();
        ds_comp::zero_tiny_exp_full(0);
        ds_comp::zero_tiny_exp_full(2);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_eb);
        pack_tile(0, cb_eb);
        pack_tile(2, cb_rho);
        tile_regs_release();
        cb_push_back(cb_eb, 1);
        cb_push_back(cb_rho, 1);
        cb_pop_front(cb_scores_c, 1);
        cb_pop_front(cb_mnew, 1);
        cb_pop_front(cb_mdiff, 1);

        // 2d. Denominator update: Z_dst = rho * Z_cur + row_sum(E_b) (Z_init = 1.0 for sink).
        cb_wait_front(cb_eb, 1);
        cb_wait_front(cb_rho, 1);
        const uint32_t z_dst = (b + 1u == TOTAL_TILES) ? cb_z_out : z_nxt;
        if (b > 0u) {
            cb_wait_front(z_cur, 1);
        }
        cb_reserve_back(z_dst, 1);
        tile_regs_acquire();
        if (b == 0u) {
            ds_comp::load(cb_rho, 0, 0);
        } else {
            ds_comp::load(z_cur, 0, 0);
            ds_comp::load(cb_rho, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        reconfig_data_format(cb_one, cb_eb);
        matmul_init(cb_eb, cb_one, 0);
        matmul_tiles(cb_eb, cb_one, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(z_dst);
        pack_tile(0, z_dst);
        tile_regs_release();
        cb_push_back(z_dst, 1);
        if (b > 0u) {
            cb_pop_front(z_cur, 1);
        }

        // 2e. Value accumulator update: A_nxt = rho * A_cur + E_b @ V_b (16 FP32 tiles).
        if (b == 0u) {
            cb_reserve_back(acc_nxt, width);
            reconfig_data_format(cb_kv, cb_eb);
            matmul_init(cb_eb, cb_kv, 0);
            pack_reconfig_data_format(acc_nxt);
            for (uint32_t g = 0u; g < width; g += (width < 4 ? width : 4u)) {
                tile_regs_acquire();
                for (uint32_t u = 0u; u < (width < 4 ? width : 4u); ++u) {
                    matmul_tiles(cb_eb, cb_kv, 0, g + u, u);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t u = 0u; u < (width < 4 ? width : 4u); ++u) {
                    pack_tile(u, acc_nxt);
                }
                tile_regs_release();
            }
            cb_push_back(acc_nxt, width);
        } else {
            cb_wait_front(acc_cur, width);
            cb_reserve_back(acc_nxt, width);
            pack_reconfig_data_format(acc_nxt);
            for (uint32_t g = 0u; g < width; g += 2u) {
                tile_regs_acquire();
                ds_comp::load(acc_cur, g, 0);
                ds_comp::load(acc_cur, g + 1u, 1);
                ds_comp::load(cb_rho, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 2, 1);
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                reconfig_data_format(cb_kv, cb_eb);
                matmul_init(cb_eb, cb_kv, 0);
                matmul_tiles(cb_eb, cb_kv, 0, g, 0);
                matmul_tiles(cb_eb, cb_kv, 0, g + 1u, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, acc_nxt);
                pack_tile(1, acc_nxt);
                tile_regs_release();
            }
            cb_push_back(acc_nxt, width);
            cb_pop_front(acc_cur, width);
        }

        cb_pop_front(cb_eb, 1);
        cb_pop_front(cb_rho, 1);
        cb_pop_front(cb_kv, width);

        uint32_t tmp = z_cur;
        z_cur = z_nxt;
        z_nxt = tmp;
        tmp = acc_cur;
        acc_cur = acc_nxt;
        acc_nxt = tmp;
#else
        cb_pop_front(cb_kv, width);
#endif
    }

#ifndef DS_SPLIT_QK

    // 3. Final normalization: O = round_bf16(A * inv_Z) -> cb_out (16 BF16 tiles).
    cb_wait_front(acc_cur, width);
    cb_wait_front(cb_invz, 1);
    cb_reserve_back(cb_out, width);
    pack_reconfig_data_format(cb_out);
    for (uint32_t g = 0u; g < width; g += 2u) {
        tile_regs_acquire();
        ds_comp::load(acc_cur, g, 0);
        ds_comp::load(acc_cur, g + 1u, 1);
        ds_comp::load(cb_invz, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        tk::round_full(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, width);
    cb_pop_front(acc_cur, width);
    cb_pop_front(cb_invz, 1);
#ifndef DS_SPLIT_PV
    cb_pop_front(cb_q, DT);
#endif
    cb_pop_front(cb_one, 1);
#ifdef DS_SPLIT_PV
    if (lane != 7u) return;
    cb_wait_front(cb_cos, RT);
    cb_wait_front(cb_sin, RT);
#endif

    // 4. Inverse trailing-64 interleaved RoPE: o * cos - (o @ J_64) * sin (tiles 14..15).
    cb_wait_front(cb_inv_x, RT);
    cb_wait_front(cb_inv_j, RT);
    cb_reserve_back(cb_inv_rope_out, RT);
    pack_reconfig_data_format(cb_inv_rope_out);
    for (uint32_t k = 0u; k < RT; ++k) {
        tile_regs_acquire();
        ds_comp::load(cb_inv_x, k, 0);
        ds_comp::load(cb_cos, k, 1);
        ds_comp::load(cb_inv_j, k, 2);
        ds_comp::load(cb_sin, k, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(2, 3, 2);
        sub_binary_tile_init();
        sub_binary_tile(0, 2, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv_rope_out);
        tile_regs_release();
    }
    cb_push_back(cb_inv_rope_out, RT);
    cb_pop_front(cb_inv_x, RT);
    cb_pop_front(cb_inv_j, RT);
    cb_pop_front(cb_cos, RT);
    cb_pop_front(cb_sin, RT);
#else
    cb_pop_front(cb_q, DT);
    cb_pop_front(cb_cos, RT);
    cb_pop_front(cb_sin, RT);
#endif
}

#elif defined(STRATA_DS_ATTN_WRITER) && defined(DS_SPLIT_QK)

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const auto scores = TensorAccessor(args, get_arg_val<uint32_t>(0), FP32_TILE);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = ds_attn::writer_count();
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_scores_w, 1);
        noc_async_write_page(start + i * lanes, scores, get_read_ptr(cb_scores_w));
        noc_async_write_barrier();
        cb_pop_front(cb_scores_w, 1);
    }
}

#elif defined(STRATA_DS_ATTN_WRITER)

namespace {

FORCE_INLINE float u32_to_f32(uint32_t u) {
    union {
        float f;
        uint32_t u;
    } v;
    v.u = u;
    return v.f;
}

FORCE_INLINE uint32_t f32_to_u32(float x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    return v.u;
}

FORCE_INLINE int32_t f32_bits_to_ord(uint32_t u) {
    const int32_t mask = static_cast<int32_t>(u) >> 31;
    return static_cast<int32_t>(u ^ (static_cast<uint32_t>(mask) >> 1u));
}

}  // namespace

void kernel_main() {
    constexpr uint32_t H_PER = get_compile_time_arg_val(0);
#ifdef DS_SPLIT_PV
    const uint32_t TOTAL_TILES = ds_attn::writer_count();
#elif defined(STRATA_LIVE_RATE)
    cb_wait_front(cb_count_w, 1);
    const uint32_t TOTAL_TILES = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_count_w));
    cb_pop_front(cb_count_w, 1);
#else
    constexpr uint32_t TOTAL_TILES = get_compile_time_arg_val(1);
#endif
    constexpr auto sink_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();

    uint32_t a = 0u;
    const uint32_t sink_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h0 = get_arg_val<uint32_t>(a++);
    const uint32_t out_tile0 = get_arg_val<uint32_t>(a++);

#ifdef DS_SPLIT_PV
    constexpr auto scores_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto scores = TensorAccessor(scores_args, get_arg_val<uint32_t>(4), FP32_TILE);
    const uint32_t start = get_arg_val<uint32_t>(5);
    const uint32_t lane = get_arg_val<uint32_t>(6);
#endif
    const auto sink_acc = TensorAccessor(sink_args, sink_addr, BF_TILE);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF_TILE);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch inside cb_wscr (4096 B base, 16384 B with batched writes):
    //   [0..2047]    out_stage (1 zeroed BF16 tile for output page writes)
    //   [2048..2175] sink word read scratch (128 B)
    cb_reserve_back(cb_wscr, 1);
    const uint32_t wscr = get_write_ptr(cb_wscr);
#if defined(STRATA_LIVE_RATE) || defined(STRATA_SINGLE_HEAD_IO)
    // The sink read finishes before we clear and reuse its scratch.
    uint32_t out_stage = wscr;
#else
    const uint32_t out_stage = wscr;
#endif
    const uint32_t sink_scr = wscr + BF_TILE;

    // 1. Read per-head sink scalars from sinks_dev [1, H_loc, 1, 1] BF16 TILE (page h0 + r, offset 0).
    // Initialize running max m_old[r] = sink[h0 + r] (exact online softmax with sink).
    uint32_t m_old_bits[H_PER];
    for (uint32_t r = 0u; r < H_PER; ++r) {
        const uint32_t word = ds_attn::read_word(sink_acc, h0 + r, 0u, sink_scr, 4u);
        m_old_bits[r] = (word & 0xFFFFu) << 16u;
    }

    // 2. Per-block exact FP32 max update -> broadcast cb_mnew and cb_mdiff (m_old - m_new).
    for (uint32_t b = 0u; b < TOTAL_TILES; ++b) {
#ifdef DS_SPLIT_PV
        // Run ahead of compute by a block. Scores and both broadcasts have
        // two slots each, with exactly one producer and one consumer.
        cb_reserve_back(cb_scores_c, 1);
        const uint32_t score_ptr = get_write_ptr(cb_scores_c);
        noc_async_read_page(start + b, scores, score_ptr);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const tt_l1_ptr uint32_t* s_u = reinterpret_cast<const tt_l1_ptr uint32_t*>(score_ptr);
#else
        cb_wait_front(cb_scores_w, 1);
        invalidate_l1_cache();
        const tt_l1_ptr uint32_t* s_u = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_read_ptr(cb_scores_w));
#endif

        uint32_t m_new_bits[H_PER];
        uint32_t m_diff_bits[H_PER];
        for (uint32_t r = 0u; r < H_PER; ++r) {
            uint32_t best_u = m_old_bits[r];
            int32_t best_ord = f32_bits_to_ord(best_u);
            const tt_l1_ptr uint32_t* f0 = s_u + r * 16u;
            const tt_l1_ptr uint32_t* f1 = s_u + 256u + r * 16u;
#pragma GCC unroll 8
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t u0 = f0[c];
                const int32_t o0 = f32_bits_to_ord(u0);
                if (o0 > best_ord) {
                    best_ord = o0;
                    best_u = u0;
                }
                const uint32_t u1 = f1[c];
                const int32_t o1 = f32_bits_to_ord(u1);
                if (o1 > best_ord) {
                    best_ord = o1;
                    best_u = u1;
                }
            }
            m_new_bits[r] = best_u;
            if (best_u == m_old_bits[r]) {
                m_diff_bits[r] = 0u;
            } else {
                m_diff_bits[r] = f32_to_u32(u32_to_f32(m_old_bits[r]) - u32_to_f32(best_u));
            }
            m_old_bits[r] = best_u;
        }
#ifdef DS_SPLIT_PV
        cb_push_back(cb_scores_c, 1);
#else
        cb_pop_front(cb_scores_w, 1);
#endif

        cb_reserve_back(cb_mnew, 1);
        cb_reserve_back(cb_mdiff, 1);
        const uint32_t mn_ptr = get_write_ptr(cb_mnew);
        const uint32_t md_ptr = get_write_ptr(cb_mdiff);
#ifdef DS_SPLIT_PV
        if (b < 2u) {
#else
        if (b == 0u) {
#endif
            ds_attn::zero_l1(z, mn_ptr, FP32_TILE);
            ds_attn::zero_l1(z, md_ptr, FP32_TILE);
            noc_async_read_barrier();
        }
        volatile tt_l1_ptr uint32_t* mn_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mn_ptr);
        volatile tt_l1_ptr uint32_t* md_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(md_ptr);
        for (uint32_t r = 0u; r < H_PER; ++r) {
            const uint32_t mn = m_new_bits[r];
            const uint32_t md = m_diff_bits[r];
            volatile tt_l1_ptr uint32_t* mn0 = mn_u + r * 16u;
            volatile tt_l1_ptr uint32_t* mn1 = mn_u + 256u + r * 16u;
            volatile tt_l1_ptr uint32_t* md0 = md_u + r * 16u;
            volatile tt_l1_ptr uint32_t* md1 = md_u + 256u + r * 16u;
#pragma GCC unroll 8
            for (uint32_t c = 0u; c < 16u; ++c) {
                mn0[c] = mn;
                mn1[c] = mn;
                md0[c] = md;
                md1[c] = md;
            }
        }
        strata::store_done(mn_u + 256u + (H_PER - 1u) * 16u + 15u);
        strata::store_done(md_u + 256u + (H_PER - 1u) * 16u + 15u);
        cb_push_back(cb_mnew, 1);
        cb_push_back(cb_mdiff, 1);
    }

    // 3. Final reciprocal 1 / Z for H_PER heads -> broadcast cb_invz.
    cb_wait_front(cb_z_out, 1);
    invalidate_l1_cache();
    const tt_l1_ptr float* z_f = reinterpret_cast<const tt_l1_ptr float*>(get_read_ptr(cb_z_out));
    uint32_t invz_bits[H_PER];
    for (uint32_t r = 0u; r < H_PER; ++r) {
        invz_bits[r] = f32_to_u32(1.0f / z_f[r * 16u]);
    }
    cb_pop_front(cb_z_out, 1);

    cb_reserve_back(cb_invz, 1);
    const uint32_t iz_ptr = get_write_ptr(cb_invz);
    ds_attn::zero_l1(z, iz_ptr, FP32_TILE);
#ifdef DS_SPLIT_PV
    ds_attn::zero_l1(z, out_stage, H_PER * 2u * BF_TILE);
#elif defined(STRATA_LIVE_RATE) || defined(STRATA_SINGLE_HEAD_IO)
    ds_attn::zero_l1(z, out_stage, 8u * BF_TILE);
#else
    ds_attn::zero_l1(z, out_stage, BF_TILE);
#endif
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* iz_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iz_ptr);
    for (uint32_t r = 0u; r < H_PER; ++r) {
        const uint32_t iv = invz_bits[r];
        volatile tt_l1_ptr uint32_t* iz0 = iz_u + r * 16u;
        volatile tt_l1_ptr uint32_t* iz1 = iz_u + 256u + r * 16u;
#pragma GCC unroll 8
        for (uint32_t c = 0u; c < 16u; ++c) {
            iz0[c] = iv;
            iz1[c] = iv;
        }
    }
    strata::store_done(iz_u + 256u + (H_PER - 1u) * 16u + 15u);
    cb_push_back(cb_invz, 1);

#ifdef DS_SPLIT_PV
    // All stripes write two tiles per head. Only the last stripe needs
    // inverse rotation. Stage separately so all writes share one barrier.
    auto write_stripe = [&](uint32_t ptr) {
        for (uint32_t r = 0; r < H_PER; ++r) {
            for (uint32_t k = 0; k < 2; ++k) {
                const uint32_t src = ptr + k * BF_TILE + r * 32u;
                const uint32_t dst = out_stage + (r * 2 + k) * BF_TILE;
                ds_attn::copy32(dst, src);
                ds_attn::copy32(dst + 512u, src + 512u);
                strata::store_done(dst + 540u);
                noc_async_write_page(out_tile0 + r * DT + k, out_acc, dst);
            }
        }
        noc_async_write_barrier();
    };
    if (lane != 7u) {
        cb_wait_front(cb_out, 2);
        invalidate_l1_cache();
        write_stripe(get_read_ptr(cb_out));
        cb_pop_front(cb_out, 2);
        return;
    }
    constexpr uint32_t width = 2, rope_start = 0;
#else
    constexpr uint32_t width = DT, rope_start = ROPE_T0;
#endif

    // 4. Prepare inverse trailing-64 RoPE inputs from cb_out[14..15] -> cb_inv_x, cb_inv_j.
    cb_reserve_back(cb_inv_x, RT);
    cb_reserve_back(cb_inv_j, RT);
    const uint32_t ix_ptr = get_write_ptr(cb_inv_x);
    const uint32_t ij_ptr = get_write_ptr(cb_inv_j);
    ds_attn::zero_l1(z, ix_ptr, RT * BF_TILE);
    ds_attn::zero_l1(z, ij_ptr, RT * BF_TILE);
    noc_async_read_barrier();

    cb_wait_front(cb_out, width);
    invalidate_l1_cache();
    const uint32_t out_ptr = get_read_ptr(cb_out);

    for (uint32_t k = 0u; k < RT; ++k) {
        const uint32_t src_t = out_ptr + (rope_start + k) * BF_TILE;
        const uint32_t dx = ix_ptr + k * BF_TILE;
        const uint32_t dj = ij_ptr + k * BF_TILE;
        for (uint32_t r = 0u; r < H_PER; ++r) {
            const uint32_t off = r * 32u;
            ds_attn::copy32(dx + off, src_t + off);
            ds_attn::copy32(dx + 512u + off, src_t + 512u + off);
            ds_attn::copy32_j64(dj + off, src_t + off);
            ds_attn::copy32_j64(dj + 512u + off, src_t + 512u + off);
        }
    }
    strata::store_done(ix_ptr + BF_TILE + 512u + (H_PER - 1u) * 32u + 28u);
    strata::store_done(ij_ptr + BF_TILE + 512u + (H_PER - 1u) * 32u + 28u);
    cb_push_back(cb_inv_x, RT);
    cb_push_back(cb_inv_j, RT);

#ifdef DS_SPLIT_PV
    cb_pop_front(cb_out, width);
    cb_wait_front(cb_inv_rope_out, RT);
    invalidate_l1_cache();
    write_stripe(get_read_ptr(cb_inv_rope_out));
#else
    // 5. While TRISC runs inverse RoPE on tiles 14..15, write unrotated tiles 0..13 to wo_a group tensor.
    for (uint32_t r = 0u; r < H_PER; ++r) {
        const uint32_t off = r * 32u;
        const uint32_t head_base = out_tile0 + r * DT;
        for (uint32_t tc = 0u; tc < ROPE_T0; ++tc) {
            const uint32_t src_t = out_ptr + tc * BF_TILE;
            ds_attn::copy32(out_stage, src_t + off);
            ds_attn::copy32(out_stage + 512u, src_t + 512u + off);
            strata::store_done(out_stage + 540u);
            noc_async_write_page(head_base + tc, out_acc, out_stage);
#if defined(STRATA_LIVE_RATE) || defined(STRATA_SINGLE_HEAD_IO)
            out_stage += BF_TILE;
            if (out_stage == wscr + 8u * BF_TILE) {
                noc_async_write_barrier();
                out_stage = wscr;
            }
#else
            noc_async_write_barrier();
#endif
        }
    }
    cb_pop_front(cb_out, DT);

    // 6. Wait for inverse RoPE tiles 14..15 and write them to wo_a group tensor.
    cb_wait_front(cb_inv_rope_out, RT);
    invalidate_l1_cache();
    const uint32_t iro_ptr = get_read_ptr(cb_inv_rope_out);
    for (uint32_t r = 0u; r < H_PER; ++r) {
        const uint32_t off = r * 32u;
        const uint32_t head_base = out_tile0 + r * DT;
        for (uint32_t k = 0u; k < RT; ++k) {
            const uint32_t src_t = iro_ptr + k * BF_TILE;
            ds_attn::copy32(out_stage, src_t + off);
            ds_attn::copy32(out_stage + 512u, src_t + 512u + off);
            strata::store_done(out_stage + 540u);
            noc_async_write_page(head_base + ROPE_T0 + k, out_acc, out_stage);
#if defined(STRATA_LIVE_RATE) || defined(STRATA_SINGLE_HEAD_IO)
            out_stage += BF_TILE;
            if (out_stage == wscr + 8u * BF_TILE) {
                noc_async_write_barrier();
                out_stage = wscr;
            }
#else
            noc_async_write_barrier();
#endif
        }
    }
#if defined(STRATA_LIVE_RATE) || defined(STRATA_SINGLE_HEAD_IO)
    // DT is 16, so the last packet always closes a batch.
    static_assert(DT % 8u == 0u);
#endif
#endif
    cb_pop_front(cb_inv_rope_out, RT);
}
#endif
