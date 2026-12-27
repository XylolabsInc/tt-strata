// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// bh_moe_scatter.cpp: Multicore direct TILE->TILE weighted FP32 scatter-add for batched Strata MoE prefill.
//
// Each core owns 1 (or 2) output column tiles ct in [0..HT-1] across all T tokens (ZERO atomics!).
// Reads Y_bkt [MAX_BUCKETS*32, H] directly in TILE_LAYOUT, multiplies each active bucket row by bkt_w,
// accumulates in FP32 in L1, and writes Y_out [t_pad, H] directly in TILE_LAYOUT (zero to_layout copies!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {

constexpr uint32_t BF_TILE = 2048u;

inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = static_cast<uint32_t>(b) << 16;
    return v.f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    const uint32_t u = v.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline uint32_t face_row_off(uint32_t r) {
    return (r >> 4) * 1024u + (r & 15u) * 32u;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_BUCKETS = get_compile_time_arg_val(1);
    constexpr auto yb_args = TensorAccessorArgs<2>();
    constexpr auto hdr_args = TensorAccessorArgs<yb_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();
    constexpr auto bw_args = TensorAccessorArgs<desc_args.next_compile_time_args_offset()>();
    constexpr auto yo_args = TensorAccessorArgs<bw_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t yb_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bw_addr = get_arg_val<uint32_t>(a++);
    const uint32_t yo_addr = get_arg_val<uint32_t>(a++);
    const uint32_t T = get_arg_val<uint32_t>(a++);
    const uint32_t t_pad = get_arg_val<uint32_t>(a++);
    const uint32_t ct0 = get_arg_val<uint32_t>(a++);
    const uint32_t ct_cnt = get_arg_val<uint32_t>(a++);

    const auto yb_acc = TensorAccessor(yb_args, yb_addr, BF_TILE);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);
    const auto bw_acc = TensorAccessor(bw_args, bw_addr, 64u);
    const auto yo_acc = TensorAccessor(yo_args, yo_addr, BF_TILE);

    // Scratch CB (64 * 4096 = 256 KiB):
    //   [0      .. 128)    hdr
    //   [128    .. 4224)   tile_buf[2] (2 * 2048 B)
    //   [4224   .. 8320)   out_buf[2]  (2 * 2048 B)
    //   [8320   .. 73856)  acc_f32     (<= 512 * 32 * 4 = 64 KiB)
    //   [73856  .. 172160) desc_all    (<= 768 * 128 = 96 KiB)
    //   [172160 .. 221312) bw_all      (<= 768 * 64  = 48 KiB)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 64);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = base;
    const uint32_t tbuf0 = base + 128u;
    const uint32_t obuf0 = base + 4224u;
    const uint32_t acc_l1 = base + 8320u;
    const uint32_t desc_l1 = base + 73856u;
    const uint32_t bw_l1 = base + 172160u;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    if (n_buckets > MAX_BUCKETS) n_buckets = MAX_BUCKETS;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        noc_async_read(desc_acc.get_noc_addr(b), desc_l1 + b * 128u, 128u);
        noc_async_read(bw_acc.get_noc_addr(b), bw_l1 + b * 64u, 64u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint16_t* desc_all = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(desc_l1);
    const volatile tt_l1_ptr uint16_t* bw_all = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(bw_l1);
    volatile tt_l1_ptr float* acc = reinterpret_cast<volatile tt_l1_ptr float*>(acc_l1);
    const uint32_t rt_cnt = t_pad >> 5;

    for (uint32_t ci = 0; ci < ct_cnt; ++ci) {
        const uint32_t ct = ct0 + ci;
        for (uint32_t i = 0; i < t_pad * 32u; ++i) acc[i] = 0.0f;

        if (n_buckets > 0u) {
            noc_async_read_page(0u * HT + ct, yb_acc, tbuf0);
        }
        for (uint32_t b = 0; b < n_buckets; ++b) {
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t cur_buf = tbuf0 + (b & 1u) * BF_TILE;
            if (b + 1u < n_buckets) {
                noc_async_read_page((b + 1u) * HT + ct, yb_acc, tbuf0 + ((b + 1u) & 1u) * BF_TILE);
            }
            const volatile tt_l1_ptr uint16_t* dp = desc_all + b * 64u;
            const volatile tt_l1_ptr uint16_t* wp = bw_all + b * 32u;
            const uint32_t m = dp[1];
            for (uint32_t r = 0; r < m; ++r) {
                const uint32_t tok = dp[32u + r];
                if (tok >= T) continue;
                const float w = bf16_to_f32(wp[r]);
                const uint32_t fo = face_row_off(r);
                const volatile tt_l1_ptr uint16_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cur_buf + fo);
                const volatile tt_l1_ptr uint16_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cur_buf + fo + 512u);
                volatile tt_l1_ptr float* dst = acc + tok * 32u;
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 16u; ++j) {
                    dst[j] += w * bf16_to_f32(s0[j]);
                    dst[16u + j] += w * bf16_to_f32(s1[j]);
                }
            }
        }

        // Pack acc[0..t_pad-1][0..31] directly into rt_cnt TILE_LAYOUT BF16 tiles and write to Y_out!
        for (uint32_t rt = 0; rt < rt_cnt; ++rt) {
            if (rt >= 2u) noc_async_write_barrier();
            const uint32_t ob = obuf0 + (rt & 1u) * BF_TILE;
            for (uint32_t r = 0; r < 32u; ++r) {
                const uint32_t tok = rt * 32u + r;
                const uint32_t fo = face_row_off(r);
                volatile tt_l1_ptr uint16_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob + fo);
                volatile tt_l1_ptr uint16_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob + fo + 512u);
                const volatile tt_l1_ptr float* src = acc + tok * 32u;
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 16u; ++j) {
                    d0[j] = f32_to_bf16_rne(src[j]);
                    d1[j] = f32_to_bf16_rne(src[16u + j]);
                }
            }
            strata::store_done(ob + BF_TILE - 4u);
            noc_async_write_page(rt * HT + ct, yo_acc, ob);
        }
        noc_async_write_barrier();
    }
}
