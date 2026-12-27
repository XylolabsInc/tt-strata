// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// bh_moe_bucket.cpp: 1-core BRISC 100% on-NPU local-expert bucketer for batched Strata MoE prefill.
//
// Reads replicated ids_rm [T, 32] u16, w_rm [T, 32] bf16, and chip-sharded gu_meta [E*BANKS, 64] u8.
// Detects local experts automatically via gu_meta[e*BANKS].codec != 255 (works for EP1, EP2, EP4!).
// Packs local (token, weight) pairs into <=32-token buckets per expert:
//   - bkt_hdr  [1, 32] u32          : hdr[0] = n_buckets, hdr[1] = T, hdr[2] = required capacity
//   - bkt_desc [MAX_BUCKETS, 64] u16: [0]=expert_id, [1]=m (1..32), [32..63]=tok[0..31] (0xFFFF pad)
//   - bkt_w    [MAX_BUCKETS, 32] u16: bf16 routing weights w[0..31] (0x0000 pad)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t BANKS = get_compile_time_arg_val(2);
    constexpr uint32_t MAX_BUCKETS = get_compile_time_arg_val(3);
    constexpr auto ids_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto hdr_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();
    constexpr auto bw_args = TensorAccessorArgs<desc_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bw_addr = get_arg_val<uint32_t>(a++);
    const uint32_t T = get_arg_val<uint32_t>(a++);

    const auto ids_acc = TensorAccessor(ids_args, ids_addr, 64u);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64u);
    const auto meta_acc = TensorAccessor(meta_args, meta_addr, 64u);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);
    const auto bw_acc = TensorAccessor(bw_args, bw_addr, 64u);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 68);
    const uint32_t base = get_write_ptr(cb_scr);
    // Layout inside 272 KiB scratch:
    //   [0      .. 32768)  ids_buf  (<= 512 * 64 B)
    //   [32768  .. 65536)  w_buf    (<= 512 * 64 B)
    //   [65536  .. 102400) meta_buf (<= 576 * 64 B)
    //   [102400 .. 200704) desc_out (<= 768 * 128 B)
    //   [200704 .. 249856) bw_out   (<= 768 * 64 B)
    //   [249856 .. 249984) hdr_out  (128 B)
    const uint32_t ids_l1 = base;
    const uint32_t w_l1 = base + 32768u;
    const uint32_t meta_l1 = base + 65536u;
    const uint32_t desc_l1 = base + 102400u;
    const uint32_t bw_l1 = base + 200704u;
    const uint32_t hdr_l1 = base + 249856u;

    // 1) Read bank-0 meta for every expert e in 0..E-1 + all T rows of ids & w in one pipelined burst.
    for (uint32_t e = 0; e < E; ++e) {
        noc_async_read(meta_acc.get_noc_addr(e * BANKS), meta_l1 + e * 64u, 64u);
    }
    for (uint32_t t = 0; t < T; ++t) {
        noc_async_read(ids_acc.get_noc_addr(t), ids_l1 + t * 64u, 64u);
        noc_async_read(w_acc.get_noc_addr(t), w_l1 + t * 64u, 64u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Store per-expert working tables in scratch CB (bytes 250112..254144 < 68*4096)
    // instead of BRISC local stack (8 KiB shared with FW globals).
    tt_l1_ptr uint8_t* is_local = reinterpret_cast<tt_l1_ptr uint8_t*>(base + 250112u);
    tt_l1_ptr uint16_t* cnt = reinterpret_cast<tt_l1_ptr uint16_t*>(base + 250688u);
    tt_l1_ptr uint16_t* bbase = reinterpret_cast<tt_l1_ptr uint16_t*>(base + 251840u);
    tt_l1_ptr uint16_t* filled = reinterpret_cast<tt_l1_ptr uint16_t*>(base + 252992u);

    for (uint32_t e = 0; e < E; ++e) {
        const volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + e * 64u);
        is_local[e] = (mp[0] != 255u) ? 1u : 0u;
        cnt[e] = 0u;
        bbase[e] = 0u;
        filled[e] = 0u;
    }

    const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
    const volatile tt_l1_ptr uint16_t* w16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(w_l1);

    // 2) Pass 1: count assignments per local expert.
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t row = t * 32u;
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = ids16[row + s];
            if (e < E && is_local[e]) {
                cnt[e] += 1u;
            }
        }
    }

    // 3) Assign contiguous 32-token buckets per active local expert.
    uint32_t n_b = 0u;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c = cnt[e];
        if (c > 0u) {
            const uint32_t nb_e = (c + 31u) >> 5;
            bbase[e] = static_cast<uint16_t>(n_b);
            n_b += nb_e;
        }
    }
    const uint32_t required = n_b;
    if (required > MAX_BUCKETS) {
        n_b = 0u;
    }

    // 4) Zero/init active bucket descriptors and weights.
    volatile tt_l1_ptr uint16_t* d_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(desc_l1);
    volatile tt_l1_ptr uint16_t* b_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bw_l1);
    for (uint32_t b = 0; b < n_b; ++b) {
        volatile tt_l1_ptr uint16_t* dp = d_out + b * 64u;
        volatile tt_l1_ptr uint16_t* wp = b_out + b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) {
            dp[j] = 0u;
            dp[32u + j] = 0xFFFFu;
            wp[j] = 0u;
        }
    }

    // 5) Pass 2: scatter (tok, weight) into local expert buckets.
    for (uint32_t t = 0; n_b != 0u && t < T; ++t) {
        const uint32_t row = t * 32u;
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = ids16[row + s];
            if (e < E && is_local[e]) {
                const uint32_t pos = filled[e]++;
                const uint32_t b = static_cast<uint32_t>(bbase[e]) + (pos >> 5);
                const uint32_t r = pos & 31u;
                volatile tt_l1_ptr uint16_t* dp = d_out + b * 64u;
                dp[0] = static_cast<uint16_t>(e);
                dp[1] = static_cast<uint16_t>(r + 1u);
                dp[32u + r] = static_cast<uint16_t>(t);
                b_out[b * 32u + r] = w16[row + s];
            }
        }
    }

    volatile tt_l1_ptr uint32_t* hp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1);
    for (uint32_t j = 0; j < 32u; ++j) hp[j] = 0u;
    hp[0] = n_b;
    hp[1] = T;
    hp[2] = required;
    strata::store_done(hp + 2u);

    // 6) Write header + active buckets to DRAM.
    noc_async_write(hdr_l1, hdr_acc.get_noc_addr(0), 128u);
    for (uint32_t b = 0; b < n_b; ++b) {
        noc_async_write(desc_l1 + b * 128u, desc_acc.get_noc_addr(b), 128u);
        noc_async_write(bw_l1 + b * 64u, bw_acc.get_noc_addr(b), 64u);
    }
    noc_async_write_barrier();
}
