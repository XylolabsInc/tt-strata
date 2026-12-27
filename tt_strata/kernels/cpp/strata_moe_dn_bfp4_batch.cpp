// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// strata_moe_dn_bfp4_batch.cpp: Batched 32-row BFP4_R down_proj kernel for Blackhole prefill.
//
// Reads the EXACT SAME .bh_ep4/.bh_ep2/.bh_ep1 BFP4_R down_proj DRAM weight layout as decode!
// Runs across all 80 cores (8 DRAM banks x 10 cores/bank), multiplying H_rot_bkt [n_buckets*32, I]
// by each bucket's expert down_proj weights -> Y_bkt [n_buckets*32, H] TILE_LAYOUT.

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t BFP4_TB = 576;

constexpr uint32_t cb_h = 0;
constexpr uint32_t cb_w4 = 2;
constexpr uint32_t cb_meta = 10;
constexpr uint32_t cb_scr = 11;
constexpr uint32_t cb_w4b = 13;
constexpr uint32_t cb_out = 16;

#if !defined(STRATA_BDN_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_BDN_META)
#include "strata_store_done.h"
#endif

namespace smdn_b {
inline void read_dram_chunked(uint32_t bank, uint32_t src_off, uint32_t dst_l1, uint32_t bytes, uint32_t vc) {
    constexpr uint32_t MAX_REQ = 16384u;
    uint32_t off = 0;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t len = (rem > MAX_REQ) ? MAX_REQ : rem;
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src_off + off), dst_l1 + off, len, noc_index, vc);
        off += len;
    }
}
}  // namespace smdn_b
#endif

// ============================================================================
// 1. Reader
// ============================================================================
#if defined(STRATA_BDN_READER)

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);     // 20 (Qwen3.8) or 24 (Ling32)
    constexpr uint32_t KW = get_compile_time_arg_val(1);     // 4 (divides both 20 and 24!)
    constexpr uint32_t MAX_NC = get_compile_time_arg_val(2); // max ncols per core (2)
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);  // 8
    constexpr auto h_args = TensorAccessorArgs<4>();
    constexpr auto meta_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto hdr_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t NCH = IT / KW;
    constexpr uint32_t CB_STEP = KW * MAX_NC;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t coff = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto meta_acc = TensorAccessor(meta_args, meta_addr, 64u);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = scr;
    const uint32_t desc_l1 = scr + 128u;
    const uint32_t dm_l1 = scr + 256u;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];

    cb_reserve_back(cb_meta, 1);
    volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
    mp[0] = n_buckets;
    mp[1] = ncols;
#if STRATA_CB_BDN_META
    strata::store_done(mp + 1u);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_meta, 1);

    if (n_buckets == 0u || ncols == 0u) return;

    const uint32_t slice_off_bytes = coff * IT * BFP4_TB;
    const uint32_t chunk_bytes = KW * ncols * BFP4_TB;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        noc_async_read(desc_acc.get_noc_addr(b), desc_l1, 128u);
        cb_reserve_back(cb_h, IT);
        const uint32_t h_ptr = get_write_ptr(cb_h);
        for (uint32_t t = 0; t < IT; ++t) {
            noc_async_read_page(b * IT + t, h_acc, h_ptr + t * BF_TILE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(cb_h, IT);

        const uint32_t e = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(desc_l1)[0];
        noc_async_read(meta_acc.get_noc_addr(e * BANKS + bank), dm_l1, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t w_off = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(dm_l1)[1];
        const uint32_t wbase = dn_addr + w_off + slice_off_bytes;

        for (uint32_t ch = 0; ch < NCH; ++ch) {
            const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
            cb_reserve_back(wcb, CB_STEP);
            const uint32_t dst = get_write_ptr(wcb);
            smdn_b::read_dram_chunked(bank, wbase + ch * chunk_bytes, dst, chunk_bytes, vc);
            noc_async_read_barrier();
            cb_push_back(wcb, CB_STEP);
        }
    }
}

// ============================================================================
// 2. Writer
// ============================================================================
#elif defined(STRATA_BDN_WRITER)

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr auto y_args = TensorAccessorArgs<1>();
    constexpr auto hdr_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gcol0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);

    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);

    constexpr uint32_t cb_wscr = 12;
    cb_reserve_back(cb_wscr, 1);
    const uint32_t hdr_l1 = get_write_ptr(cb_wscr);
    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    if (n_buckets == 0u || ncols == 0u) return;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        cb_wait_front(cb_out, ncols);
        const uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_write_page(b * HT + gcol0 + c, y_acc, rd + c * BF_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, ncols);
    }
}

// ============================================================================
// 3. Compute (Full 32-row BFP4_R down_proj matmul_block!)
// ============================================================================
#elif defined(STRATA_BDN_COMPUTE)

#include "strata_compat.h"

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_NC = get_compile_time_arg_val(2);
    constexpr uint32_t NCH = IT / KW;
    constexpr uint32_t CB_STEP = KW * MAX_NC;

    sm_ops::mm_init(cb_h, cb_w4, cb_out, MAX_NC, 1, IT);

    cb_wait_front(cb_meta, 1);
    const uint32_t n_buckets = read_tile_value(cb_meta, 0, 0);
    const uint32_t ncols = read_tile_value(cb_meta, 0, 1);
    sm_ops::pop(cb_meta, 1);

    if (n_buckets == 0u || ncols == 0u) return;

    reconfig_data_format(cb_w4, cb_h);
    pack_reconfig_data_format(cb_out);
    sm_ops::lofi_mm_init(cb_h, cb_w4, ncols, IT);

    for (uint32_t b = 0; b < n_buckets; ++b) {
        cb_wait_front(cb_h, IT);
        cb_reserve_back(cb_out, ncols);
        tile_regs_acquire();
        for (uint32_t ch = 0; ch < NCH; ++ch) {
            const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
            cb_wait_front(wcb, CB_STEP);
            for (uint32_t k = 0; k < KW; ++k) {
                sm_ops::lofi_mm(cb_h, wcb, ch * KW + k, k * ncols, ncols, IT);
            }
            sm_ops::pop(wcb, CB_STEP);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < ncols; ++c) {
            pack_tile(c, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, ncols);
        sm_ops::pop(cb_h, IT);
    }
}

#endif
