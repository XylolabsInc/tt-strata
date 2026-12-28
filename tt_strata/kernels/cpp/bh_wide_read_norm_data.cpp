// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#include "api/dataflow/dataflow_api.h"
#include "bh_wide_read_norm.h"
#include "strata_store_done.h"

using namespace wide_read_norm;

inline uint64_t worker_address(uint32_t xy, uint32_t offset) {
    return get_noc_addr(xy >> 16, xy & 0xffffu, offset);
}

inline void wait_ready(uint32_t sem_id, uint32_t count) {
    const uint32_t sem_addr = get_semaphore(sem_id);
    auto semaphore = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    noc_semaphore_wait(semaphore, count);
    noc_semaphore_set(semaphore, 0);
    strata::store_done(sem_addr);
    invalidate_l1_cache();
}

inline void zero_bytes(uint64_t zero, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(zero, dst + off, n);
    }
}

inline void zero_tile(uint32_t address) {
    zero_bytes(get_noc_addr(MEM_ZEROS_BASE), address, bf_tile);
}

inline void copy_row(uint32_t source, uint32_t dest) {
    const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(source);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
#pragma GCC unroll 8
    for (uint32_t q = 0; q < 8; ++q) {
        out[q] = in[q];
    }
}

#if defined(WIDE_RN_WORKER_READ)
template <typename Acc>
inline void issue_gamma_reads(const Acc& w_acc, uint32_t t0, uint32_t n_own, uint32_t gamma_staging) {
    for (uint32_t j = 0; j < n_own; ++j) {
        noc_async_read_page(t0 + j, w_acc, gamma_staging + j * 64u);
    }
}

void kernel_main() {
    constexpr uint32_t n_out = get_compile_time_arg_val(1);
    constexpr auto s_args = TensorAccessorArgs<2>();
    constexpr auto w0_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr uint32_t n_factors = num_streams * n_out;

    const uint32_t w0_addr = get_arg_val<uint32_t>(3);
    const uint32_t w1_addr = get_arg_val<uint32_t>(4);
    const uint32_t t0 = get_arg_val<uint32_t>(5);
    const uint32_t n_own = get_arg_val<uint32_t>(6);
    constexpr uint32_t fac_arg = 7;

    // 1. Read row 0 of owned stream tiles from DRAM. Even rows land directly at
    // 64B-aligned offsets in cb_s_in; odd rows stage in cb_scr at 64B offsets.
    cb_reserve_back(cb_s_in, num_streams);
    cb_reserve_back(cb_scr, 1);
    const uint32_t s_base = get_write_ptr(cb_s_in);
    const uint32_t lscr = get_write_ptr(cb_scr);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t tail_bytes = (16u - n_own) * row_bytes;
    for (uint32_t s = 0; s < num_streams; ++s) {
        const auto s_acc = TensorAccessor(s_args, get_arg_val<uint32_t>(s), bf_tile);
        const uint32_t dst = s_base + s * bf_tile;
        for (uint32_t j = 0; j < n_own; ++j) {
            const uint64_t src = s_acc.get_noc_addr(t0 + j);
            if ((j & 1u) == 0u) {
                noc_async_read(src, dst + j * row_bytes, row_bytes);
                noc_async_read(src + 512u, dst + 512u + j * row_bytes, row_bytes);
            } else {
                const uint32_t slot = lscr + (s * 4u + (j >> 1)) * 128u;
                noc_async_read(src, slot, row_bytes);
                noc_async_read(src + 512u, slot + 64u, row_bytes);
            }
        }
        // Zero unused rows and bottom faces (disjoint from valid rows 0..n_own-1).
        zero_bytes(zero, dst + n_own * row_bytes, tail_bytes);
        zero_bytes(zero, dst + 512u + n_own * row_bytes, tail_bytes);
        zero_bytes(zero, dst + 1024u, 1024u);
    }

    // 2. Fill scalar factor tiles while DRAM reads are in flight.
    cb_reserve_back(cb_fac, n_factors);
    const uint32_t fac_base = get_write_ptr(cb_fac);
    for (uint32_t i = 0; i < n_factors; ++i) {
        const uint32_t bits = get_arg_val<uint32_t>(fac_arg + i);
        auto* scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fac_base + i * bf_tile);
        scale[0] = bits | (bits << 16);
    }
    strata::store_done(fac_base + (n_factors - 1u) * bf_tile);
    cb_push_back(cb_fac, n_factors);

    // 3. Finish stream reads, copy odd rows into cb_s_in, and unblock compute.
    noc_async_read_barrier();
    if (n_own >= 2u) {
        invalidate_l1_cache();
        for (uint32_t s = 0; s < num_streams; ++s) {
            const uint32_t dst = s_base + s * bf_tile;
            for (uint32_t j = 1u; j < n_own; j += 2u) {
                const uint32_t slot = lscr + (s * 4u + (j >> 1)) * 128u;
                copy_row(slot, dst + j * row_bytes);
                copy_row(slot + 64u, dst + 512u + j * row_bytes);
            }
        }
        const uint32_t last_odd = (n_own - 2u) | 1u;
        strata::store_done(s_base + (num_streams - 1u) * bf_tile + 512u + last_odd * row_bytes + last_row_word_offset);
    }
    cb_push_back(cb_s_in, num_streams);

    // 4. Read and pack gamma weights while compute runs stream sums and RMS reduction.
    cb_reserve_back(cb_gamma, n_out);
    const uint32_t gamma_base = get_write_ptr(cb_gamma);
    const auto w0_acc = TensorAccessor(w0_args, w0_addr, 64u);
    issue_gamma_reads(w0_acc, t0, n_own, gamma_base + 1024u);
    if constexpr (n_out == 2u) {
        const auto w1_acc = TensorAccessor(w1_args, w1_addr, 64u);
        issue_gamma_reads(w1_acc, t0, n_own, gamma_base + bf_tile + 1024u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t b = 0; b < n_out; ++b) {
        const uint32_t gamma_tile = gamma_base + b * bf_tile;
        const uint32_t gamma_staging = gamma_tile + 1024u;
        for (uint32_t j = 0; j < n_own; ++j) {
            const uint32_t scale = gamma_staging + j * 64u;
            copy_row(scale, gamma_tile + j * row_bytes);
            copy_row(scale + row_bytes, gamma_tile + 512u + j * row_bytes);
        }
    }
    strata::store_done(gamma_base + (n_out - 1u) * bf_tile + 512u + (n_own - 1u) * row_bytes + last_row_word_offset);
    cb_push_back(cb_gamma, n_out);

    // 5. Wait for inv_rms from each RMS core and broadcast across active FP32 rows.
    const uint32_t ctrl_base = get_write_ptr(cb_control);
    const uint32_t filled_words = n_own * 16u;
    constexpr uint32_t face_words = 16u * 16u;
    for (uint32_t b = 0; b < n_out; ++b) {
        wait_ready(b == 0u ? inv0_ready : inv1_ready, 1u);
        cb_reserve_back(cb_inv, 1);
        const auto* inverse = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_base + inv_offset(b));
        const uint32_t inv_value = inverse[0];
        const uint32_t inv_addr = get_write_ptr(cb_inv);
        auto* inv_tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inv_addr);
        for (uint32_t w = 0; w < filled_words; ++w) {
            inv_tile[w] = inv_value;
            inv_tile[face_words + w] = inv_value;
        }
        strata::store_done(inv_addr + (face_words + filled_words - 1u) * sizeof(uint32_t));
        cb_push_back(cb_inv, 1);
    }
}
#elif defined(WIDE_RN_WORKER_WRITE)
template <typename Acc>
inline void unpack_write_branch(const Acc& out_acc, uint32_t normalized, uint32_t staging, uint32_t t0, uint32_t n_own) {
    for (uint32_t j = 0; j < n_own; j += staging_pages) {
        const uint32_t batch = (n_own - j < staging_pages) ? (n_own - j) : staging_pages;
        for (uint32_t page = 0; page < batch; ++page) {
            const uint32_t row = j + page;
            const uint32_t tile = staging + page * bf_tile;
            copy_row(normalized + row * row_bytes, tile);
            copy_row(normalized + 512u + row * row_bytes, tile + 512u);
            strata::store_done(tile + 512u + last_row_word_offset);
            noc_async_write_page(t0 + row, out_acc, tile);
        }
        noc_async_write_barrier();
    }
}

void kernel_main() {
    constexpr uint32_t n_out = get_compile_time_arg_val(1);
    constexpr auto out0_args = TensorAccessorArgs<2>();
    constexpr auto out1_args = TensorAccessorArgs<out0_args.next_compile_time_args_offset()>();

    const uint32_t out0_addr = get_arg_val<uint32_t>(0);
    const uint32_t out1_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t n_own = get_arg_val<uint32_t>(3);

    const uint32_t mail_base = get_write_ptr(cb_control) + control_bytes;
    const uint32_t dst_left = dense_left_offset(t0);
    const uint32_t dst_right = dense_right_offset(t0);
    const uint32_t send_bytes = n_own * row_bytes;

    // 1. Send each branch's weighted sum rows to its RMS reducer core.
    for (uint32_t b = 0; b < n_out; ++b) {
        cb_wait_front(cb_mix_send, 1);
        const uint32_t src = get_read_ptr(cb_mix_send);
        const uint32_t xy_rms = get_arg_val<uint32_t>(4u + b);
        noc_async_write(src, worker_address(xy_rms, mail_base + dst_left), send_bytes);
        noc_async_write(src + 512u, worker_address(xy_rms, mail_base + dst_right), send_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(worker_address(xy_rms, get_semaphore(b == 0u ? mix0_ready : mix1_ready)), 1);
        cb_pop_front(cb_mix_send, 1);
    }
    noc_async_atomic_barrier();

    // 2. Zero double-buffered staging tiles while RMS cores reduce.
    cb_reserve_back(cb_wscr, staging_pages);
    const uint32_t staging = get_write_ptr(cb_wscr);
    for (uint32_t page = 0; page < staging_pages; ++page) {
        zero_tile(staging + page * bf_tile);
    }
    noc_async_read_barrier();

    // 3. Unpack normalized rows into full tiles and write output pages.
    const auto out0 = TensorAccessor(out0_args, out0_addr, bf_tile);
    cb_wait_front(cb_norm_out, 1);
    invalidate_l1_cache();
    unpack_write_branch(out0, get_read_ptr(cb_norm_out), staging, t0, n_own);
    cb_pop_front(cb_norm_out, 1);

    if constexpr (n_out == 2u) {
        const auto out1 = TensorAccessor(out1_args, out1_addr, bf_tile);
        cb_wait_front(cb_norm_out, 1);
        invalidate_l1_cache();
        unpack_write_branch(out1, get_read_ptr(cb_norm_out), staging, t0, n_own);
        cb_pop_front(cb_norm_out, 1);
    }
}
#elif defined(WIDE_RN_RMS_READ)
void kernel_main() {
    constexpr uint32_t kt = get_compile_time_arg_val(0);
    constexpr uint32_t np = get_compile_time_arg_val(1);
    constexpr uint32_t parts = get_compile_time_arg_val(2);
    const uint32_t branch = get_arg_val<uint32_t>(0);

    cb_reserve_back(cb_one, 1);
    const uint32_t one_addr = get_write_ptr(cb_one);
    auto* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
    for (uint32_t i = 0; i < bf_tile / sizeof(uint32_t); ++i) {
        one[i] = 0x3f803f80u;
    }
    strata::store_done(one_addr + bf_tile - sizeof(uint32_t));
    cb_push_back(cb_one, 1);

    cb_reserve_back(cb_mail, np);
    constexpr uint32_t rem = kt & 31u;
    if constexpr (rem != 0u) {
        // Zero unused tail rows in the last dense tile (disjoint from worker writes).
        const uint32_t last = get_write_ptr(cb_mail) + (np - 1u) * bf_tile;
        const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
        if constexpr (rem < 16u) {
            const uint32_t top_bytes = (16u - rem) * row_bytes;
            zero_bytes(zero, last + rem * row_bytes, top_bytes);
            zero_bytes(zero, last + 512u + rem * row_bytes, top_bytes);
            zero_bytes(zero, last + 1024u, 1024u);
        } else if constexpr (rem == 16u) {
            zero_bytes(zero, last + 1024u, 1024u);
        } else {
            constexpr uint32_t fr = rem - 16u;
            const uint32_t bot_bytes = (16u - fr) * row_bytes;
            zero_bytes(zero, last + 1024u + fr * row_bytes, bot_bytes);
            zero_bytes(zero, last + 1536u + fr * row_bytes, bot_bytes);
        }
        noc_async_read_barrier();
    }
    wait_ready(branch == 0u ? mix0_ready : mix1_ready, parts);
    cb_push_back(cb_mail, np);
}
#elif defined(WIDE_RN_RMS_WRITE)
void kernel_main() {
    constexpr uint32_t parts = get_compile_time_arg_val(0);
    const uint32_t branch = get_arg_val<uint32_t>(0);

    cb_wait_front(cb_rms_inv, 1);
    invalidate_l1_cache();
    const uint32_t source = get_read_ptr(cb_rms_inv);
    const uint32_t dest = get_write_ptr(cb_control) + inv_offset(branch);
    for (uint32_t j = 0; j < parts; ++j) {
        noc_async_write(source, worker_address(get_arg_val<uint32_t>(1u + j), dest), row_bytes);
    }
    noc_async_write_barrier();
    const uint32_t sem_addr = get_semaphore(branch == 0u ? inv0_ready : inv1_ready);
    for (uint32_t j = 0; j < parts; ++j) {
        noc_semaphore_inc(worker_address(get_arg_val<uint32_t>(1u + j), sem_addr), 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(cb_rms_inv, 1);
}
#endif
