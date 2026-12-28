// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Ring-indexed writer for traced R-row GDN verify with rollback (R in 1..4).
// Feeds the unchanged gdn_fast_reader.cpp and gdn_verify_compute.cpp kernels through
// the exact same CBs and semaphores as gdn_fast_writer.cpp.
//
// Instead of fixed state/conv buffers, the writer reads active_slot from a 64-byte
// device uint32 control buffer (ctrl[0] in 0..RING_SLOTS-1, where RING_SLOTS = R + 1):
// - Reads initial recurrent state from s_ring[active_slot] and (GDN_FOLD) initial conv
//   state from cs_ring[active_slot].
// - Writes post-row r (0 <= r < R) recurrent state to s_ring[(active_slot + 1 + r) % RING_SLOTS]
//   and (GDN_FOLD) post-row r conv state to cs_ring[(active_slot + 1 + r) % RING_SLOTS].
// - Never overwrites active_slot, so every acceptance count (0..R rows) stays intact.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "strata_store_done.h"

namespace {

constexpr uint32_t cb_v = 2, cb_oasm = 4, cb_S0 = 6, cb_q = 8, cb_k = 9, cb_Sout = 15, cb_out = 16, cb_rbuf = 26;
constexpr uint32_t cb_orow = 31;
constexpr uint32_t SPAN = 320;
constexpr uint32_t MAX_RING_SLOTS = 5;  // R <= 4 => R + 1 <= 5

inline uint32_t at(uint32_t r, uint32_t c) { return (r & 16) * 32 + (c & 16) * 16 + (r & 15) * 16 + (c & 15); }

FORCE_INLINE void move_row(uint32_t src, uint32_t rs, uint32_t dst, uint32_t rd, uint32_t e) {
    noc_async_read(get_noc_addr(src + at(rs, 0) * e), dst + at(rd, 0) * e, 16 * e);
    noc_async_read(get_noc_addr(src + at(rs, 16) * e), dst + at(rd, 16) * e, 16 * e);
}

void zero(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

void poison_rows(uint32_t addr, uint32_t n, uint32_t r0, uint32_t e) {
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t r = r0; r < 32; r++) {
            for (uint32_t c = 0; c < 32; c++) {
                if (e == 2) {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr + t * 1024 * e)[at(r, c)] = 0x7fc0u;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + t * 1024 * e)[at(r, c)] = 0x7fc00000u;
                }
            }
        }
    }
    if (n > 0u && r0 < 32u) {
        strata::store_done(addr + (n - 1u) * 1024u * e + ((at(31u, 31u) * e) & ~3u));
    }
    asm volatile("fence" ::: "memory");
}

}  // namespace

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Vt = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr uint32_t POISON = get_compile_time_arg_val(3);
    constexpr uint32_t EX = get_compile_time_arg_val(4);
    constexpr uint32_t EO = get_compile_time_arg_val(5);
    constexpr uint32_t RING = get_compile_time_arg_val(6);        // L1 cb_S0 head prefetch depth
    constexpr uint32_t RING_SLOTS = get_compile_time_arg_val(7);  // DRAM rollback ring slots (= R + 1)
    static_assert(R >= 1 && R <= 4, "bh_gdn_ring_writer: R must be in 1..4");
    static_assert(RING_SLOTS == R + 1 && RING_SLOTS <= MAX_RING_SLOTS, "bh_gdn_ring_writer: RING_SLOTS must be R + 1");

    constexpr auto o_args = TensorAccessorArgs<8>();
    constexpr auto s_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto ctrl_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
#ifdef GDN_FOLD
    constexpr auto cs_args = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();
#endif

    uint32_t i = 0;
    const uint32_t h0 = get_arg_val<uint32_t>(i++);
    const uint32_t nh = get_arg_val<uint32_t>(i++);
    const uint32_t HV = get_arg_val<uint32_t>(i++);
    const uint32_t o_addr = get_arg_val<uint32_t>(i++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(i++);
    const uint32_t gnorm = get_arg_val<uint32_t>(i++);
    const uint32_t align = get_arg_val<uint32_t>(i++);
    const uint32_t o_stage = get_arg_val<uint32_t>(i++);
    const uint32_t o_ctrl = get_arg_val<uint32_t>(i++);

    uint32_t s_addrs[MAX_RING_SLOTS];
    for (uint32_t k = 0; k < RING_SLOTS; k++) {
        s_addrs[k] = get_arg_val<uint32_t>(i++);
    }
#ifdef GDN_FOLD
    const uint32_t H = get_arg_val<uint32_t>(i++);
    const uint32_t q_col = get_arg_val<uint32_t>(i++);
    const uint32_t k_col = get_arg_val<uint32_t>(i++);
    const uint32_t v_col = get_arg_val<uint32_t>(i++);
    const uint32_t f_x0 = get_arg_val<uint32_t>(i++);
    const uint32_t f_ct = get_arg_val<uint32_t>(i++);
    const uint32_t o_cs = get_arg_val<uint32_t>(i++);
    const uint32_t o_x = get_arg_val<uint32_t>(i++);
    const uint32_t o_cs_out = get_arg_val<uint32_t>(i++);
    uint32_t cs_addrs[MAX_RING_SLOTS];
    for (uint32_t k = 0; k < RING_SLOTS; k++) {
        cs_addrs[k] = get_arg_val<uint32_t>(i++);
    }
#endif

    constexpr uint32_t kv = Kt * Vt;
    const uint32_t ts = get_tile_size(cb_S0), to = get_tile_size(cb_out), tf = get_tile_size(cb_orow);
    const uint32_t tq = get_tile_size(cb_q), tx = get_tile_size(cb_v);
    const uint32_t rb = (get_write_ptr(cb_rbuf) + align - 1u) & ~(align - 1u);
    const uint32_t stage = rb + o_stage;
    const uint32_t ctrl_l1 = rb + o_ctrl;
    const auto o_acc = TensorAccessor(o_args, o_addr, to);
    const auto ctrl_acc = TensorAccessor(ctrl_args, ctrl_addr, 64u);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

    // ---- 0. Zero item slots and output staging while reading active_slot from ctrl ----
    zero(get_write_ptr(cb_q), Kt * tq);
    zero(get_write_ptr(cb_k), Kt * tq);
    zero(get_write_ptr(cb_v), Vt * tx);
    zero(stage, Vt * to);
    noc_async_read(ctrl_acc.get_noc_addr(0), ctrl_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t active = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];
    ASSERT(active < RING_SLOTS);
    const uint32_t base_slot = (active < RING_SLOTS) ? active : 0u;
    const auto s_acc = TensorAccessor(s_args, s_addrs[base_slot], ts);

    // ---- 1. (FOLD) Read active conv state spans; then signal sem0 to reader ----
#ifdef GDN_FOLD
    const uint32_t G = HV / H, f_nk = (nh >= G) ? (nh / G) : 1u, f_nc = f_nk * 2u * Kt + nh * Vt;
    const bool write_qk = (nh >= G) || (((h0 % HV) % G) == 0u);
    constexpr uint32_t sx = SPAN * 2u;  // conv tensors are bf16
    auto page_of = [&](uint32_t c) -> uint32_t {
        uint32_t b, col;
        if (c < f_nk * 2u * Kt) {
            const uint32_t bh = h0 + (c / (2u * Kt)) * G, t = c % (2u * Kt), hk = (bh % HV) / G;
            b = bh / HV;
            col = (t < Kt) ? (q_col + hk * Kt + t) : (k_col + hk * Kt + t - Kt);
        } else {
            const uint32_t e = c - f_nk * 2u * Kt, bh = h0 + e / Vt;
            b = bh / HV;
            col = v_col + (bh % HV) * Vt + e % Vt;
        }
        return b * f_ct + col - f_x0;
    };
    const auto cs_in_acc = TensorAccessor(cs_args, cs_addrs[base_slot], 2048u);
    for (uint32_t c = 0; c < f_nc; c++) {
        noc_async_read(cs_in_acc.get_noc_addr(page_of(c)), rb + o_cs + c * sx, sx);
    }
    noc_async_read_barrier();
#endif
    if constexpr (POISON == 2) {
        poison_rows(get_write_ptr(cb_q), Kt, 1, tq / 1024u);
        poison_rows(get_write_ptr(cb_k), Kt, 1, tq / 1024u);
        poison_rows(get_write_ptr(cb_v), Vt, 1, tx / 1024u);
    }
    noc_semaphore_set(sem0, 1);

    // Overlap active recurrent state reads into cb_S0 while reader fetches inputs on NOC_0.
    uint32_t next = 0;
    auto read_head = [&]() {
        cb_reserve_back(cb_S0, kv);
        const uint32_t w = get_write_ptr(cb_S0);
        for (uint32_t t = 0; t < kv; t++) {
            noc_async_read_page((h0 + next) * kv + t, s_acc, w + t * ts);
        }
        noc_async_read_barrier();
        cb_push_back(cb_S0, kv);
        next++;
    };
    auto top_up = [&](uint32_t cur) {
        while (next < nh && next < cur + RING && cb_pages_reservable_at_back(cb_S0, kv)) {
            read_head();
        }
    };
    top_up(0);

    // ---- 2. Wait for reader DRAM reads (sem1); write all R post-row conv states to ring ----
    noc_semaphore_wait(sem1, 1);
    noc_semaphore_set(sem1, 0);
    invalidate_l1_cache();
#ifdef GDN_FOLD
    for (uint32_t row = 0; row < R; row++) {
        uint32_t dst_slot = base_slot + 1u + row;
        if (dst_slot >= RING_SLOTS) {
            dst_slot -= RING_SLOTS;
        }
        const auto cs_out_acc = TensorAccessor(cs_args, cs_addrs[dst_slot], 2048u);
        for (uint32_t c = 0; c < f_nc; c++) {
            if (!write_qk && c < f_nk * 2u * Kt) {
                continue;
            }
            // Post-row `row` conv state = window rows (row + 1) .. (row + 3).
            // Never mutate rb + o_cs; stage into rb + o_cs_out instead.
            const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rb + o_cs + c * sx);
            const volatile tt_l1_ptr uint32_t* x = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rb + o_x + c * sx);
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb + o_cs_out + c * sx);
            for (uint32_t r_out = 0; r_out < 3u; r_out++) {
                const uint32_t w = (row + 1u) + r_out;
                const volatile tt_l1_ptr uint32_t* from = (w < 3u) ? s : x;
                const uint32_t fr = (w < 3u) ? w : (w - 3u);
                for (uint32_t k = 0; k < 8u; k++) {
                    d[at(r_out, 0) / 2u + k] = from[at(fr, 0) / 2u + k];
                    d[at(r_out, 16) / 2u + k] = from[at(fr, 16) / 2u + k];
                }
            }
            strata::store_done(d + at(2, 16) / 2u + 7u);
            const uint32_t page = page_of(c);
            noc_async_write(rb + o_cs_out + c * sx, cs_out_acc.get_noc_addr(page, 0), 3u * 32u);
            noc_async_write(rb + o_cs_out + c * sx + 512u, cs_out_acc.get_noc_addr(page, 512u), 3u * 32u);
        }
        noc_async_writes_flushed();
    }
#endif

    // ---- 3. Per item: write post-row r recurrent state to ring and assemble outputs ----
    uint32_t wa = 0;
    if (gnorm) {
        cb_reserve_back(cb_oasm, Vt);
        wa = get_write_ptr(cb_oasm);
        if constexpr (POISON != 0) {
            poison_rows(wa, Vt, nh * R, 4);
        }
    }
    for (uint32_t j = 0; j < nh * R; j++) {
        const uint32_t hl = j / R, r = j % R, bh = h0 + hl;
        if (r == 0) {
            while (next <= hl) {
                read_head();
            }
        }
        top_up(hl);
        uint32_t dst_slot = base_slot + 1u + r;
        if (dst_slot >= RING_SLOTS) {
            dst_slot -= RING_SLOTS;
        }
        const uint32_t dst = s_addrs[dst_slot];
        cb_wait_front(cb_Sout, kv);
        const auto d_acc = TensorAccessor(s_args, dst, ts);
        const uint32_t rd = get_read_ptr(cb_Sout);
        for (uint32_t t = 0; t < kv; t++) {
            noc_async_write_page(bh * kv + t, d_acc, rd + t * ts);
        }
        if (gnorm) {
            cb_wait_front(cb_orow, Vt);
            const uint32_t ro = get_read_ptr(cb_orow);
            for (uint32_t t = 0; t < Vt; t++) {
                move_row(ro + t * tf, 0, wa + t * tf, j, 4);
            }
            noc_async_read_barrier();
            cb_pop_front(cb_orow, Vt);
        } else {
            cb_wait_front(cb_out, Vt);
            const uint32_t ro = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < Vt; t++) {
                move_row(ro + t * to, 0, stage + t * to, r, EO);
            }
            noc_async_read_barrier();
            cb_pop_front(cb_out, Vt);
            if (r + 1u == R) {
                const uint32_t b = bh / HV, hv = bh % HV;
                for (uint32_t t = 0; t < Vt; t++) {
                    noc_async_write_page(b * HV * Vt + hv * Vt + t, o_acc, stage + t * to);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_Sout, kv);
    }
    if (gnorm) {
        cb_push_back(cb_oasm, Vt);
        cb_wait_front(cb_out, Vt);
        const uint32_t ro = get_read_ptr(cb_out);
        for (uint32_t hl = 0; hl < nh; hl++) {
            const uint32_t bh = h0 + hl, b = bh / HV, hv = bh % HV;
            for (uint32_t r = 0; r < R; r++) {
                for (uint32_t t = 0; t < Vt; t++) {
                    move_row(ro + t * to, hl * R + r, stage + t * to, r, EO);
                }
            }
            noc_async_read_barrier();
            for (uint32_t t = 0; t < Vt; t++) {
                noc_async_write_page(b * HV * Vt + hv * Vt + t, o_acc, stage + t * to);
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, Vt);
    }
    noc_async_write_barrier();
    noc_async_read_barrier();
    noc_async_atomic_barrier();
}
