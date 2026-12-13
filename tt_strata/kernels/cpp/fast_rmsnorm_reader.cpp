// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Reader of dense_reader/fast_rmsnorm.py: single-row decode RMSNorm over [1, 1, 1, K] BF16/FP32 TILE.
// Splits KT row-0 reads across BRISC (0..KT0-1, NOC0) and NCRISC (KT0..KT-1, NOC1) with zero
// non-pow2 bank modulo divisions. Uses direct-to-CB NOC reads whenever source alignment allows
// (L1 inputs or FP32 64B rows), avoiding intermediate scratch copies.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace frms {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <uint32_t TILE_BYTES, uint32_t FACE_BYTES, uint32_t ROW_BYTES>
FORCE_INLINE void zero_tail_rows(uint64_t z, uint32_t base, uint32_t valid_rows, uint32_t n_tiles) {
    const uint32_t rem = valid_rows & 31u;
    if (rem == 0) {
        return;
    }
    const uint32_t tb = base + (n_tiles - 1u) * TILE_BYTES;
    if (rem < 16u) {
        const uint32_t top_bytes = (16u - rem) * ROW_BYTES;
        zero_bytes(z, tb + rem * ROW_BYTES, top_bytes);
        zero_bytes(z, tb + FACE_BYTES + rem * ROW_BYTES, top_bytes);
        zero_bytes(z, tb + 2u * FACE_BYTES, 2u * FACE_BYTES);
    } else {
        const uint32_t fr = rem - 16u;
        const uint32_t bot_bytes = (16u - fr) * ROW_BYTES;
        zero_bytes(z, tb + 2u * FACE_BYTES + fr * ROW_BYTES, bot_bytes);
        zero_bytes(z, tb + 3u * FACE_BYTES + fr * ROW_BYTES, bot_bytes);
    }
}

template <bool X_DRAM, bool X_FP32>
inline uint64_t next_x_addr(uint32_t x_addr, uint32_t& bank, uint32_t& boff) {
    constexpr uint32_t X_TILE = X_FP32 ? FP32_TILE : BF_TILE;
    const uint64_t a = get_noc_addr_from_bank_id<X_DRAM>(bank, x_addr + boff);
    if constexpr (X_DRAM) {
        if (++bank == NUM_DRAM_BANKS) {
            bank = 0;
            boff += X_TILE;
        }
    } else {
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += X_TILE;
        }
    }
    return a;
}

}  // namespace frms

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KT0 = get_compile_time_arg_val(1);
    constexpr uint32_t NP0 = get_compile_time_arg_val(2);
    constexpr bool HAS_W = get_compile_time_arg_val(3) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(4) != 0;
    constexpr bool RES_FP32 = get_compile_time_arg_val(5) != 0;
    constexpr bool X_DRAM = get_compile_time_arg_val(6) != 0;
    constexpr bool ONE_READ = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t NOUT = get_compile_time_arg_val(8);
    constexpr bool X_FP32 = get_compile_time_arg_val(9) != 0;
    constexpr bool RES_DRAM = get_compile_time_arg_val(10) != 0;
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_pack0 = 0, cb_xown = 1, cb_w = 2, cb_scr = 3, cb_one = 4, cb_res = 8;
    constexpr bool X_DIRECT = (!ONE_READ) && (!X_DRAM || X_FP32);
    constexpr bool RES_DIRECT = (!RES_DRAM || RES_FP32);
    constexpr uint32_t STRIDE = X_FP32 ? (ONE_READ ? 1152u : 128u) : (ONE_READ ? 576u : 128u);
    constexpr uint32_t R_OFF = X_FP32 ? (ONE_READ ? 1024u : 64u) : (ONE_READ ? 512u : 64u);
    constexpr uint32_t X_CB_TILE = X_FP32 ? frms::FP32_TILE : frms::BF_TILE;
    constexpr uint32_t X_FACE_B = X_FP32 ? 1024u : 512u;
    constexpr uint32_t X_ROW_B = X_FP32 ? 64u : 32u;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nd = (n_own + 31u) >> 5;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);
    const uint32_t extra_own = (t0 + n_own > KT0) ? n_own : 0u;
    const uint32_t lxown_scr = lscr + (X_DIRECT ? 0u : KT0 * STRIDE);
    const uint32_t lwscr = lxown_scr + (X_DIRECT ? 0u : extra_own * STRIDE);
    const uint32_t lres_scr = lwscr + (HAS_W ? NOUT * n_own * 64u : 0u);

    cb_reserve_back(cb_pack0, NP0);
    const uint32_t lp = get_write_ptr(cb_pack0);
    cb_reserve_back(cb_xown, nd);
    const uint32_t lx = get_write_ptr(cb_xown);

    if constexpr (X_DIRECT) {
        uint32_t bank = 0, boff = 0;
        for (uint32_t t = 0; t < KT0; ++t) {
            const uint64_t xa = frms::next_x_addr<X_DRAM, X_FP32>(x_addr, bank, boff);
            const uint32_t pt = t >> 5;
            const uint32_t r = t & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t off_l = pt * X_CB_TILE + fl * X_FACE_B + fr * X_ROW_B;
            noc_async_read(xa, lp + off_l, X_ROW_B);
            noc_async_read(xa + X_FACE_B, lp + off_l + X_FACE_B, X_ROW_B);
            if (t >= t0 && t < t0 + n_own) {
                const uint32_t i = t - t0;
                const uint32_t dt = i >> 5;
                const uint32_t ri = i & 31u;
                const uint32_t fli = (ri < 16u) ? 0u : 2u;
                const uint32_t fri = ri & 15u;
                const uint32_t xoff_l = dt * X_CB_TILE + fli * X_FACE_B + fri * X_ROW_B;
                noc_async_read(xa, lx + xoff_l, X_ROW_B);
                noc_async_read(xa + X_FACE_B, lx + xoff_l + X_FACE_B, X_ROW_B);
            }
        }
        frms::zero_tail_rows<X_CB_TILE, X_FACE_B, X_ROW_B>(z, lp, KT0, NP0);
        if (extra_own > 0) {
            const auto x_acc = TensorAccessor(x_args, x_addr, X_CB_TILE);
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint32_t t = t0 + i;
                if (t >= KT0) {
                    const uint64_t xa = x_acc.get_noc_addr(t);
                    const uint32_t dt = i >> 5;
                    const uint32_t ri = i & 31u;
                    const uint32_t fli = (ri < 16u) ? 0u : 2u;
                    const uint32_t fri = ri & 15u;
                    const uint32_t xoff_l = dt * X_CB_TILE + fli * X_FACE_B + fri * X_ROW_B;
                    noc_async_read(xa, lx + xoff_l, X_ROW_B);
                    noc_async_read(xa + X_FACE_B, lx + xoff_l + X_FACE_B, X_ROW_B);
                }
            }
        }
        frms::zero_tail_rows<X_CB_TILE, X_FACE_B, X_ROW_B>(z, lx, n_own, nd);
    } else {
        uint32_t bank = 0, boff = 0;
        for (uint32_t t = 0; t < KT0; ++t) {
            const uint64_t xa = frms::next_x_addr<X_DRAM, X_FP32>(x_addr, bank, boff);
            if constexpr (ONE_READ) {
                noc_async_read(xa, lscr + t * STRIDE, X_FP32 ? 1088u : 544u);
            } else {
                noc_async_read(xa, lscr + t * STRIDE, X_ROW_B);
                noc_async_read(xa + X_FACE_B, lscr + t * STRIDE + R_OFF, X_ROW_B);
            }
        }
        if (extra_own > 0) {
            const auto x_acc = TensorAccessor(x_args, x_addr, X_CB_TILE);
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint32_t t = t0 + i;
                if (t >= KT0) {
                    const uint64_t xa = x_acc.get_noc_addr(t);
                    if constexpr (ONE_READ) {
                        noc_async_read(xa, lxown_scr + i * STRIDE, X_FP32 ? 1088u : 544u);
                    } else {
                        noc_async_read(xa, lxown_scr + i * STRIDE, X_ROW_B);
                        noc_async_read(xa + X_FACE_B, lxown_scr + i * STRIDE + R_OFF, X_ROW_B);
                    }
                }
            }
        }
    }

    if constexpr (HAS_W) {
        const auto w_acc = TensorAccessor(w_args, w_addr, 64);
        for (uint32_t i = 0; i < n_own; ++i) {
            noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64);
        }
        if constexpr (NOUT >= 2) {
            const auto w1_acc = TensorAccessor(w1_args, w1_addr, 64);
            const uint32_t base1 = lwscr + n_own * 64u;
            for (uint32_t i = 0; i < n_own; ++i) {
                noc_async_read(w1_acc.get_noc_addr(t0 + i), base1 + i * 64u, 64);
            }
        }
        if constexpr (NOUT >= 3) {
            const auto w2_acc = TensorAccessor(w2_args, w2_addr, 64);
            const uint32_t base2 = lwscr + 2u * n_own * 64u;
            for (uint32_t i = 0; i < n_own; ++i) {
                noc_async_read(w2_acc.get_noc_addr(t0 + i), base2 + i * 64u, 64);
            }
        }
    }

    uint32_t lres = 0;
    if constexpr (HAS_RES) {
        constexpr uint32_t rt = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
        constexpr uint32_t rf1 = RES_FP32 ? 1024u : 512u;
        constexpr uint32_t rlen = RES_FP32 ? 64u : 32u;
        cb_reserve_back(cb_res, nd);
        lres = get_write_ptr(cb_res);
        const auto res_acc = TensorAccessor(res_args, res_addr, rt);
        if constexpr (RES_DIRECT) {
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint64_t ra = res_acc.get_noc_addr(t0 + i);
                const uint32_t dt = i >> 5;
                const uint32_t r = i & 31u;
                const uint32_t fl = (r < 16u) ? 0u : 2u;
                const uint32_t fr = r & 15u;
                const uint32_t off_l = dt * rt + fl * rf1 + fr * rlen;
                noc_async_read(ra, lres + off_l, rlen);
                noc_async_read(ra + rf1, lres + off_l + rf1, rlen);
            }
            frms::zero_tail_rows<rt, rf1, rlen>(z, lres, n_own, nd);
        } else {
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint64_t ra = res_acc.get_noc_addr(t0 + i);
                noc_async_read(ra, lres_scr + i * 128u, rlen);
                noc_async_read(ra + rf1, lres_scr + i * 128u + 64u, rlen);
            }
            frms::zero_tail_rows<rt, rf1, rlen>(z, lres, n_own, nd);
        }
    }

    // Build ones tile while NOC reads are in flight.
    cb_reserve_back(cb_one, 1);
    tt_l1_ptr uint32_t* op = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 512; ++i) {
        op[i] = 0x3F803F80u;
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_one, 1);

    if constexpr (!X_DIRECT) {
        frms::zero_tail_rows<X_CB_TILE, X_FACE_B, X_ROW_B>(z, lp, KT0, NP0);
        frms::zero_tail_rows<X_CB_TILE, X_FACE_B, X_ROW_B>(z, lx, n_own, nd);
    }

    uint32_t lw = 0;
    if constexpr (HAS_W) {
        cb_reserve_back(cb_w, NOUT * nd);
        lw = get_write_ptr(cb_w);
        frms::zero_tail_rows<frms::BF_TILE, 512u, 32u>(z, lw, n_own, nd);
        if constexpr (NOUT >= 2) {
            frms::zero_tail_rows<frms::BF_TILE, 512u, 32u>(z, lw + nd * frms::BF_TILE, n_own, nd);
        }
        if constexpr (NOUT >= 3) {
            frms::zero_tail_rows<frms::BF_TILE, 512u, 32u>(z, lw + 2u * nd * frms::BF_TILE, n_own, nd);
        }
    }

    noc_async_read_barrier();

    constexpr bool NEED_INV = (!X_DIRECT) || HAS_W || (HAS_RES && !RES_DIRECT);
    if constexpr (NEED_INV) {
        invalidate_l1_cache();
    }

    if constexpr (X_DIRECT) {
        cb_push_back(cb_pack0, NP0);
        cb_push_back(cb_xown, nd);
    } else {
        for (uint32_t t = 0; t < KT0; ++t) {
            const uint32_t pt = t >> 5;
            const uint32_t r = t & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE + R_OFF);
            if constexpr (X_FP32) {
                const uint32_t off_l = pt * frms::FP32_TILE + fl * 1024u + fr * 64u;
                const uint32_t off_r = pt * frms::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 16; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            } else {
                const uint32_t off_l = pt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = pt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_pack0, NP0);

        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t t = t0 + i;
            const uint32_t dt = i >> 5;
            const uint32_t r = i & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t src_base = (t < KT0) ? (lscr + t * STRIDE) : (lxown_scr + i * STRIDE);
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_base);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_base + R_OFF);
            if constexpr (X_FP32) {
                const uint32_t off_l = dt * frms::FP32_TILE + fl * 1024u + fr * 64u;
                const uint32_t off_r = dt * frms::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 16; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            } else {
                const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_xown, nd);
    }

    if constexpr (HAS_RES) {
        if constexpr (!RES_DIRECT) {
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint32_t dt = i >> 5;
                const uint32_t r = i & 31u;
                const uint32_t fl = (r < 16u) ? 0u : 2u;
                const uint32_t fr = r & 15u;
                const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = off_l + 512u;
                const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lres_scr + i * 128u);
                const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lres_scr + i * 128u + 64u);
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lres + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lres + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            }
            asm volatile("fence" ::: "memory");
        }
        cb_push_back(cb_res, nd);
    }

    if constexpr (HAS_W) {
        for (uint32_t o = 0; o < NOUT; ++o) {
            const uint32_t lw_o = lw + o * nd * frms::BF_TILE;
            const uint32_t lws_o = lwscr + o * n_own * 64u;
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint32_t dt = i >> 5;
                const uint32_t r = i & 31u;
                const uint32_t fl = (r < 16u) ? 0u : 2u;
                const uint32_t fr = r & 15u;
                const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(lws_o + i * 64u);
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lw_o + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lw_o + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = s[q];
                    dr[q] = s[8 + q];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_w, NOUT * nd);
    }
}
