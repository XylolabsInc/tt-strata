// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Single-kernel Fused Zero-Barrier 2-Link Fabric Exchange + Reduce4 + Post/Pre RMSNorm
// for Muse-Glimmer (np tile-owned cores, 2 link cores handling even/odd tiles).
// Eliminates all_gather_async kernel launch, barriers, and intermediate 4x L1 tensor!
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

constexpr uint32_t kt = get_compile_time_arg_val(0);
constexpr uint32_t np = get_compile_time_arg_val(1);
constexpr uint32_t tile_bytes = 2048u, face_bytes = 512u, face_row_bytes = 32u;
constexpr uint32_t fp32_tile_bytes = 4096u, mail_slot_bytes = 64u, stg_tiles = 16u;
constexpr uint32_t cb_y01 = 0u, cb_y23 = 1u, cb_res = 2u, cb_post = 3u, cb_pre = 4u, cb_one = 5u;
constexpr uint32_t cb_ssq_post = 11u, cb_all_post = 12u, cb_ssq_next = 13u, cb_all_next = 14u, cb_mail = 15u;
constexpr uint32_t cb_out_x = 16u, cb_out_h = 17u, cb_staging = 18u;

inline void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t src = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes != 0u) {
        const uint32_t chunk = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(src, dst, chunk);
        dst += chunk;
        bytes -= chunk;
    }
}

inline void read_tile_masked_noc(uint64_t src, uint32_t dst) {
    constexpr uint32_t rem = kt % 32u;
    if constexpr (rem == 0u) {
        noc_async_read(src, dst, tile_bytes);
        return;
    }
    if constexpr (rem == 16u) {
        noc_async_read(src, dst, 2u * face_bytes);
        zero(dst + 2u * face_bytes, 2u * face_bytes);
    } else if constexpr (rem < 16u) {
        const uint32_t bytes = rem * face_row_bytes;
        const uint32_t zbytes = face_bytes - bytes;
        noc_async_read(src, dst, bytes);
        zero(dst + bytes, zbytes);
        noc_async_read(src + face_bytes, dst + face_bytes, bytes);
        zero(dst + face_bytes + bytes, zbytes);
        zero(dst + 2u * face_bytes, 2u * face_bytes);
    } else {
        const uint32_t bytes = (rem - 16u) * face_row_bytes;
        const uint32_t zbytes = face_bytes - bytes;
        noc_async_read(src, dst, 2u * face_bytes);
        noc_async_read(src + 2u * face_bytes, dst + 2u * face_bytes, bytes);
        zero(dst + 2u * face_bytes + bytes, zbytes);
        noc_async_read(src + 3u * face_bytes, dst + 3u * face_bytes, bytes);
        zero(dst + 3u * face_bytes + bytes, zbytes);
    }
}

#ifdef GLIMMER_FABRIC_NORM_READER
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

namespace lf = tt::tt_fabric::linear::experimental;

inline void exchange_ssq(
    uint32_t ssq_cb,
    uint32_t all_cb,
    uint32_t mail_base,
    uint32_t mail_off,
    uint32_t sem_id,
    uint32_t my_p,
    const uint32_t* peer_xy
) {
    cb_wait_front(ssq_cb, 1);
    const uint32_t ssq_ptr = get_read_ptr(ssq_cb);
    if constexpr (np > 1u) {
        const uint32_t dst_addr = mail_base + mail_off + my_p * mail_slot_bytes;
        for (uint32_t q = 0; q < np; ++q) {
            if (q == my_p) continue;
            const uint32_t xy = peer_xy[q];
            noc_async_write(ssq_ptr, get_noc_addr(xy >> 16, xy & 0xFFFFu, dst_addr), mail_slot_bytes);
        }
        noc_async_write_barrier();
        const uint32_t sem_addr = get_semaphore(sem_id);
        for (uint32_t q = 0; q < np; ++q) {
            if (q == my_p) continue;
            const uint32_t xy = peer_xy[q];
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, sem_addr), 1u);
        }
        noc_async_atomic_barrier();
    }
    noc_async_read_barrier();
    if constexpr (np > 1u) {
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
        noc_semaphore_wait(sem, np - 1u);
        noc_semaphore_set(sem, 0u);
        strata::store_done(sem);
    }
    invalidate_l1_cache();
    const uint32_t all_ptr = get_write_ptr(all_cb);
    const auto* own = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ssq_ptr);
    const uint32_t mail_ptr = mail_base + mail_off;
    for (uint32_t q = 0; q < np; ++q) {
        const uint32_t word = (q == my_p)
            ? own[0]
            : *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mail_ptr + q * mail_slot_bytes);
        const uint32_t off = (q < 16u) ? (q * 4u) : (1024u + (q - 16u) * 4u);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(all_ptr + off) = word;
    }
    constexpr uint32_t last_off = (np - 1u < 16u) ? ((np - 1u) * 4u) : (1024u + (np - 1u - 16u) * 4u);
    strata::store_done(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(all_ptr + last_off));
    cb_push_back(all_cb, 1);
    cb_pop_front(ssq_cb, 1);
}

void kernel_main() {
    static_assert(np >= 1u && np <= 8u, "fabric glimmer norm np");
    PacketHeaderPool::reset();

    constexpr uint32_t MAX_TPC = get_compile_time_arg_val(2);
    constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(3);
    constexpr auto y_args = TensorAccessorArgs<4>();
    constexpr auto res_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    size_t a = 0;
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(a++), tile_bytes);
    const auto res = TensorAccessor(res_args, get_arg_val<uint32_t>(a++), tile_bytes);
    const uint32_t my_p = get_arg_val<uint32_t>(a++);
    const uint32_t my_rank = get_arg_val<uint32_t>(a++);
    const uint32_t staging_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem0_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t is_link = get_arg_val<uint32_t>(a++);
    const uint32_t t_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t fwd_range = get_arg_val<uint32_t>(a++);
    const uint32_t bwd_range = get_arg_val<uint32_t>(a++);
    uint32_t peer_xy[np];
    for (uint32_t q = 0; q < np; ++q) {
        peer_xy[q] = get_arg_val<uint32_t>(a++);
    }

    // All cores flip their identical ping-pong slot cursor (0 <-> 1) in lockstep.
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t slot = ctrl[0] & 1u;
    ctrl[0] = slot ^ 1u;
    strata::store_done(ctrl_addr);

    const uint32_t rank_stride = MAX_TPC * tile_bytes;
    const uint32_t slot_stride = 4u * rank_stride;
    const uint32_t slot_base = staging_addr + slot * slot_stride;
    const uint32_t sem_addr = (slot == 0u) ? sem0_addr : sem1_addr;

    tt::tt_fabric::WorkerToFabricEdmSender fwd_sender;
    tt::tt_fabric::WorkerToFabricEdmSender bwd_sender;

    if (is_link) {
        if (fwd_range > 0u) {
            fwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
            fwd_sender.open_start();
        }
        if (bwd_range > 0u) {
            bwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
            bwd_sender.open_start();
        }
        // Core 0 gathers even tiles {0, 2, 4, ...}; Core 1 gathers odd tiles {1, 3, 5, ...}.
        const uint32_t my_dst = slot_base + my_rank * rank_stride;
        const uint32_t step = (np >= 2u) ? 2u : 1u;
        for (uint32_t i = 0; i < t_cnt; ++i) {
            noc_async_read_page(my_p + i * step, y, my_dst + i * tile_bytes);
        }
        noc_async_read_barrier();

        if (fwd_range > 0u) fwd_sender.open_finish();
        if (bwd_range > 0u) bwd_sender.open_finish();

        volatile tt_l1_ptr PACKET_HEADER_TYPE* fwd_hdr = (fwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;
        volatile tt_l1_ptr PACKET_HEADER_TYPE* bwd_hdr = (bwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;

        const uint32_t my_xy = peer_xy[my_p];
        const uint32_t my_x = my_xy >> 16;
        const uint32_t my_y = my_xy & 0xFFFFu;
        const uint32_t total_bytes = t_cnt * tile_bytes;
        const uint64_t remote_sem_noc = safe_get_noc_addr(my_x, my_y, sem_addr, 0);

        uint32_t off = 0u;
        while (off < total_bytes) {
            const uint32_t rem = total_bytes - off;
            const uint32_t chunk = (rem > MAX_PAYLOAD) ? MAX_PAYLOAD : rem;
            const bool is_last = (off + chunk == total_bytes);
            const uint32_t src_l1 = my_dst + off;
            const uint64_t dst_noc = safe_get_noc_addr(my_x, my_y, my_dst + off, 0);
            if (is_last) {
                const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader fused_hdr(dst_noc, remote_sem_noc, 1u, true);
                if (fwd_range == 1u) {
                    lf::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                        &fwd_sender, fwd_hdr, src_l1, chunk, fused_hdr, 1u);
                } else if (fwd_range >= 2u) {
                    lf::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        &fwd_sender, fwd_hdr, src_l1, chunk, fused_hdr, 1u, static_cast<uint8_t>(fwd_range));
                }
                if (bwd_range == 1u) {
                    lf::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                        &bwd_sender, bwd_hdr, src_l1, chunk, fused_hdr, 1u);
                } else if (bwd_range >= 2u) {
                    lf::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        &bwd_sender, bwd_hdr, src_l1, chunk, fused_hdr, 1u, static_cast<uint8_t>(bwd_range));
                }
            } else {
                const tt::tt_fabric::NocUnicastCommandHeader write_hdr{dst_noc};
                if (fwd_range == 1u) {
                    lf::fabric_unicast_noc_unicast_write(&fwd_sender, fwd_hdr, src_l1, chunk, write_hdr, 1u);
                } else if (fwd_range >= 2u) {
                    lf::fabric_multicast_noc_unicast_write(&fwd_sender, fwd_hdr, src_l1, chunk, write_hdr, 1u, static_cast<uint8_t>(fwd_range));
                }
                if (bwd_range == 1u) {
                    lf::fabric_unicast_noc_unicast_write(&bwd_sender, bwd_hdr, src_l1, chunk, write_hdr, 1u);
                } else if (bwd_range >= 2u) {
                    lf::fabric_multicast_noc_unicast_write(&bwd_sender, bwd_hdr, src_l1, chunk, write_hdr, 1u, static_cast<uint8_t>(bwd_range));
                }
                noc_async_writes_flushed();
            }
            off += chunk;
        }
    }

    // Overlap residual read + zeroing reduction tiles with Ethernet RTT across ALL np cores!
    cb_reserve_back(cb_y01, 2);
    cb_reserve_back(cb_y23, 2);
    cb_reserve_back(cb_res, 1);
    cb_reserve_back(cb_all_post, 1);
    cb_reserve_back(cb_all_next, 1);
    if (kt % 32u == 0u || my_p + 1u < np) {
        noc_async_read_page(my_p, res, get_write_ptr(cb_res));
    } else {
        read_tile_masked_noc(res.get_noc_addr(my_p), get_write_ptr(cb_res));
    }
    zero(get_write_ptr(cb_all_post), fp32_tile_bytes);
    zero(get_write_ptr(cb_all_next), fp32_tile_bytes);

    // Wait for remote peers to finish landing in link-core staging, then wake owned peer cores.
    if (is_link) {
        volatile tt_l1_ptr uint32_t* gsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait_min(gsem, 3u);
        noc_semaphore_set(gsem, 0u);
        strata::store_done(gsem);
        const uint32_t wake_sem = get_semaphore(2u);
        const uint32_t step = (np >= 2u) ? 2u : 1u;
        bool sent = false;
        for (uint32_t q = my_p + step; q < np; q += step) {
            const uint32_t xy = peer_xy[q];
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, wake_sem), 1u);
            sent = true;
        }
        if (sent) {
            noc_async_atomic_barrier();
        }
    } else {
        auto* lsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2u));
        noc_semaphore_wait(lsem, 1u);
        noc_semaphore_set(lsem, 0u);
        strata::store_done(lsem);
    }

    // Read our 4 rank tiles from our owner link core (0 for even p, 1 for odd p) directly into cb_y01 / cb_y23!
    const uint32_t owner_p = (np >= 2u) ? (my_p & 1u) : 0u;
    const uint32_t local_idx = (np >= 2u) ? (my_p >> 1) : 0u;
    const uint32_t owner_xy = peer_xy[owner_p];
    const uint32_t ox = owner_xy >> 16;
    const uint32_t oy = owner_xy & 0xFFFFu;
    const uint32_t dst01 = get_write_ptr(cb_y01);
    const uint32_t dst23 = get_write_ptr(cb_y23);
    const bool mask_last = (kt % 32u != 0u) && (my_p + 1u == np);

    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t l1_src = slot_base + r * rank_stride + local_idx * tile_bytes;
        const uint64_t noc_src = get_noc_addr(ox, oy, l1_src);
        const uint32_t dst = (r < 2u) ? (dst01 + r * tile_bytes) : (dst23 + (r - 2u) * tile_bytes);
        if (!mask_last) {
            noc_async_read(noc_src, dst, tile_bytes);
        } else {
            read_tile_masked_noc(noc_src, dst);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_y01, 2);
    cb_push_back(cb_y23, 2);
    cb_push_back(cb_res, 1);

    const uint32_t mail_base = get_write_ptr(cb_mail);
    exchange_ssq(cb_ssq_post, cb_all_post, mail_base, 0u, 0u, my_p, peer_xy);
    exchange_ssq(cb_ssq_next, cb_all_next, mail_base, np * mail_slot_bytes, 1u, my_p, peer_xy);

    if (is_link) {
        noc_async_writes_flushed();
        if (fwd_range > 0u) fwd_sender.close();
        if (bwd_range > 0u) bwd_sender.close();
    }
}
#endif

#ifdef GLIMMER_FABRIC_NORM_WRITER
void kernel_main() {
    static_assert(np >= 1u && np <= 8u, "fabric glimmer norm np");
    constexpr auto norm_args = TensorAccessorArgs<2>();
    constexpr auto x_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto norm = TensorAccessor(norm_args, get_arg_val<uint32_t>(0), tile_bytes);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(1), tile_bytes);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(2), tile_bytes);
    const uint32_t my_p = get_arg_val<uint32_t>(3);
    const uint32_t post_base = get_arg_val<uint32_t>(4);
    const uint32_t next_base = get_arg_val<uint32_t>(5);
    const uint32_t first = my_p * 32u;
    const uint32_t count = (kt - first < 32u) ? (kt - first) : 32u;

    cb_reserve_back(cb_post, 1);
    cb_reserve_back(cb_pre, 1);
    cb_reserve_back(cb_one, 1);
    cb_reserve_back(cb_staging, stg_tiles);
    noc_async_read_page(post_base + my_p, norm, get_write_ptr(cb_post));
    noc_async_read_page(next_base + my_p, norm, get_write_ptr(cb_pre));

#if defined(STRATA_GLIM_NORM_ONES)
    noc_async_read_page(get_arg_val<uint32_t>(6) + my_p, norm, get_write_ptr(cb_one));
    noc_async_read_barrier();
    cb_push_back(cb_one, 1);
#else
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); ++i) {
        ones[i] = 0x3f803f80u;
    }
    strata::store_done(ones + tile_bytes / sizeof(uint32_t) - 1);
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();
#endif
    cb_push_back(cb_post, 1);
    cb_push_back(cb_pre, 1);

    const uint32_t staging = get_write_ptr(cb_staging);
    zero(staging, stg_tiles * tile_bytes);

    cb_wait_front(cb_out_x, 1);
    noc_async_write_page(my_p, x, get_read_ptr(cb_out_x));

    noc_async_read_barrier();
    cb_wait_front(cb_out_h, 1);
#if !defined(STRATA_GLIM_NORM_DMA)
    invalidate_l1_cache();
#endif
    const uint32_t packed = get_read_ptr(cb_out_h);
    for (uint32_t base = 0; base < count; base += stg_tiles) {
        const uint32_t batch = (count - base < stg_tiles) ? (count - base) : stg_tiles;
        for (uint32_t j = 0; j < batch; ++j) {
            const uint32_t i = base + j;
            const uint32_t offset = (i >> 4) * 2u * face_bytes + (i & 15u) * face_row_bytes;
            const uint32_t tile = staging + j * tile_bytes;
#if defined(STRATA_GLIM_NORM_DMA)
            const uint64_t src = get_noc_addr(packed + offset);
            noc_async_read(src, tile, face_row_bytes);
            noc_async_read(src + face_bytes, tile + face_bytes, face_row_bytes);
#else
            const auto* src_l = reinterpret_cast<const tt_l1_ptr uint32_t*>(packed + offset);
            const auto* src_r = reinterpret_cast<const tt_l1_ptr uint32_t*>(packed + offset + face_bytes);
            auto* dst_l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
            auto* dst_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + face_bytes);
#pragma GCC unroll 8
            for (uint32_t word = 0; word < face_row_bytes / sizeof(uint32_t); ++word) {
                dst_l[word] = src_l[word];
                dst_r[word] = src_r[word];
            }
            strata::store_done(dst_r + face_row_bytes / sizeof(uint32_t) - 1);
            noc_async_write_page(first + i, h, tile);
#endif
        }
#if defined(STRATA_GLIM_NORM_DMA)
        noc_async_read_barrier();
        for (uint32_t j = 0; j < batch; ++j) {
            noc_async_write_page(first + base + j, h, staging + j * tile_bytes);
        }
#endif
        noc_async_write_barrier();
    }
    cb_pop_front(cb_out_x, 1);
    cb_pop_front(cb_out_h, 1);
}
#endif
