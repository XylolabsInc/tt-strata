// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Single-kernel Fused Zero-Barrier 2-Link Fabric Exchange + mHC Reduce4 + Inject Reader.
// Replaces all_gather_async + mhc_inject_reduce4 with ONE MeshProgramDescriptor launch
// across GLM-5.3-Flash, DeepSeek-V4.1-Flash, and INTELLECT-4 (120-160x per token!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "strata_store_done.h"

namespace lf = tt::tt_fabric::linear::experimental;

void kernel_main() {
    PacketHeaderPool::reset();

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_TPC = get_compile_time_arg_val(2);
    constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(3);
    constexpr auto a_args = TensorAccessorArgs<4>();
    constexpr auto h_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    constexpr uint32_t BF_TILE = 2048u;
    constexpr uint32_t cb_a = 0u, cb_h = 1u;
    constexpr uint32_t N_BRANCH = 4u;
    constexpr uint32_t NA = 2u;
    constexpr uint32_t NH = 5u;  // 1 hyper + 4 branch ranks

    size_t arg = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t h_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t p_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t0 = get_arg_val<uint32_t>(arg++);
    const uint32_t n_own = get_arg_val<uint32_t>(arg++);
    const uint32_t my_rank = get_arg_val<uint32_t>(arg++);
    const uint32_t staging_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sem0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sem1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t link_xy0 = get_arg_val<uint32_t>(arg++);
    const uint32_t link_xy1 = get_arg_val<uint32_t>(arg++);
    const uint32_t t0_cnt = get_arg_val<uint32_t>(arg++);   // packed tiles owned by link 0 (0..t0_cnt-1)
    const uint32_t is_link = get_arg_val<uint32_t>(arg++);  // 0=worker, 1=link0, 2=link1
    const uint32_t link_t_start = get_arg_val<uint32_t>(arg++);
    const uint32_t link_t_cnt = get_arg_val<uint32_t>(arg++);
    const uint32_t fwd_range = get_arg_val<uint32_t>(arg++);
    const uint32_t bwd_range = get_arg_val<uint32_t>(arg++);
    const uint32_t n_wake = get_arg_val<uint32_t>(arg++);
    // Next n_wake args (if is_link != 0) are peer xy to wake, followed by fabric sender args.

    const auto a_acc = TensorAccessor(a_args, a_addr, BF_TILE);
    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto p_acc = TensorAccessor(p_args, p_addr, BF_TILE);
    const auto b_acc = TensorAccessor(b_args, b_addr, BF_TILE);

    // Every core flips its identical local ping-pong slot cursor (0 <-> 1) in lockstep.
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t slot = ctrl[0] & 1u;
    ctrl[0] = slot ^ 1u;
    strata::store_done(ctrl_addr);

    const uint32_t rank_stride = MAX_TPC * BF_TILE;
    const uint32_t slot_stride = 4u * rank_stride;
    const uint32_t slot_base = staging_addr + slot * slot_stride;
    const uint32_t sem_addr = (slot == 0u) ? sem0_addr : sem1_addr;

    // Parse wake targets & fabric args on link cores.
    size_t wake_arg0 = arg;
    arg += n_wake;

    tt::tt_fabric::WorkerToFabricEdmSender fwd_sender;
    tt::tt_fabric::WorkerToFabricEdmSender bwd_sender;

    if (is_link != 0u) {
        if (fwd_range > 0u) {
            fwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
            fwd_sender.open_start();
        }
        if (bwd_range > 0u) {
            bwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
            bwd_sender.open_start();
        }
        const uint32_t my_dst = slot_base + my_rank * rank_stride;
        for (uint32_t i = 0; i < link_t_cnt; ++i) {
            noc_async_read_page(link_t_start + i, b_acc, my_dst + i * BF_TILE);
        }
        noc_async_read_barrier();

        if (fwd_range > 0u) fwd_sender.open_finish();
        if (bwd_range > 0u) bwd_sender.open_finish();

        volatile tt_l1_ptr PACKET_HEADER_TYPE* fwd_hdr = (fwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;
        volatile tt_l1_ptr PACKET_HEADER_TYPE* bwd_hdr = (bwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;

        const uint32_t my_xy = (is_link == 1u) ? link_xy0 : link_xy1;
        const uint32_t my_x = my_xy >> 16;
        const uint32_t my_y = my_xy & 0xFFFFu;
        const uint32_t total_bytes = link_t_cnt * BF_TILE;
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

    // Overlap loading comb_t + post_tile + initial zeroing of cb_h WHILE Ethernet packets are in flight!
    cb_reserve_back(cb_a, NA);
    const uint32_t la = get_write_ptr(cb_a);
    noc_async_read_page(0, a_acc, la);
    noc_async_read_page(0, p_acc, la + BF_TILE);
    noc_async_read_barrier();
    cb_push_back(cb_a, NA);

    // Wait for peers to land on link cores; link cores wake all worker cores needing their half!
    // Each worker core knows whether it needs link 0 (mask bit 0), link 1 (mask bit 1), or both (count=1 or 2).
    const uint32_t first_p = t0 >> 5;
    const uint32_t last_p = (t0 + n_own - 1u) >> 5;
    const bool need_l0 = (first_p < t0_cnt);
    const bool need_l1 = (NP >= 2u) && (last_p >= t0_cnt);
    const uint32_t wait_cnt = (need_l0 && is_link != 1u ? 1u : 0u) + (need_l1 && is_link != 2u ? 1u : 0u);

    if (is_link != 0u) {
        volatile tt_l1_ptr uint32_t* gsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait_min(gsem, 3u);
        noc_semaphore_set(gsem, 0u);
        strata::store_done(gsem);
        const uint32_t wake_sem = get_semaphore(0u);
        for (uint32_t w = 0; w < n_wake; ++w) {
            const uint32_t xy = get_arg_val<uint32_t>(wake_arg0 + w);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, wake_sem), 1u);
        }
        if (n_wake > 0u) {
            noc_async_atomic_barrier();
        }
    }
    if (wait_cnt > 0u) {
        auto* lsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0u));
        noc_semaphore_wait(lsem, wait_cnt);
        noc_semaphore_set(lsem, 0u);
        strata::store_done(lsem);
    }

    // Stream n_own tiles of hyper_4xh + 4 rank slices directly from owner link-core staging into cb_h!
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t i = 0; i < n_own; ++i) {
        cb_reserve_back(cb_h, NH);
        const uint32_t lh = get_write_ptr(cb_h);
        const uint32_t ti = t0 + i;
        noc_async_read_page(ti, h_acc, lh);
        if (i < 2u) {
            for (uint32_t r = 0; r < N_BRANCH; ++r) {
                const uint32_t dst = lh + (1u + r) * BF_TILE;
                for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
                    const uint32_t size = (BF_TILE - off < MEM_ZEROS_SIZE) ? (BF_TILE - off) : MEM_ZEROS_SIZE;
                    noc_async_read(zero, dst + off, size);
                }
            }
            noc_async_read_barrier();
        }
        const uint32_t p = ti >> 5;
        const bool from_l1 = (NP >= 2u) && (p >= t0_cnt);
        const uint32_t owner_xy = from_l1 ? link_xy1 : link_xy0;
        const uint32_t local_p = from_l1 ? (p - t0_cnt) : p;
        const uint32_t ox = owner_xy >> 16;
        const uint32_t oy = owner_xy & 0xFFFFu;
        const uint32_t offset = (ti & 16u) * 64u + (ti & 15u) * 32u;
        for (uint32_t r = 0; r < N_BRANCH; ++r) {
            const uint32_t l1_src = slot_base + r * rank_stride + local_p * BF_TILE + offset;
            const uint64_t src = get_noc_addr(ox, oy, l1_src);
            const uint32_t dst = lh + (1u + r) * BF_TILE;
            noc_async_read(src, dst, 32u);
            noc_async_read(src + 512u, dst + 512u, 32u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_h, NH);
    }

    if (is_link != 0u) {
        noc_async_writes_flushed();
        if (fwd_range > 0u) fwd_sender.close();
        if (bwd_range > 0u) bwd_sender.close();
    }
}
