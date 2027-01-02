// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Single-kernel Fused Zero-Barrier 2-Link Fabric Exchange + Reduce4 + Residual-Add + RMSNorm Reader.
// Replaces all_gather_async + reduce_add_rmsnorm_v2 with ONE MeshProgramDescriptor launch
// across NemoChonk-Flash-422B, Qwen3.8-Flash-Next, and Ling-3.2-flash!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "strata_store_done.h"

namespace lf = tt::tt_fabric::linear::experimental;

namespace frar2_r {
constexpr uint32_t BF_TILE = 2048u;

inline uint64_t next_l1_addr(uint32_t base_addr, uint32_t& bank, uint32_t& boff) {
    const uint64_t a = get_noc_addr_from_bank_id<false>(bank, base_addr + boff);
    if (++bank == NUM_L1_BANKS) {
        bank = 0;
        boff += BF_TILE;
    }
    return a;
}

template <uint32_t KT, uint32_t NP>
inline void zero_tail(uint64_t z, uint32_t base_dst) {
    constexpr uint32_t rem = KT & 31u;
    if constexpr (rem == 0u) return;
    const uint32_t last = base_dst + (NP - 1u) * BF_TILE;
    if constexpr (rem <= 16u) {
        if constexpr (rem < 16u) {
            noc_async_read(z, last + rem * 32u, (16u - rem) * 32u);
            noc_async_read(z, last + 512u + rem * 32u, (16u - rem) * 32u);
        }
        noc_async_read(z, last + 1024u, 1024u);
    } else {
        constexpr uint32_t rem2 = rem - 16u;
        noc_async_read(z, last + 1024u + rem2 * 32u, (16u - rem2) * 32u);
        noc_async_read(z, last + 1536u + rem2 * 32u, (16u - rem2) * 32u);
    }
}

template <uint32_t KT, uint32_t NP>
inline void read_vec_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z) {
    uint32_t bank = 0u, boff = 0u;
    for (uint32_t t = 0; t < KT; ++t) {
        const uint64_t a = next_l1_addr(base_addr, bank, boff);
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        noc_async_read(a, dst_base + off_l, 32u);
        noc_async_read(a + 512u, dst_base + off_r, 32u);
    }
    zero_tail<KT, NP>(z, dst_base);
}
}  // namespace frar2_r

void kernel_main() {
    PacketHeaderPool::reset();

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_TPC = get_compile_time_arg_val(2);
    constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(3);
    constexpr auto y_args = TensorAccessorArgs<4>();

    constexpr uint32_t BF_TILE = frar2_r::BF_TILE;
    constexpr uint32_t cb_y0 = 0u, cb_y1 = 1u, cb_x = 2u, cb_y2 = 3u, cb_y3 = 4u;

    size_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t my_rank = get_arg_val<uint32_t>(a++);
    const uint32_t staging_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem0_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t link_xy0 = get_arg_val<uint32_t>(a++);
    const uint32_t link_xy1 = get_arg_val<uint32_t>(a++);
    const uint32_t t0_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t is_link = get_arg_val<uint32_t>(a++);  // 0=worker, 1=link0, 2=link1
    const uint32_t link_t_start = get_arg_val<uint32_t>(a++);
    const uint32_t link_t_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t fwd_range = get_arg_val<uint32_t>(a++);
    const uint32_t bwd_range = get_arg_val<uint32_t>(a++);
    const uint32_t n_wake = get_arg_val<uint32_t>(a++);

    size_t wake_arg0 = a;
    a += n_wake;

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t slot = ctrl[0] & 1u;
    ctrl[0] = slot ^ 1u;
    strata::store_done(ctrl_addr);

    const uint32_t rank_stride = MAX_TPC * BF_TILE;
    const uint32_t slot_stride = 4u * rank_stride;
    const uint32_t slot_base = staging_addr + slot * slot_stride;
    const uint32_t sem_addr = (slot == 0u) ? sem0_addr : sem1_addr;

    tt::tt_fabric::WorkerToFabricEdmSender fwd_sender;
    tt::tt_fabric::WorkerToFabricEdmSender bwd_sender;

    if (is_link != 0u) {
        if (fwd_range > 0u) {
            fwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
            fwd_sender.open_start();
        }
        if (bwd_range > 0u) {
            bwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
            bwd_sender.open_start();
        }
        const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
        const uint32_t my_dst = slot_base + my_rank * rank_stride;
        for (uint32_t i = 0; i < link_t_cnt; ++i) {
            noc_async_read_page(link_t_start + i, y_acc, my_dst + i * BF_TILE);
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
                    lf::fabric_unicast_noc_fused_unicast_with_atomic_inc(&fwd_sender, fwd_hdr, src_l1, chunk, fused_hdr, 1u);
                } else if (fwd_range >= 2u) {
                    lf::fabric_multicast_noc_fused_unicast_with_atomic_inc(&fwd_sender, fwd_hdr, src_l1, chunk, fused_hdr, 1u, static_cast<uint8_t>(fwd_range));
                }
                if (bwd_range == 1u) {
                    lf::fabric_unicast_noc_fused_unicast_with_atomic_inc(&bwd_sender, bwd_hdr, src_l1, chunk, fused_hdr, 1u);
                } else if (bwd_range >= 2u) {
                    lf::fabric_multicast_noc_fused_unicast_with_atomic_inc(&bwd_sender, bwd_hdr, src_l1, chunk, fused_hdr, 1u, static_cast<uint8_t>(bwd_range));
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

    // Overlap reading x_res into cb_x with Ethernet RTT across ALL cores!
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_y0, NP);
    cb_reserve_back(cb_y1, NP);
    cb_reserve_back(cb_y2, NP);
    cb_reserve_back(cb_y3, NP);
    cb_reserve_back(cb_x, NP);
    frar2_r::read_vec_direct<KT, NP>(x_addr, get_write_ptr(cb_x), z);

    // Wait for remote peers on link cores, then wake all other cores.
    const uint32_t active_links = (NP >= 2u) ? 2u : 1u;
    const uint32_t wait_cnt = active_links - ((is_link != 0u) ? 1u : 0u);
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
        if (n_wake > 0u) noc_async_atomic_barrier();
    }
    if (wait_cnt > 0u) {
        auto* lsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0u));
        noc_semaphore_wait(lsem, wait_cnt);
        noc_semaphore_set(lsem, 0u);
        strata::store_done(lsem);
    }

    // Read all 4 rank slices (NP tiles each) directly from link0 & link1 L1 staging into cb_y0..cb_y3!
    const uint32_t ox0 = link_xy0 >> 16, oy0 = link_xy0 & 0xFFFFu;
    const uint32_t ox1 = link_xy1 >> 16, oy1 = link_xy1 & 0xFFFFu;
    const uint32_t cbs[4] = {cb_y0, cb_y1, cb_y2, cb_y3};
    const uint32_t bytes0 = t0_cnt * BF_TILE;
    const uint32_t bytes1 = (NP - t0_cnt) * BF_TILE;
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t dst = get_write_ptr(cbs[r]);
        const uint32_t l1_base = slot_base + r * rank_stride;
        noc_async_read(get_noc_addr(ox0, oy0, l1_base), dst, bytes0);
        if (bytes1 > 0u) {
            noc_async_read(get_noc_addr(ox1, oy1, l1_base), dst + bytes0, bytes1);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_y0, NP);
    cb_push_back(cb_y1, NP);
    cb_push_back(cb_y2, NP);
    cb_push_back(cb_y3, NP);
    cb_push_back(cb_x, NP);

    if (is_link != 0u) {
        noc_async_writes_flushed();
        if (fwd_range > 0u) fwd_sender.close();
        if (bwd_range > 0u) bwd_sender.close();
    }
}
