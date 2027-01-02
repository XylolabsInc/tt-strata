// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Zero-barrier ping-pong 1D-Ring/1D-Line Fabric All-Reduce & All-Gather (4 chips)
// for packed decode rows on Blackhole. Uses 1-2 parallel Ethernet links with fused
// unicast/multicast write+atomic-inc and self-alternating L1 ping-pong staging.

#include <cstdint>

constexpr uint32_t BF_TILE = 2048u;
constexpr uint32_t cb_in = 0u;
constexpr uint32_t cb_pair = 1u;
constexpr uint32_t cb_out = 16u;

#if defined(STRATA_FAB_READER) || defined(STRATA_FAB_ALLGATHER)
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "strata_store_done.h"

namespace lf = tt::tt_fabric::linear::experimental;

void kernel_main() {
    // Reset static header pool cursor so repeated trace replays never exhaust headers.
    PacketHeaderPool::reset();

    constexpr uint32_t MAX_TPC = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
#if defined(STRATA_FAB_ALLGATHER)
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
#endif

    size_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
#if defined(STRATA_FAB_ALLGATHER)
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t np_tiles = get_arg_val<uint32_t>(a++);
#endif
    const uint32_t staging_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem0_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t my_rank = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t t_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t peer_noc_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_noc_y = get_arg_val<uint32_t>(a++);
    const uint32_t fwd_range = get_arg_val<uint32_t>(a++);
    const uint32_t bwd_range = get_arg_val<uint32_t>(a++);

    // Build EDM fabric senders only for active directions (supports both Ring and Line).
    tt::tt_fabric::WorkerToFabricEdmSender fwd_sender;
    tt::tt_fabric::WorkerToFabricEdmSender bwd_sender;
    if (fwd_range > 0u) {
        fwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        fwd_sender.open_start();
    }
    if (bwd_range > 0u) {
        bwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        bwd_sender.open_start();
    }

    // Self-alternating ping-pong slot in L1 (bypass RISC-V D-cache).
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t slot = ctrl[0] & 1u;
    ctrl[0] = slot ^ 1u;
    strata::store_done(ctrl_addr);

    const uint32_t rank_stride = MAX_TPC * BF_TILE;
    const uint32_t slot_stride = 4u * rank_stride;
    const uint32_t slot_base = staging_addr + slot * slot_stride;
    const uint32_t my_dst = slot_base + my_rank * rank_stride;
    const uint32_t sem_addr = (slot == 0u) ? sem0_addr : sem1_addr;

    // Read local packed tiles from x_packed into local ping-pong staging slot.
    const auto x_acc = TensorAccessor(x_args, x_addr, BF_TILE);
#if defined(STRATA_FAB_ALLGATHER)
    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
#endif
    for (uint32_t t = 0; t < t_cnt; ++t) {
        noc_async_read_page(t0 + t, x_acc, my_dst + t * BF_TILE);
    }
    noc_async_read_barrier();

    if (fwd_range > 0u) fwd_sender.open_finish();
    if (bwd_range > 0u) bwd_sender.open_finish();

    volatile tt_l1_ptr PACKET_HEADER_TYPE* fwd_hdr = (fwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* bwd_hdr = (bwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;

    const uint32_t total_bytes = t_cnt * BF_TILE;
    const uint64_t remote_sem_noc = safe_get_noc_addr(peer_noc_x, peer_noc_y, sem_addr, 0);

    uint32_t off = 0u;
    while (off < total_bytes) {
        const uint32_t rem = total_bytes - off;
        const uint32_t chunk = (rem > MAX_PAYLOAD) ? MAX_PAYLOAD : rem;
        const bool is_last = (off + chunk == total_bytes);
        const uint32_t src_l1 = my_dst + off;
        const uint64_t dst_noc = safe_get_noc_addr(peer_noc_x, peer_noc_y, my_dst + off, 0);
        if (is_last) {
            const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader fused_hdr(dst_noc, remote_sem_noc, 1u, true);
            if (fwd_range == 1u) {
                lf::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                    &fwd_sender, fwd_hdr, src_l1, chunk, fused_hdr, /*num_hops=*/1u);
            } else if (fwd_range >= 2u) {
                lf::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &fwd_sender, fwd_hdr, src_l1, chunk, fused_hdr, /*start_distance=*/1u, static_cast<uint8_t>(fwd_range));
            }
            if (bwd_range == 1u) {
                lf::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                    &bwd_sender, bwd_hdr, src_l1, chunk, fused_hdr, /*num_hops=*/1u);
            } else if (bwd_range >= 2u) {
                lf::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &bwd_sender, bwd_hdr, src_l1, chunk, fused_hdr, /*start_distance=*/1u, static_cast<uint8_t>(bwd_range));
            }
        } else {
            const tt::tt_fabric::NocUnicastCommandHeader write_hdr{dst_noc};
            if (fwd_range == 1u) {
                lf::fabric_unicast_noc_unicast_write(
                    &fwd_sender, fwd_hdr, src_l1, chunk, write_hdr, /*num_hops=*/1u);
            } else if (fwd_range >= 2u) {
                lf::fabric_multicast_noc_unicast_write(
                    &fwd_sender, fwd_hdr, src_l1, chunk, write_hdr, /*start_distance=*/1u, static_cast<uint8_t>(fwd_range));
            }
            if (bwd_range == 1u) {
                lf::fabric_unicast_noc_unicast_write(
                    &bwd_sender, bwd_hdr, src_l1, chunk, write_hdr, /*num_hops=*/1u);
            } else if (bwd_range >= 2u) {
                lf::fabric_multicast_noc_unicast_write(
                    &bwd_sender, bwd_hdr, src_l1, chunk, write_hdr, /*start_distance=*/1u, static_cast<uint8_t>(bwd_range));
            }
            noc_async_writes_flushed();
        }
        off += chunk;
    }

#if defined(STRATA_FAB_ALLGATHER)
    // Overlap local rank output write while waiting for remote peers!
    for (uint32_t t = 0; t < t_cnt; ++t) {
        noc_async_write_page(my_rank * np_tiles + t0 + t, y_acc, my_dst + t * BF_TILE);
    }
#endif

    // Wait for all 3 peer chips to land their slices for this ping-pong slot, then reset.
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    noc_semaphore_wait_min(sem_ptr, 3u);
    noc_semaphore_set(sem_ptr, 0u);
    strata::store_done(sem_ptr);

#if defined(STRATA_FAB_ALLGATHER)
    // Write the 3 received remote rank slices directly into output tensor pages.
    for (uint32_t r = 0; r < 4u; ++r) {
        if (r == my_rank) continue;
        const uint32_t src = slot_base + r * rank_stride;
        for (uint32_t t = 0; t < t_cnt; ++t) {
            noc_async_write_page(r * np_tiles + t0 + t, y_acc, src + t * BF_TILE);
        }
    }
    noc_async_write_barrier();
#else
    // Push all 4 ranks (4 * t_cnt tiles) into cb_in via local L1 NOC DMA (bypasses RISC-V D-cache).
    cb_reserve_back(cb_in, 4u * t_cnt);
    const uint32_t cb_dst = get_write_ptr(cb_in);
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t src = slot_base + r * rank_stride;
        noc_async_read(get_noc_addr(src), cb_dst + r * total_bytes, total_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, 4u * t_cnt);
#endif

    // Ensure all outbound fabric packets left L1 before closing EDM connections.
    noc_async_writes_flushed();
    if (fwd_range > 0u) fwd_sender.close();
    if (bwd_range > 0u) bwd_sender.close();
}

#elif defined(STRATA_FAB_WRITER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t t_cnt = get_arg_val<uint32_t>(2);
    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);

    cb_wait_front(cb_out, t_cnt);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t t = 0; t < t_cnt; ++t) {
        noc_async_write_page(t0 + t, y_acc, src + t * BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, t_cnt);
}

#elif defined(STRATA_FAB_COMPUTE)
#include "strata_compat.h"

void kernel_main() {
    const uint32_t t_cnt = get_arg_val<uint32_t>(0);  // guaranteed <= 4 (fits FP32 half-DST!)
    compute_kernel_hw_startup(cb_in, cb_in, cb_pair);
    add_init(cb_in, cb_in);

    cb_wait_front(cb_in, 4u * t_cnt);
    cb_reserve_back(cb_pair, 2u * t_cnt);

    // Pass 1a: r0 + r1 -> cb_pair[0..t_cnt-1] (uses <= 4 FP32 DST regs)
    tile_regs_acquire();
    for (uint32_t t = 0; t < t_cnt; ++t) {
        add_tiles(cb_in, cb_in, t, t_cnt + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < t_cnt; ++t) {
        pack_tile(t, cb_pair);
    }
    tile_regs_release();

    // Pass 1b: r2 + r3 -> cb_pair[t_cnt..2*t_cnt-1] (uses <= 4 FP32 DST regs)
    tile_regs_acquire();
    for (uint32_t t = 0; t < t_cnt; ++t) {
        add_tiles(cb_in, cb_in, 2u * t_cnt + t, 3u * t_cnt + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < t_cnt; ++t) {
        pack_tile(t, cb_pair);
    }
    tile_regs_release();

    cb_push_back(cb_pair, 2u * t_cnt);
    cb_pop_front(cb_in, 4u * t_cnt);

    // Pass 2: (r0 + r1) + (r2 + r3) -> cb_out[0..t_cnt-1]
    cb_wait_front(cb_pair, 2u * t_cnt);
    cb_reserve_back(cb_out, t_cnt);
    tile_regs_acquire();
    for (uint32_t t = 0; t < t_cnt; ++t) {
        add_tiles(cb_pair, cb_pair, t, t_cnt + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < t_cnt; ++t) {
        pack_tile(t, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, t_cnt);
    cb_pop_front(cb_pair, 2u * t_cnt);
}

#elif defined(STRATA_FAB_AR_ROW_READER)
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "strata_store_done.h"

namespace lf = tt::tt_fabric::linear::experimental;

namespace fab_row {
inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <typename Acc>
inline void pack_rows_dma(const Acc& acc, uint32_t k0, uint32_t n_own, uint32_t dst_base) {
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t pt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const uint64_t src = acc.get_noc_addr(k0 + i);
        noc_async_read(src, dst_base + off_l, 32u);
        noc_async_read(src + 512u, dst_base + off_r, 32u);
    }
}
}  // namespace fab_row

void kernel_main() {
    PacketHeaderPool::reset();

    constexpr uint32_t MAX_TPC = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(1);
    constexpr bool HAS_RES = get_compile_time_arg_val(2) != 0;
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto res_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_res = 2u;

    size_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = get_arg_val<uint32_t>(a++);
    const uint32_t staging_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem0_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sem1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t my_rank = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t t_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);
    const uint32_t peer_noc_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_noc_y = get_arg_val<uint32_t>(a++);
    const uint32_t fwd_range = get_arg_val<uint32_t>(a++);
    const uint32_t bwd_range = get_arg_val<uint32_t>(a++);

    tt::tt_fabric::WorkerToFabricEdmSender fwd_sender;
    tt::tt_fabric::WorkerToFabricEdmSender bwd_sender;
    if (fwd_range > 0u) {
        fwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        fwd_sender.open_start();
    }
    if (bwd_range > 0u) {
        bwd_sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        bwd_sender.open_start();
    }

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t slot = ctrl[0] & 1u;
    ctrl[0] = slot ^ 1u;
    strata::store_done(ctrl_addr);

    const uint32_t rank_stride = MAX_TPC * BF_TILE;
    const uint32_t slot_stride = 4u * rank_stride;
    const uint32_t slot_base = staging_addr + slot * slot_stride;
    const uint32_t my_dst = slot_base + my_rank * rank_stride;
    const uint32_t sem_addr = (slot == 0u) ? sem0_addr : sem1_addr;
    const uint32_t total_bytes = t_cnt * BF_TILE;

    const auto x_acc = TensorAccessor(x_args, x_addr, BF_TILE);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    if ((n_own & 31u) != 0u) {
        fab_row::zero_bytes(zero, my_dst + (t_cnt - 1u) * BF_TILE, BF_TILE);
        noc_async_read_barrier();
    }
    fab_row::pack_rows_dma(x_acc, k0, n_own, my_dst);
    noc_async_read_barrier();

    if (fwd_range > 0u) fwd_sender.open_finish();
    if (bwd_range > 0u) bwd_sender.open_finish();

    volatile tt_l1_ptr PACKET_HEADER_TYPE* fwd_hdr = (fwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* bwd_hdr = (bwd_range > 0u) ? PacketHeaderPool::allocate_header() : nullptr;
    const uint64_t remote_sem_noc = safe_get_noc_addr(peer_noc_x, peer_noc_y, sem_addr, 0);

    uint32_t off = 0u;
    while (off < total_bytes) {
        const uint32_t rem = total_bytes - off;
        const uint32_t chunk = (rem > MAX_PAYLOAD) ? MAX_PAYLOAD : rem;
        const bool is_last = (off + chunk == total_bytes);
        const uint32_t src_l1 = my_dst + off;
        const uint64_t dst_noc = safe_get_noc_addr(peer_noc_x, peer_noc_y, my_dst + off, 0);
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
                lf::fabric_multicast_noc_unicast_write(
                    &fwd_sender, fwd_hdr, src_l1, chunk, write_hdr, 1u, static_cast<uint8_t>(fwd_range));
            }
            if (bwd_range == 1u) {
                lf::fabric_unicast_noc_unicast_write(&bwd_sender, bwd_hdr, src_l1, chunk, write_hdr, 1u);
            } else if (bwd_range >= 2u) {
                lf::fabric_multicast_noc_unicast_write(
                    &bwd_sender, bwd_hdr, src_l1, chunk, write_hdr, 1u, static_cast<uint8_t>(bwd_range));
            }
            noc_async_writes_flushed();
        }
        off += chunk;
    }

    if constexpr (HAS_RES) {
        const auto res_acc = TensorAccessor(res_args, res_addr, BF_TILE);
        cb_reserve_back(cb_res, t_cnt);
        const uint32_t res_dst = get_write_ptr(cb_res);
        if ((n_own & 31u) != 0u) {
            fab_row::zero_bytes(zero, res_dst + (t_cnt - 1u) * BF_TILE, BF_TILE);
            noc_async_read_barrier();
        }
        fab_row::pack_rows_dma(res_acc, k0, n_own, res_dst);
        noc_async_read_barrier();
        cb_push_back(cb_res, t_cnt);
    }

    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    noc_semaphore_wait_min(sem_ptr, 3u);
    noc_semaphore_set(sem_ptr, 0u);
    strata::store_done(sem_ptr);

    cb_reserve_back(cb_in, 4u * t_cnt);
    const uint32_t cb_dst = get_write_ptr(cb_in);
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t src = slot_base + r * rank_stride;
        noc_async_read(get_noc_addr(src), cb_dst + r * total_bytes, total_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, 4u * t_cnt);

    noc_async_writes_flushed();
    if (fwd_range > 0u) fwd_sender.close();
    if (bwd_range > 0u) bwd_sender.close();
}

#elif defined(STRATA_FAB_AR_ROW_WRITER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_wscr = 18u;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t t_cnt = get_arg_val<uint32_t>(1);
    const uint32_t k0 = get_arg_val<uint32_t>(2);
    const uint32_t n_own = get_arg_val<uint32_t>(3);
    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);

    cb_reserve_back(cb_wscr, n_own);
    const uint32_t wscr = get_write_ptr(cb_wscr);
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t total_z = n_own * BF_TILE;
    for (uint32_t off = 0; off < total_z; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (total_z - off < MEM_ZEROS_SIZE) ? (total_z - off) : MEM_ZEROS_SIZE;
        noc_async_read(zero, wscr + off, n);
    }
    noc_async_read_barrier();

    cb_wait_front(cb_out, t_cnt);
    const uint32_t rd = get_read_ptr(cb_out);
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t pt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const uint32_t dst = wscr + i * BF_TILE;
        noc_async_read(get_noc_addr(rd + off_l), dst, 32u);
        noc_async_read(get_noc_addr(rd + off_r), dst + 512u, 32u);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n_own; ++i) {
        noc_async_write_page(k0 + i, y_acc, wscr + i * BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, t_cnt);
}

#elif defined(STRATA_FAB_AR_ROW_COMPUTE)
#include "strata_compat.h"

void kernel_main() {
    constexpr bool HAS_RES = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t cb_res = 2u;
    const uint32_t t_cnt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    cb_wait_front(cb_in, 4u * t_cnt);
    if constexpr (HAS_RES) cb_wait_front(cb_res, t_cnt);
    cb_reserve_back(cb_out, t_cnt);
    pack_reconfig_data_format(cb_out);

    for (uint32_t i = 0; i < t_cnt; ++i) {
        tile_regs_acquire();
        reconfig_data_format(cb_in, cb_in);
        add_init(cb_in, cb_in, false);
        add_tiles(cb_in, cb_in, i, t_cnt + i, 0);
        add_init(cb_in, cb_in, true);
        add_tiles(cb_in, cb_in, 2u * t_cnt + i, 3u * t_cnt + i, 0);
        if constexpr (HAS_RES) {
            reconfig_data_format_srca(cb_res);
            sm_ops::copy_init(cb_res);
            copy_tile(cb_res, i, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, t_cnt);
    cb_pop_front(cb_in, 4u * t_cnt);
    if constexpr (HAS_RES) cb_pop_front(cb_res, t_cnt);
}
#endif
