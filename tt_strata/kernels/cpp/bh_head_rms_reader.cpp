// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
template <uint32_t bytes>
void clear_tile(uint32_t cb) {
    cb_reserve_back(cb, 1);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(cb) + off, n);
    }
}

// Place tile t in row 2*t. Even rows keep both face reads aligned to 64 bytes.
template <uint32_t elem, uint32_t count, typename Accessor>
void gather(const Accessor& src, uint32_t head, uint32_t cb) {
    for (uint32_t t = 0; t < count; ++t) {
        const auto a = src.get_noc_addr(head * count + t);
        const uint32_t dst = get_write_ptr(cb) + ((t / 8) * 512 + (t % 8) * 32) * elem;
        noc_async_read(a, dst, 16 * elem);
        noc_async_read(a + 256 * elem, dst + 256 * elem, 16 * elem);
    }
}
}

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr bool gated = n == 2;
    constexpr auto xa = TensorAccessorArgs<1>();
    const uint32_t h = get_arg_val<uint32_t>(gated ? 3 : 1);
    clear_tile<gated ? 4096 : 2048>(0);
    if constexpr (gated) {
        clear_tile<2048>(1);
        clear_tile<4096>(2);
    }
    noc_async_read_barrier();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), gated ? 4096u : 2048u);
    gather<gated ? 4 : 2, n>(x, h, 0);
#ifdef HEAD_RMS_GATE
    // The I4 reader has just one compile-time tensor accessor.
    constexpr auto ga = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto wa = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
    gather<2, n>(TensorAccessor(ga, get_arg_val<uint32_t>(1), 2048u), h, 1);
    gather<4, n>(TensorAccessor(wa, get_arg_val<uint32_t>(2), 4096u), h, 2);
#endif

    cb_reserve_back(3, 1);
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
    for (uint32_t i = 0; i < 512; ++i) ones[i] = 0x3f803f80u;
    strata::store_done(ones + 511);
    noc_async_read_barrier();
    cb_push_back(0, 1);
    if constexpr (gated) {
        cb_push_back(1, 1);
        cb_push_back(2, 1);
    }
    cb_push_back(3, 1);
}
