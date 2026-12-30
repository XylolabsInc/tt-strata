// SPDX-License-Identifier: Apache-2.0
// Reblock three tiled inputs into one 1..28-row GDN chunk, without casting.
#include <cstdint>
#include "strata_store_done.h"
#include "api/dataflow/dataflow_api.h"

template <uint32_t bytes, typename Src, typename Dst>
inline void copy_column(const Src& src, const Dst& dst, uint32_t col, uint32_t width,
                        uint32_t start, uint32_t rows, uint32_t buf) {
    constexpr uint32_t line = 16 * bytes;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t r = 0; r < 32;) {
        const uint32_t s = start + r;
        uint32_t n = 16 - (r & 15);
        const uint32_t out = buf + ((r >> 4) * 32 + (r & 15)) * line;
        if (r < rows) {
            if (n > rows - r) n = rows - r;
            if (n > 16 - (s & 15)) n = 16 - (s & 15);
            const uint64_t in = src.get_noc_addr((s >> 5) * width + col)
                + (((s >> 4) & 1) * 32 + (s & 15)) * line;
            noc_async_read(in, out, n * line);
            noc_async_read(in + 16 * line, out + 16 * line, n * line);
        } else {
            for (uint32_t off = 0; off < n * line; off += MEM_ZEROS_SIZE) {
                const uint32_t rem = n * line - off;
                const uint32_t len = rem < MEM_ZEROS_SIZE ? rem : MEM_ZEROS_SIZE;
                noc_async_read(zeros, out + off, len);
                noc_async_read(zeros, out + 16 * line + off, len);
            }
        }
        r += n;
    }
    noc_async_read_barrier();
    strata::store_done(buf + bytes * 1024 - 4);
    noc_async_write_page(col, dst, buf);
    noc_async_write_barrier();
}

void kernel_main() {
    constexpr auto q = TensorAccessorArgs<0>();
    constexpr auto g = TensorAccessorArgs<q.next_compile_time_args_offset()>();
    constexpr auto b = TensorAccessorArgs<g.next_compile_time_args_offset()>();
    constexpr auto qo = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto go = TensorAccessorArgs<qo.next_compile_time_args_offset()>();
    constexpr auto bo = TensorAccessorArgs<go.next_compile_time_args_offset()>();
    const auto qi = TensorAccessor(q, get_arg_val<uint32_t>(0), 2048);
    const auto gi = TensorAccessor(g, get_arg_val<uint32_t>(1), 4096);
    const auto bi = TensorAccessor(b, get_arg_val<uint32_t>(2), 4096);
    const auto qout = TensorAccessor(qo, get_arg_val<uint32_t>(3), 2048);
    const auto gout = TensorAccessor(go, get_arg_val<uint32_t>(4), 4096);
    const auto bout = TensorAccessor(bo, get_arg_val<uint32_t>(5), 4096);
    const uint32_t start = get_arg_val<uint32_t>(6);
    const uint32_t rows = get_arg_val<uint32_t>(7);
    const uint32_t first = get_arg_val<uint32_t>(8);
    const uint32_t stride = get_arg_val<uint32_t>(9);
    cb_reserve_back(0, 1);
    const uint32_t buf = get_write_ptr(0);
    for (uint32_t col = first; col < 130; col += stride) {
        if (col < 128) copy_column<2>(qi, qout, col, 128, start, rows, buf);
        else if (col == 128) copy_column<4>(gi, gout, 0, 1, start, rows, buf);
        else copy_column<4>(bi, bout, 0, 1, start, rows, buf);
    }
}
