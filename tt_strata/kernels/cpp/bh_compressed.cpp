// SPDX-License-Identifier: Apache-2.0
// Interleaved BF16 tiles. Each worker is the sole writer of its output pages.
#ifdef V4_JOINED
#define V4_POOL 1
#endif
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"
#if defined(V4_POOL) || defined(V4_ROPE_WRITE)
#include "bh_mhc_fixed.h"
#endif

namespace v4 {
constexpr uint32_t bf_tile_bytes = 2048;

template <typename Acc>
inline uint32_t read_word(const Acc& acc, uint32_t scratch) {
    const uint64_t src = acc.get_noc_addr(0);
    const uint32_t at = scratch + ((static_cast<uint32_t>(src) - scratch) & 63u);
    noc_async_read(src, at, 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
}

inline void zero_page(uint32_t dst) {
    for (uint32_t j = 0; j < bf_tile_bytes; j += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + j, bf_tile_bytes - j < MEM_ZEROS_SIZE ? bf_tile_bytes - j : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
}

// Elements within a 32 x 32 tile of four 16 x 16 faces.
inline uint32_t offset(uint32_t r, uint32_t c) {
    return ((r & 16u) << 5) + ((c & 16u) << 4) + (r & 15u) * 16 + (c & 15u);
}

#ifndef V4_POOL
template <typename Acc>
inline void write_word(const Acc& acc, uint32_t scratch, uint32_t value) {
    const uint64_t dst = acc.get_noc_addr(0);
    const uint32_t at = scratch + ((static_cast<uint32_t>(dst) - scratch) & 63u);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at) = value;
    strata::store_done(at);
    noc_async_write(at, dst, 4);
}
#endif
}  // namespace v4

#if defined(V4_WINDOW) || defined(V4_GROUP)
void kernel_main() {
    using namespace v4;
#ifdef V4_WINDOW
    constexpr uint32_t window = get_compile_time_arg_val(0);
    constexpr uint32_t lead = get_compile_time_arg_val(1) - 32;
    constexpr auto pa = TensorAccessorArgs<2>();
#else
    constexpr uint32_t rate = get_compile_time_arg_val(0);
    constexpr uint32_t capacity = get_compile_time_arg_val(1);
    constexpr uint32_t most = get_compile_time_arg_val(2);
    constexpr uint32_t overlap = get_compile_time_arg_val(3);
    constexpr uint32_t workers = get_compile_time_arg_val(4);
    constexpr auto pa = TensorAccessorArgs<5>();
#endif
    constexpr auto ma = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ra = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    constexpr auto fa = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(1), 4u);
    const auto mask = TensorAccessor(ma, get_arg_val<uint32_t>(2), bf_tile_bytes);
    const auto row = TensorAccessor(ra, get_arg_val<uint32_t>(3), 4u);
    const uint32_t id = get_arg_val<uint32_t>(0);
    cb_reserve_back(0, 3);
    const uint32_t tmp = get_write_ptr(0);
    const uint32_t p = read_word(pos, tmp);
    const uint32_t page = tmp + bf_tile_bytes;
    zero_page(page);
    auto m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page);
#ifdef V4_WINDOW
    const uint32_t first = (p + lead - window + 1) / 32 * 32;
    if (id == 0) {
        const auto table = TensorAccessor(fa, get_arg_val<uint32_t>(4), bf_tile_bytes);
        const uint32_t data = page + bf_tile_bytes;
        zero_page(data);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data)[2] = first;
        strata::store_done(data + 8);
        noc_async_write_page(0, table, data);
        write_word(row, tmp, p + lead);
    }
    for (uint32_t c = 0; c < 32; ++c) {
        const uint32_t k = first + id * 32 + c;
        const bool visible = k >= lead && k <= p + lead && k > p + lead - window;
        m[offset(0, c)] = visible ? 0 : 0xce6e;  // BF16(-1e9)
    }
    strata::store_done(page + 512 + 28);
    noc_async_write_page(id, mask, page);
    noc_async_write_barrier();
#else
    const uint32_t group = p / rate;
    if (id == 0) {
        constexpr auto ta = TensorAccessorArgs<fa.next_compile_time_args_offset()>();
        const auto rope = TensorAccessor(fa, get_arg_val<uint32_t>(4), 4u);
        const auto tail = TensorAccessor(ta, get_arg_val<uint32_t>(5), 4u);
        write_word(row, tmp, p % rate == rate - 1 ? group : most);
        write_word(rope, tmp + 128, group * rate);
        write_word(tail, tmp + 256, (overlap ? group % 2 * rate : 0) + p % rate);
    }
    for (uint32_t i = id; i < capacity / 32; i += workers) {
        for (uint32_t c = 0; c < 32; ++c) {
            m[offset(0, c)] = i * 32 + c < (p + 1) / rate ? 0 : 0xce6e;
        }
        strata::store_done(page + 512 + 28);
        noc_async_write_page(i, mask, page);
        noc_async_write_barrier();
    }
#endif
}
#endif

#if defined(V4_POOL) || defined(V4_ROPE_WRITE)
namespace v4 {
inline float load_bf16(uint32_t page, uint32_t index) {
    const auto p = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(page);
    return mhc_fixed::u32_to_f32(static_cast<uint32_t>(p[index]) << 16);
}

template <typename Acc>
inline void replace_row(const Acc& cache, uint32_t index, uint32_t dst, uint32_t src, uint32_t row) {
    const auto in = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    const uint32_t start = offset(row, 0) / 2;
    for (uint32_t j = 0; j < 8; ++j) {
        out[start + j] = in[j];
        out[start + 128 + j] = in[128 + j];
    }
    strata::store_done(dst + 4 * (start + 128 + 7));
    noc_async_write_page(index, cache, dst);
}
#ifdef STRATA_COMP_ROW_IO
// One worker owns this column tile. Each face row is 32 B, with
// source and destination congruent modulo 16 on Blackhole.
template <typename Acc>
inline void write_face_rows(const Acc& cache, uint32_t index, uint32_t src, uint32_t row) {
    const uint32_t at = 2u * offset(row, 0);
    const uint64_t addr = cache.get_noc_addr(index);
    strata::store_done(src + 540u);
    noc_async_write(src, addr + at, 32u);
    noc_async_write(src + 512u, addr + at + 512u, 32u);
}
#endif
}  // namespace v4
#endif

#ifdef V4_POOL
void kernel_main() {
    using namespace v4;
    constexpr uint32_t rate = get_compile_time_arg_val(0);
    constexpr uint32_t halves = get_compile_time_arg_val(1);
    constexpr uint32_t ape = get_compile_time_arg_val(2);
    constexpr uint32_t stripes = (rate * halves + 31) / 32 * halves;
    constexpr uint32_t biases = (rate + 31) / 32 * halves;
    constexpr uint32_t pages = 2 + 2 * halves + 2 * stripes + ape * biases;
    constexpr auto ta = TensorAccessorArgs<3>();
    constexpr auto ra = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr auto oa = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto ka = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    constexpr auto ga = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr auto kta = TensorAccessorArgs<ga.next_compile_time_args_offset()>();
    constexpr auto gta = TensorAccessorArgs<kta.next_compile_time_args_offset()>();
    const uint32_t id = get_arg_val<uint32_t>(0);
    const auto tail = TensorAccessor(ta, get_arg_val<uint32_t>(1), 4u);
    const auto rope = TensorAccessor(ra, get_arg_val<uint32_t>(2), 4u);
    const auto output = TensorAccessor(oa, get_arg_val<uint32_t>(3), bf_tile_bytes);
    const auto key = TensorAccessor(ka, get_arg_val<uint32_t>(4), bf_tile_bytes);
    const auto gate = TensorAccessor(ga, get_arg_val<uint32_t>(5), bf_tile_bytes);
    const auto keys = TensorAccessor(kta, get_arg_val<uint32_t>(6), bf_tile_bytes);
    const auto gates = TensorAccessor(gta, get_arg_val<uint32_t>(7), bf_tile_bytes);
    cb_reserve_back(0, pages);
    const uint32_t tmp = get_write_ptr(0);
    const uint32_t result = tmp + bf_tile_bytes;
    const uint32_t k = result + bf_tile_bytes;
    const uint32_t g = k + halves * bf_tile_bytes;
    const uint32_t kt = g + halves * bf_tile_bytes;
    const uint32_t gt = kt + stripes * bf_tile_bytes;
    const uint32_t bias = gt + stripes * bf_tile_bytes;
    const uint32_t t = read_word(tail, tmp);
    const bool complete = t % rate == rate - 1;
    const bool previous = halves == 2 && complete && read_word(rope, tmp) != 0;
#ifdef V4_JOINED
    constexpr uint32_t gate_base = halves * 16;
    if (!complete) {
        // The source is one L1 row, the destination is a row in an identity-mapped
        // DRAM page. Stage only the two faces. Match the DRAM address modulo 64.
        const uint32_t off = 2 * offset(t, 0);
        for (uint32_t i = 0; i < 2 * halves; ++i) {
            const uint64_t src = key.get_noc_addr(i * 16 + id);
            const uint32_t dst = k + i * bf_tile_bytes;
            noc_async_read(src, dst, 32);
            noc_async_read(src + 512, dst + 512, 32);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 2 * halves; ++i) {
            const uint32_t tile = (t / 32 * halves + i % halves) * 16 + id;
            const uint64_t dst = (i < halves ? keys.get_noc_addr(tile) : gates.get_noc_addr(tile)) + off;
            const uint32_t src = k + i * bf_tile_bytes;
            if (off & 32) {
                auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                for (uint32_t j = 0; j < 8; ++j) {
                    p[8 + j] = p[j];
                    p[136 + j] = p[128 + j];
                }
                strata::store_done(p + 143);
            }
            noc_async_write(src + (off & 32), dst, 32);
            noc_async_write(src + (off & 32) + 512, dst + 512, 32);
        }
        noc_async_write_barrier();
        return;
    }
#else
    constexpr uint32_t gate_base = 0;
#endif
    zero_page(result);
    for (uint32_t h = 0; h < halves; ++h) {
        noc_async_read_page(h * 16 + id, key, k + h * bf_tile_bytes);
        noc_async_read_page(gate_base + h * 16 + id, gate, g + h * bf_tile_bytes);
    }
#ifdef STRATA_COMP_ROW_IO
    if (!complete) {
        noc_async_read_barrier();
        for (uint32_t h = 0; h < halves; ++h) {
            const uint32_t index = (t / 32 * halves + h) * 16 + id;
            write_face_rows(keys, index, k + h * bf_tile_bytes, t);
            write_face_rows(gates, index, g + h * bf_tile_bytes, t);
        }
        strata::store_done(result + 540u);
        noc_async_write_page(id, output, result);
        noc_async_write_barrier();
        return;
    }
#endif
    for (uint32_t i = 0; i < stripes; ++i) {
        if (complete || i / halves == t / 32) {
            noc_async_read_page(i * 16 + id, keys, kt + i * bf_tile_bytes);
            noc_async_read_page(i * 16 + id, gates, gt + i * bf_tile_bytes);
        }
    }
    if constexpr (ape != 0) {
        constexpr auto ba = TensorAccessorArgs<gta.next_compile_time_args_offset()>();
        const auto b = TensorAccessor(ba, get_arg_val<uint32_t>(8), bf_tile_bytes);
        if (complete) {
            for (uint32_t i = 0; i < biases; ++i) {
                noc_async_read_page(i * 16 + id, b, bias + i * bf_tile_bytes);
            }
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t h = 0; h < halves; ++h) {
        const uint32_t i = t / 32 * halves + h;
        replace_row(keys, i * 16 + id, kt + i * bf_tile_bytes, k + h * bf_tile_bytes, t);
        replace_row(gates, i * 16 + id, gt + i * bf_tile_bytes, g + h * bf_tile_bytes, t);
    }

    // Before the closing token only the updated tails survive. The cache
    // writer skips the spare row. Repeating a position is idempotent.
    if (complete) {
        const uint32_t base = t / rate * rate;
        auto row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(result);
        auto scores = reinterpret_cast<volatile tt_l1_ptr float*>(tmp);
        auto values = scores + rate * halves;
        for (uint32_t c = 0; c < 32; ++c) {
            float maximum = -3.4028234e38f;
            uint32_t n = 0;
            // CSA uses the previous group's left half and the current
            // group's right half. No previous half exists for group zero.
            for (uint32_t h = previous ? 0 : halves - 1; h < halves; ++h) {
                const uint32_t start = h + 1 == halves ? base : rate - base;
                for (uint32_t j = 0; j < rate; ++j) {
                    const uint32_t r = start + j;
                    const uint32_t at = (r / 32 * halves + h) * 1024 + offset(r, c);
                    float s = load_bf16(gt, at);
                    if constexpr (ape != 0) {
                        s += load_bf16(bias, (j / 32 * halves + h) * 1024 + offset(j, c));
                        s = mhc_fixed::u32_to_f32(static_cast<uint32_t>(mhc_fixed::f32_to_bf16_rne(s)) << 16);
                    }
                    maximum = s > maximum ? s : maximum;
                    scores[n] = s;
                    values[n++] = load_bf16(kt, at);
                }
            }
            float sum = 0.0f, weighted = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                const float weight = mhc_fixed::fast_expf(scores[j] - maximum);
                sum += weight;
                weighted += weight * values[j];
            }
            row[offset(0, c)] = mhc_fixed::f32_to_bf16_rne(weighted / sum);
        }
    }
    strata::store_done(result + 512 + 28);
    noc_async_write_page(id, output, result);
    noc_async_write_barrier();
}
#endif

#ifdef V4_ROPE_WRITE
void kernel_main() {
    using namespace v4;
    constexpr uint32_t width_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t spare = get_compile_time_arg_val(1);
    constexpr auto ra = TensorAccessorArgs<2>();
    constexpr auto pa = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr auto ya = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const uint32_t id = get_arg_val<uint32_t>(0);
    const auto index = TensorAccessor(ra, get_arg_val<uint32_t>(1), 4u);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(2), 4u);
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(3), bf_tile_bytes);
    const auto cos_table = TensorAccessor(ca, get_arg_val<uint32_t>(4), 128u);
    const auto sin_table = TensorAccessor(sa, get_arg_val<uint32_t>(5), 128u);
    const auto cache = TensorAccessor(ya, get_arg_val<uint32_t>(6), bf_tile_bytes);
#ifdef STRATA_RMS_CLOSE
    cb_reserve_back(17, 3);
    const uint32_t tmp = get_write_ptr(17);
#else
    cb_reserve_back(0, 3);
    const uint32_t tmp = get_write_ptr(0);
#endif
    const uint32_t row = read_word(index, tmp);
    if (row >= spare) return;  // The unfinished group's slot is never read.
    const uint32_t at = row / 32 * width_tiles + id;
#ifndef STRATA_RMS_CLOSE
    const uint32_t src = tmp + bf_tile_bytes;
#endif
#ifndef STRATA_COMP_ROW_IO
    const uint32_t dst = tmp + 2 * bf_tile_bytes;
#endif
    const bool rotate = id + 2 >= width_tiles;
    if (rotate) {
        const uint32_t p = read_word(pos, tmp);
        noc_async_read_page(p, cos_table, tmp);
        noc_async_read_page(p, sin_table, tmp + 128);
    }
#ifndef STRATA_RMS_CLOSE
    noc_async_read_page(id, x, src);
#endif
#ifndef STRATA_COMP_ROW_IO
    noc_async_read_page(at, cache, dst);
#endif
    noc_async_read_barrier();
#ifdef STRATA_RMS_CLOSE
    cb_wait_front(16, 1);
    const uint32_t src = get_read_ptr(16);
#endif
    invalidate_l1_cache();
    if (rotate) {
        // x @ J maps (a,b) to (-b,a). Round the two products as in the tiled path.
        auto data = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        const uint32_t start = (id + 2 - width_tiles) * 32;
        for (uint32_t c = 0; c < 32; c += 2) {
            const uint32_t j = offset(0, c);
            const float a = load_bf16(src, j);
            const float b = load_bf16(src, j + 1);
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t k = start + c + i;
                const uint32_t u = mhc_fixed::f32_to_bf16_rne((i ? b : a) * load_bf16(tmp, k));
                const uint32_t v = mhc_fixed::f32_to_bf16_rne((i ? a : -b) * load_bf16(tmp + 128, k));
                data[j + i] = mhc_fixed::f32_to_bf16_rne(
                    mhc_fixed::u32_to_f32(u << 16) + mhc_fixed::u32_to_f32(v << 16));
            }
        }
    }
#ifdef STRATA_COMP_ROW_IO
    write_face_rows(cache, at, src, row);
#else
    replace_row(cache, at, dst, src, row);
#endif
    noc_async_write_barrier();
#ifdef STRATA_RMS_CLOSE
    cb_pop_front(16, 1);
#endif
}
#endif
