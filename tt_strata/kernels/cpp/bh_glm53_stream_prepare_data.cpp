// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "bh_glm53_stream_prepare.h"
#include "bh_mhc_fixed.h"
#include "strata_store_done.h"

using namespace stream_prepare;

inline uint64_t worker_address(uint32_t xy, uint32_t offset) {
    return get_noc_addr(xy >> 16, xy & 0xffffu, offset);
}

inline void signal_workers(uint32_t offset, uint32_t semaphore, uint32_t xy_arg, uint32_t count) {
    noc_async_write_barrier();
    for (uint32_t j = 0; j < count; ++j) {
        noc_semaphore_inc(worker_address(get_arg_val<uint32_t>(xy_arg + j), offset), semaphore);
    }
    noc_async_atomic_barrier();
}

inline void broadcast_row(uint32_t source, uint32_t dest, uint32_t sem_id, uint32_t xy_arg) {
    for (uint32_t j = 0; j < parts; ++j) {
        noc_async_write(source, worker_address(get_arg_val<uint32_t>(xy_arg + j), dest), row_bytes);
    }
    signal_workers(get_semaphore(sem_id), 1, xy_arg, parts);
}

inline void wait_ready(uint32_t sem_id, uint32_t count) {
    auto semaphore = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    noc_semaphore_wait(semaphore, count);
    noc_semaphore_set(semaphore, 0);
    invalidate_l1_cache();
}

inline void zero_tile(uint32_t address) {
    const uint64_t zero = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t n = 0; n < bf_tile; n += MEM_ZEROS_SIZE) {
        noc_async_read(zero, address + n, MEM_ZEROS_SIZE < bf_tile - n ? MEM_ZEROS_SIZE : bf_tile - n);
    }
}

inline void copy_row(uint32_t source, uint32_t dest) {
    const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(source);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
#pragma GCC unroll 8
    for (uint32_t q = 0; q < 8; ++q) {
        out[q] = in[q];
    }
}

constexpr uint32_t last_row_word_offset = row_bytes - sizeof(uint32_t);

#if defined(STREAM_PROJECT_READ)
// Only the activation path runs here. The other data mover streams fn
// independently, so no weight read barrier separates input batches.
void kernel_main() {
    constexpr auto h_args = TensorAccessorArgs<0>();
    const auto hyper = TensorAccessor(h_args, get_arg_val<uint32_t>(0), bf_tile);
    const uint32_t start = get_arg_val<uint32_t>(1);
    constexpr uint32_t face = 4 * row_bytes, cb_packed = 2;
    cb_reserve_back(cb_hyper_rows, 1);
    const uint32_t rows = get_write_ptr(cb_hyper_rows);
    cb_reserve_back(cb_hyper, span);
    const uint32_t tiles = get_write_ptr(cb_hyper);
    for (uint32_t j = 0; j < span; ++j) {
        const uint64_t src = hyper.get_noc_addr(start + j);
        noc_async_read(src, rows + j * 2 * face, face);
        noc_async_read(src + 512, rows + j * 2 * face + face, face);
        zero_tile(tiles + j * bf_tile);
    }
    noc_async_read_barrier();

    // Match bh_mhc_proj_partial_reader: stream major, then width, for
    // both the square reduction and the 32 successive projection terms.
    cb_reserve_back(cb_packed, 1);
    const uint32_t packed = get_write_ptr(cb_packed);
    for (uint32_t t = 0; t < 4 * span; ++t) {
        const uint32_t src = rows + (t % span) * 2 * face + (t / span) * row_bytes;
        copy_row(src, packed + left_row(t));
        copy_row(src + face, packed + right_row(t));
    }
    strata::store_done(packed + right_row(4 * span - 1) + last_row_word_offset);
    cb_push_back(cb_packed, 1);
    for (uint32_t t = 0; t < 4 * span; t += 4) {
        if (t != 0) {
            cb_reserve_back(cb_hyper, 4);
        }
        const uint32_t dest = get_write_ptr(cb_hyper);
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t src = rows + ((t + k) % span) * 2 * face + (t / span) * row_bytes;
            copy_row(src, dest + k * bf_tile);
            copy_row(src + face, dest + k * bf_tile + 512);
        }
        strata::store_done(dest + 3 * bf_tile + right_row(0) + last_row_word_offset);
        cb_push_back(cb_hyper, 4);
    }
}
#elif defined(STREAM_WORKER_READ) || defined(STREAM_COLLAPSE_READ)
#if defined(STREAM_WORKER_READ)
// Interpose only on the included candidate reader. CB 1 is filled by
// NoC reads and has already passed the read barrier in that reader.
template <uint32_t cb, uint32_t pages>
FORCE_INLINE void push_projection_pages() {
    static_assert(cb == cb_hyper || cb == 1 || cb == 2 || cb == cb_one);
    if constexpr (cb == cb_hyper) {
        const uint32_t last_tile = get_write_ptr(cb) + (pages - 1) * bf_tile;
        strata::store_done(last_tile + right_row(0) + last_row_word_offset);
    } else if constexpr (cb == 2) {
        static_assert(pages == 1);
        constexpr uint32_t packed_rows = get_compile_time_arg_val(1) * get_compile_time_arg_val(2);
        static_assert(packed_rows > 0 && packed_rows <= 32);
        strata::store_done(get_write_ptr(cb) + right_row(packed_rows - 1) + last_row_word_offset);
    } else if constexpr (cb == cb_one) {
        static_assert(pages == 1);
        strata::store_done(get_write_ptr(cb) + bf_tile - sizeof(uint32_t));
    }
    cb_push_back(cb, pages);
}

#define kernel_main read_projection
#define cb_push_back(cb, pages) push_projection_pages<cb, pages>()
#include "bh_mhc_proj_partial_reader.cpp"
#undef cb_push_back
#undef kernel_main
#endif

void kernel_main() {
#if defined(STREAM_WORKER_READ)
    constexpr auto h_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    read_projection();

    const uint32_t start = get_arg_val<uint32_t>(2);
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(3), 64);
#else
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    const auto hyper = TensorAccessor(h_args, get_arg_val<uint32_t>(0), bf_tile);
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(1), 64);
    const uint32_t start = get_arg_val<uint32_t>(2);
    cb_reserve_back(cb_hyper, span);
    const uint32_t tiles = get_write_ptr(cb_hyper);
    for (uint32_t j = 0; j < span; ++j) {
        zero_tile(tiles + j * bf_tile);
    }
#endif
    cb_reserve_back(cb_gamma, 1);
    cb_reserve_back(cb_pre, 1);
    const uint32_t gamma_tile = get_write_ptr(cb_gamma);
    const uint32_t pre_tile = get_write_ptr(cb_pre);
    // The two lower faces of the gamma tile are free during the page reads.
    const uint32_t gamma_staging = gamma_tile + 1024;
    for (uint32_t j = 0; j < span; ++j) {
        noc_async_read_page(start + j, gamma, gamma_staging + j * 64);
    }
    zero_tile(pre_tile);
    noc_async_read_barrier();
    invalidate_l1_cache();
#if defined(STREAM_COLLAPSE_READ)
    // Source padding is unspecified. Overlay just rows 0..3 after the
    // zero reads finish, while the RISC packs gamma in another CB.
    for (uint32_t j = 0; j < span; ++j) {
        const uint64_t src = hyper.get_noc_addr(start + j);
        noc_async_read(src, tiles + j * bf_tile, 4 * row_bytes);
        noc_async_read(src + 512, tiles + j * bf_tile + 512, 4 * row_bytes);
    }
#endif
    for (uint32_t j = 0; j < span; ++j) {
        const uint32_t scale = gamma_staging + j * 64;
        copy_row(scale, gamma_tile + left_row(j));
        copy_row(scale + row_bytes, gamma_tile + right_row(j));
    }
    strata::store_done(gamma_tile + right_row(span - 1) + last_row_word_offset);
    cb_push_back(cb_gamma, 1);
#if defined(STREAM_COLLAPSE_READ)
    noc_async_read_barrier();
    cb_push_back(cb_hyper, span);
#endif

    wait_ready(pre_ready, 1);
    const uint32_t gates = get_write_ptr(cb_control) + pre_offset;
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pre_tile);
    const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(gates);
    out[0] = in[0];
    out[1] = in[1];
    strata::store_done(pre_tile + sizeof(uint32_t));
    cb_push_back(cb_pre, 1);

#if defined(STREAM_WORKER_READ)
    // The pre gate needs every projection, so CB 0 is free. Its rows
    // 4..31 are still zero. Rebuild one tile at a time from CB 4.
    constexpr uint32_t hyper_streams = 4;
    constexpr uint32_t hyper_face_bytes = hyper_streams * row_bytes;
    const uint32_t rows = get_write_ptr(cb_hyper_rows);
    for (uint32_t j = 0; j < span; ++j) {
        cb_reserve_back(cb_hyper, 1);
        const uint32_t tile = get_write_ptr(cb_hyper);
        const uint32_t raw = rows + j * 2 * hyper_face_bytes;
        for (uint32_t r = 0; r < hyper_streams; ++r) {
            copy_row(raw + r * row_bytes, tile + left_row(r));
            copy_row(raw + hyper_face_bytes + r * row_bytes, tile + right_row(r));
        }
        strata::store_done(tile + right_row(hyper_streams - 1) + last_row_word_offset);
        cb_push_back(cb_hyper, 1);
    }
#endif

    wait_ready(norm_ready, 1);
    cb_reserve_back(cb_inv, 1);
    const auto* inverse = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_write_ptr(cb_control) + inv_offset);
    const uint32_t inv_value = inverse[0];
    const uint32_t inv_addr = get_write_ptr(cb_inv);
    auto* inv_tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inv_addr);
    constexpr uint32_t filled_words = span * 16;
    constexpr uint32_t face_words = 16 * 16;
#pragma GCC unroll 8
    for (uint32_t w = 0; w < filled_words; ++w) {
        inv_tile[w] = inv_value;
        inv_tile[face_words + w] = inv_value;
    }
    strata::store_done(inv_addr + (face_words + filled_words - 1) * sizeof(uint32_t));
    cb_push_back(cb_inv, 1);
}
#elif defined(STREAM_WORKER_WRITE) || defined(STREAM_PROJECT_WRITE) || defined(STREAM_COLLAPSE_WRITE)
void kernel_main() {
#if defined(STREAM_PROJECT_WRITE)
    const uint32_t part = get_arg_val<uint32_t>(1);
    constexpr uint32_t fn_bytes = get_compile_time_arg_val(0);
    constexpr auto fn_args = TensorAccessorArgs<1>();
    const auto fn = TensorAccessor(fn_args, get_arg_val<uint32_t>(0), fn_bytes);
    constexpr uint32_t cb_fn = 1, group_args = 2;
    cb_reserve_back(cb_fn, 4 * span);
    const uint32_t weights = get_write_ptr(cb_fn);
    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t j = 0; j < span; ++j) {
            noc_async_read_tile(s * width_tiles + part * span + j, fn, weights + (s * span + j) * fn_bytes);
        }
    }
    cb_reserve_back(cb_one, 1);
    auto* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t j = 0; j < bf_tile / 4; ++j) {
        one[j] = 0x3f803f80u;
    }
    strata::store_done(one + bf_tile / 4 - 1);
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();
    cb_push_back(cb_fn, 4 * span);
#else
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), bf_tile);
    const uint32_t part = get_arg_val<uint32_t>(1);
    const uint32_t rms_core = get_arg_val<uint32_t>(2);
#if defined(STREAM_WORKER_WRITE)
    constexpr uint32_t group_args = 3;
#endif
#endif

    const uint32_t mail = get_write_ptr(cb_control);
#if !defined(STREAM_COLLAPSE_WRITE)
    cb_wait_front(cb_projection, 1);
    cb_wait_front(cb_square, 1);
    invalidate_l1_cache();
    const auto* partial = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_read_ptr(cb_projection));
    const uint32_t ssq = *reinterpret_cast<const tt_l1_ptr uint32_t*>(get_read_ptr(cb_square));
    for (uint32_t group = 0; group < groups; ++group) {
        uint32_t packet = mail + send_offset + group * row_bytes;
        auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packet);
        uint32_t i = group * 4;
        if (i >= 16) {
            i += 256 - 16;
        }
        row[0] = partial[i];
        row[1] = partial[i + 1];
        row[2] = partial[i + 2];
        row[3] = partial[i + 3];
        row[4] = ssq;
        strata::store_done(packet + 4 * sizeof(uint32_t));
        noc_async_write(packet, worker_address(get_arg_val<uint32_t>(group_args + group), mail + part * row_bytes),
                        row_bytes);
    }
    signal_workers(get_semaphore(projection_ready), 1, group_args, groups);
    cb_pop_front(cb_projection, 1);
    cb_pop_front(cb_square, 1);
#endif

#if !defined(STREAM_PROJECT_WRITE)
    // The split writer owns all eight pages until the final write
    // barrier. Start sending pairs as they arrive without recycling them.
#if defined(STREAM_COLLAPSE_WRITE)
#define STREAM_COLLAPSE_SLOTS span
#else
#define STREAM_COLLAPSE_SLOTS collapse_pages
#endif
    cb_reserve_back(cb_local, 1);
    const uint32_t local = get_write_ptr(cb_local);
    for (uint32_t j = 0; j < span; j += collapse_pages) {
#if defined(STREAM_COLLAPSE_WRITE)
        const uint32_t offset = j;
        cb_wait_front(cb_collapsed, offset + collapse_pages);
        const uint32_t collapsed = get_read_ptr(cb_collapsed) + offset * bf_tile;
#else
        cb_wait_front(cb_collapsed, collapse_pages);
        const uint32_t collapsed = get_read_ptr(cb_collapsed);
#endif
        invalidate_l1_cache();
        for (uint32_t page = 0; page < collapse_pages; ++page) {
            const uint32_t tile = collapsed + page * bf_tile;
            const uint32_t row = j + page;
            const uint32_t global = part * span + row;
            copy_row(tile, local + left_row(row));
            copy_row(tile + 512, local + right_row(row));
            noc_async_write(tile, worker_address(rms_core, mail + control_bytes + left_row(global)), row_bytes);
            noc_async_write(tile + 512, worker_address(rms_core, mail + control_bytes + right_row(global)), row_bytes);
        }
#if defined(STREAM_COLLAPSE_WRITE)
        if (offset + collapse_pages == span) {
            noc_async_write_barrier();
            cb_pop_front(cb_collapsed, span);
        }
#else
        noc_async_write_barrier();
        cb_pop_front(cb_collapsed, collapse_pages);
#endif
    }
    strata::store_done(local + right_row(span - 1) + last_row_word_offset);
    cb_push_back(cb_local, 1);
    noc_semaphore_inc(worker_address(rms_core, get_semaphore(norm_ready)), 1);
    noc_async_atomic_barrier();

    // The collapsed pages can now stage the padded output.
    const uint32_t staging = get_read_ptr(cb_collapsed);
    for (uint32_t page = 0; page < STREAM_COLLAPSE_SLOTS; ++page) {
        zero_tile(staging + page * bf_tile);
    }
    noc_async_read_barrier();
    cb_wait_front(cb_normalized, 1);
    invalidate_l1_cache();
    const uint32_t normalized = get_read_ptr(cb_normalized);
    for (uint32_t j = 0; j < span; j += STREAM_COLLAPSE_SLOTS) {
        for (uint32_t page = 0; page < STREAM_COLLAPSE_SLOTS; ++page) {
            const uint32_t row = j + page;
            const uint32_t tile = staging + page * bf_tile;
            copy_row(normalized + left_row(row), tile);
            copy_row(normalized + right_row(row), tile + 512);
            strata::store_done(tile + right_row(0) + last_row_word_offset);
            noc_async_write_page(part * span + row, out, tile);
        }
        noc_async_write_barrier();
    }
    cb_pop_front(cb_normalized, 1);
#undef STREAM_COLLAPSE_SLOTS
#endif
}
#elif defined(STREAM_GATE)
using namespace mhc_fixed;

inline void scale4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t eps) {
    int shift;
    const uint32_t inv = q29_div_recip(a + b + c + d + eps, shift);
    a = (static_cast<uint64_t>(a) * inv) >> shift;
    b = (static_cast<uint64_t>(b) * inv) >> shift;
    c = (static_cast<uint64_t>(c) * inv) >> shift;
    d = (static_cast<uint64_t>(d) * inv) >> shift;
}

void kernel_main() {
    constexpr uint32_t rms_bits = get_compile_time_arg_val(0);
    constexpr auto params_args = TensorAccessorArgs<1>();
    constexpr auto post_args = TensorAccessorArgs<params_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr uint32_t iters = 20;
    constexpr uint32_t gate_width = 4;

    const auto params = TensorAccessor(params_args, get_arg_val<uint32_t>(0), 128);
    const uint32_t post_addr = get_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_arg_val<uint32_t>(2);
    const uint32_t group = get_arg_val<uint32_t>(3);
    const uint32_t comb_core = get_arg_val<uint32_t>(4);
    constexpr uint32_t worker_args = 5;

    const uint32_t mail = get_write_ptr(cb_control);
    cb_reserve_back(cb_norm_scratch, 1);
    const uint32_t gate_tile = get_write_ptr(cb_norm_scratch);
    noc_async_read_page(0, params, mail + params_offset);
    if (group == 1 || group == 2) {
        zero_tile(gate_tile);
    }
    noc_async_read_barrier();
    wait_ready(projection_ready, parts);

    const auto* p = reinterpret_cast<const tt_l1_ptr float*>(mail + params_offset);
    const auto* gathered = reinterpret_cast<const tt_l1_ptr float*>(mail);
    float vals[4] = {gathered[0], gathered[1], gathered[2], gathered[3]};
    float ssq = gathered[4];
    for (uint32_t j = 1; j < parts; ++j) {
        const auto* row = gathered + j * 8;
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) {
            vals[c] += row[c];
        }
        ssq += row[4];
    }
    const float inv = fast_rsqrtf(ssq * (1.0f / 16384.0f) + u32_to_f32(rms_bits));
    const uint32_t scale_idx = group < 2 ? group : 2;
    const float scale = p[24 + scale_idx] * inv;
    const float eps = p[27];
#pragma GCC unroll 4
    for (uint32_t c = 0; c < 4; ++c) {
        vals[c] = vals[c] * scale + p[group * 4 + c];
    }
    if (group == 0) {
        auto* pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mail + pre_offset);
        for (uint32_t i = 0; i < gate_width; ++i) {
            pre[i] = f32_to_bf16_rne(fast_sigmoid(vals[i]) + eps);
        }
        strata::store_done((mail + pre_offset + (gate_width - 1) * sizeof(uint16_t)) & ~3u);
        broadcast_row(mail + pre_offset, mail + pre_offset, pre_ready, worker_args);
        return;
    }
    auto* gate = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gate_tile);
    if (group == 1) {
        const auto post = TensorAccessor(post_args, post_addr, bf_tile);
        for (uint32_t i = 0; i < gate_width; ++i) {
            gate[i * 16] = f32_to_bf16_rne(2.0f * fast_sigmoid(vals[i]));
        }
        strata::store_done(gate_tile + (gate_width - 1) * row_bytes);
        noc_async_write_page(0, post, gate_tile);
        noc_async_write_barrier();
        return;
    }

    constexpr float q29 = 536870912.0f;
    const uint32_t eps_q = static_cast<uint32_t>(eps * q29 + 0.5f);
    float mx = -1e30f;
    for (uint32_t i = 0; i < 4; ++i) {
        if (vals[i] > mx) {
            mx = vals[i];
        }
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < 4; ++i) {
        vals[i] = fast_expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv_sum = q29 / sum;
    const uint32_t row_offset = rows_offset + (group - 2) * row_bytes;
    auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mail + row_offset);
    for (uint32_t i = 0; i < gate_width; ++i) {
        row[i] = static_cast<uint32_t>(vals[i] * inv_sum + 0.5f) + eps_q;
    }
    if (group != 2) {
        strata::store_done(mail + row_offset + (gate_width - 1) * sizeof(uint32_t));
        noc_async_write(mail + row_offset, worker_address(comb_core, mail + row_offset), row_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(worker_address(comb_core, get_semaphore(rows_ready)), 1);
        noc_async_atomic_barrier();
        return;
    }

    wait_ready(rows_ready, 3);
    uint32_t m[4][4];
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        const auto* source = reinterpret_cast<const tt_l1_ptr uint32_t*>(mail + rows_offset + r * row_bytes);
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) {
            m[r][c] = source[c];
        }
    }
    for (uint32_t it = 0; it < iters; ++it) {
        if (it != 0) {
#pragma GCC unroll 4
            for (uint32_t r = 0; r < 4; ++r) {
                scale4(m[r][0], m[r][1], m[r][2], m[r][3], eps_q);
            }
        }
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 4; ++c) {
            scale4(m[0][c], m[1][c], m[2][c], m[3][c], eps_q);
        }
    }
    for (uint32_t r = 0; r < gate_width; ++r) {
        for (uint32_t c = 0; c < gate_width; ++c) {
            gate[r * 16 + c] = q29_to_bf16_rne(m[c][r]);
        }
    }

    const auto comb = TensorAccessor(comb_args, comb_addr, bf_tile);
    strata::store_done((gate_tile + (gate_width - 1) * (row_bytes + sizeof(uint16_t))) & ~3u);
    noc_async_write_page(0, comb, gate_tile);
    noc_async_write_barrier();
}
#elif defined(STREAM_RMS_READ)
void kernel_main() {
    cb_reserve_back(cb_one, 1);
    const uint32_t one_addr = get_write_ptr(cb_one);
    auto* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
    for (uint32_t i = 0; i < bf_tile / 4; ++i) {
        one[i] = 0x3f803f80u;
    }
    strata::store_done(one_addr + bf_tile - sizeof(uint32_t));
    cb_push_back(cb_one, 1);
    cb_reserve_back(cb_mail, 4);
    wait_ready(norm_ready, parts);
    cb_push_back(cb_mail, 4);
}
#elif defined(STREAM_RMS_WRITE)
void kernel_main() {
    cb_wait_front(cb_rms_inv, 1);
    invalidate_l1_cache();
    const uint32_t source = get_read_ptr(cb_rms_inv);
    const uint32_t mail = get_write_ptr(cb_control);
    broadcast_row(source, mail + inv_offset, norm_ready, 0);
    cb_pop_front(cb_rms_inv, 1);
}
#endif
