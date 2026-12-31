# SPDX-License-Identifier: Apache-2.0
"""Traceable position metadata and compressed KV pooling for Blackhole V4."""
from ._source import load_cpp, path_in_use
from .bh_fast_aux import _cb


def _launch(role, tensors, constants, workers, scratch_tiles, *, row_io=False):
    import ttnn

    grid = tensors[0].device().compute_with_storage_grid_size()
    if workers > grid.x * grid.y:
        raise ValueError("compressed decode needs more workers than the device grid")
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(workers)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    addresses = [t.buffer_address() for t in tensors]
    args = ttnn.RuntimeArgs()
    for i, c in enumerate(coords):
        args[c.x][c.y] = [i, *addresses]
    ct = constants + [x for t in tensors for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    kernel = ttnn.KernelDescriptor(
        kernel_source=("#define STRATA_COMP_ROW_IO 1\n" if row_io else "")
                      + load_cpp("bh_compressed.cpp", role, experimental=row_io or role == "V4_JOINED"),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores, compile_time_args=ct, runtime_args=args, config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = _cb(cores, 0, ttnn.bfloat16, 2048, scratch_tiles)
    # Joined K and gate share an accessor base and have distinct tile offsets.
    if role == "V4_JOINED":
        tensors = list({id(t): t for t in tensors}.values())
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch], semaphores=[]))


def position_inputs(inputs):
    """Fill existing trace buffers from the one dynamic position word."""
    _launch("V4_WINDOW", [inputs.pos, inputs.window_mask, inputs.kv_row, inputs.first],
            [inputs.window, inputs.span], inputs.span // 32, 3)
    for rate, capacity, most in inputs.caps:
        group = inputs.groups[rate]
        workers = min(capacity // 32, 32)
        _launch("V4_GROUP", [inputs.pos, group.mask, group.row, group.rope, group.tail_row],
                [rate, capacity, most, int(rate == inputs.overlap), workers], workers, 3)


def update_pool(tail, key, gate, group, ape, *, row_io=False, joined=False):
    """One core owns each 32-column stripe across the full tail and both halves."""
    import ttnn

    halves = 2 if tail.overlap else 1
    if tail.width != 512 * halves or not 1 < tail.rate <= 128:
        raise ValueError(f"unsupported compressor shape {tail.width}, rate {tail.rate}")
    tiles = [key, gate, *tail.pages]
    if ape is not None:
        tiles.append(ape)
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
           or t.shape[-1] != (2 * tail.width if joined and i < 2 else tail.width)
           for i, t in enumerate(tiles)):
        raise ValueError("compressed decode requires interleaved BF16 tiles")
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, tail.dev, ttnn.L1_MEMORY_CONFIG,
    )
    # One control tile, one output, two incoming rows, two tails and optional APE.
    pages = 2 + 2 * halves + 2 * (tail.rows // 32) * halves
    if ape is not None:
        pages += ((tail.rate + 31) // 32) * halves
    if row_io:
        path_in_use("STRATA_I4_COMP_ROWS")
    _launch("V4_JOINED" if joined else "V4_POOL", [group.tail_row, group.rope, out, *tiles],
            [tail.rate, halves, int(ape is not None)], 16, pages, row_io=row_io)
    return out


def compress_joined(attn, group, joined, *, row_io=False):
    """Update both tails. Only a closing position may consume the pooled row."""
    import ttnn
    from .bh_fast_aux import decode_norms

    pooled = update_pool(attn.decode_tail, joined, joined, group, attn.comp_ape_dev, joined=True, row_io=row_io)
    ttnn.deallocate(joined)
    decode_norms(pooled, [(512, attn.comp_norm_w)], attn.eps, closing=(attn, group), row_io=row_io)
    ttnn.deallocate(pooled)


def rotate_write(attn, group, src, cache, *, row_io=False):
    """Apply trailing-64 RoPE and replace a row in the identity-mapped paged cache."""
    import ttnn

    width = int(cache.shape[-1])
    if (width not in (128, 512) or src.shape[-1] != width or src.dtype != ttnn.bfloat16
            or src.layout != ttnn.TILE_LAYOUT or src.is_sharded() or attn.R != 64):
        raise ValueError("compressed RoPE requires interleaved 128- or 512-wide BF16 rows")
    _launch("V4_ROPE_WRITE", [group.row, group.rope, src, attn.cos_c_rm, attn.sin_c_rm, cache],
            [width // 32, attn.max_comp], width // 32, 3, row_io=row_io)
    ttnn.deallocate(src)
