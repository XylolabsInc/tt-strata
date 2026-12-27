# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Lookup in interleaved Q8_G32 embedding pages, emitting BF16 tiles."""

import torch

from ._source import load_cpp
from .host_memory import check_not_mapped


def read_embedding(handle, keys, key, shape, *, prefer_raw=False):
    code_key, scale_key = key + ".q8", key + ".q8_s"
    if (not prefer_raw or key not in keys) and (code_key in keys or scale_key in keys):
        if code_key not in keys or scale_key not in keys:
            error = "missing Q8 codes or scales"
        else:
            codes, scales = handle.get_tensor(code_key), handle.get_tensor(scale_key)
            vocab, hidden = shape
            if hidden % 32 or codes.shape != shape or scales.shape != (vocab, hidden // 32):
                error = f"unexpected Q8 table shape for {shape}"
            elif codes.dtype != torch.int8 or not scales.is_floating_point():
                error = "expected int8 codes and floating-point scales"
            elif not torch.isfinite(scales).all().item():
                error = "non-finite Q8 scale"
            else:
                return codes, scales
        if key not in keys:
            raise ValueError(f"{error} in {key}")

    raw = handle.get_tensor(key)
    if raw.shape != shape:
        raise ValueError(f"expected embedding shape {shape} for {key}, got {tuple(raw.shape)}")
    return raw


def packed_embedding_pair(source):
    if isinstance(source, tuple):
        codes, scales = source
        if scales.dtype == torch.bfloat16 and codes.amin().item() >= -127:
            return source
    return None


def unpack_q8_g32(codes, scales):
    shape = codes.shape
    groups = codes.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    return (groups * scales.float().unsqueeze(-1)).reshape(shape).to(torch.bfloat16).contiguous()


def unpack_embedding(source):
    return unpack_q8_g32(*source) if isinstance(source, tuple) else source


class PackedEmbedding:
    def __init__(self, dev, pair, *, chips, shard_dim):
        import ttnn

        codes, scales = pair
        self.dev = dev
        self.hidden = codes.shape[-1] // (chips if shard_dim == 1 else 1)
        if self.hidden % 128:
            raise ValueError("packed embedding shards require a multiple of 128 columns")
        self.programs = {}
        kw = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if chips > 1:
            kw["mesh_mapper"] = (
                ttnn.ReplicateTensorToMesh(dev) if shard_dim is None else ttnn.ShardTensorToMesh(dev, dim=shard_dim)
            )
        codes, scales = codes.contiguous(), scales.contiguous()
        check_not_mapped(codes, "the packed token table")
        check_not_mapped(scales, "the scales of the packed token table")
        self.codes = ttnn.from_torch(codes.view(torch.uint32), **kw)
        self.scales = ttnn.from_torch(scales.view(torch.uint32), **kw)

    def lookup(self, ids, *, rows=None, output_rows=None, decode=False):
        """Write rows from one ID page, with the option to expose its final tile's padding."""
        import ttnn

        id_count = int(ids.shape[-1])
        rows = id_count if rows is None else rows
        output_rows = rows if output_rows is None else output_rows
        if not 0 < rows <= id_count or not rows <= output_rows <= (rows + 31) // 32 * 32:
            raise ValueError("lookup and output rows must fit the ID page and its output tiles")
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, output_rows, self.hidden]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
            self.dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        tensors = [ids, self.codes, self.scales, out]
        addrs = [t.buffer_address() for t in tensors]
        tiles = 1 if decode or rows == 1 else 4
        key = (rows, id_count, tiles)
        program = self.programs.get(key)
        if program is None:
            program = self._program(tensors, addrs, rows, tiles)
            self.programs[key] = program
        else:
            program.kernels[0].common_runtime_args = addrs
        return ttnn.generic_op(tensors, program)

    def _program(self, tensors, addrs, rows, tiles):
        import ttnn

        groups = self.hidden // 32
        work = ((rows + 31) // 32) * (groups // tiles)
        grid = self.dev.compute_with_storage_grid_size()
        workers = min(work, grid.x * grid.y)
        rt = ttnn.RuntimeArgs()
        ranges = []
        for i in range(workers):
            x, y = i % grid.x, i // grid.x
            core = ttnn.CoreCoord(x, y)
            ranges.append(ttnn.CoreRange(core, core))
            rt[x][y] = [i * work // workers, (i + 1) * work // workers]
        cores = ttnn.CoreRangeSet(ranges)
        ct = [groups, rows, tiles]
        for t in tensors:
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        code_bytes = max(64, tiles * 32)
        scratch = 128 + min(rows, 32) * (code_bytes + 64) + tiles * 2048
        return ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=load_cpp("q8_embedding.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores, compile_time_args=ct, runtime_args=rt, common_runtime_args=addrs,
                config=ttnn.ReaderConfigDescriptor(),
            )],
            semaphores=[],
            cbs=[ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
            ])],
        )
