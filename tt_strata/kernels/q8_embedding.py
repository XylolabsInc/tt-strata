# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Lookup in interleaved Q8_G32 embedding pages, emitting BF16 tiles."""

import torch

from ._source import load_cpp


def packed_embedding_pair(handle, keys, key, shape):
    code_key, scale_key = key + ".q8", key + ".q8_s"
    if code_key not in keys or scale_key not in keys:
        return None
    codes, scales = handle.get_tensor(code_key), handle.get_tensor(scale_key)
    vocab, hidden = shape
    if (
        hidden % 32 or codes.dtype != torch.int8 or codes.shape != (vocab, hidden)
        or scales.dtype != torch.bfloat16 or scales.shape != (vocab, hidden // 32)
        or codes.amin().item() < -127 or not torch.isfinite(scales).all().item()
    ):
        return None
    return codes, scales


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
        self.codes = ttnn.from_torch(codes.contiguous().view(torch.uint32), **kw)
        self.scales = ttnn.from_torch(scales.contiguous().view(torch.uint32), **kw)

    def lookup(self, ids, *, rows=None, output_rows=None):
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
        key = (rows, id_count)
        program = self.programs.get(key)
        if program is None:
            program = self._program(tensors, addrs, rows)
            self.programs[key] = program
        else:
            program.kernels[0].common_runtime_args = addrs
        return ttnn.generic_op(tensors, program)

    def _program(self, tensors, addrs, rows):
        import ttnn

        groups = self.hidden // 32
        tiles = 1 if rows == 1 else 4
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
        scratch = 2304 if rows == 1 else 14464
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
