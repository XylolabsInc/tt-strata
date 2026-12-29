# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host buffers for serial decode, where each step reads the previous result."""

import os

from tt_strata.kernels._source import path_in_use


def _replicated_inputs(device, chips, ids_width, ple, index):
    import torch
    import ttnn

    mapper = ttnn.ReplicateTensorToMesh(device)
    tensors = []
    tokens = []
    positions = []
    fields = [((1, ids_width), tokens, torch.uint32, ttnn.uint32)]
    if ple:
        fields.append(((1, 8), tokens, torch.uint32, ttnn.uint32))
    fields.append(((1,), positions, torch.int32, ttnn.int32))
    if index:
        fields.append(((1, 1), positions, torch.uint32, ttnn.uint32))

    for shape, values, dtype, target in fields:
        src = torch.zeros(shape, dtype=dtype)
        host = ttnn.from_torch(
            src, dtype=target, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper,
        )
        # Some TTNN builds or dtype conversions copy the replicas. Prove
        # every replica still borrows the source before mutating it in place.
        view = src.numpy().reshape(-1)
        view[0] = 17
        shards = ttnn.get_device_tensors(host)
        if len(shards) != chips or any(
            int(ttnn.to_torch(shard).reshape(-1)[0]) != 17 for shard in shards
        ):
            return None
        values.append(view)
        tensors.append(host)
    return tuple(tensors), tokens, positions


def cached_decode_inputs(owner, token, pos, *, ids_width=32, ple=False, index=True):
    """Return host-only replicas or None to use the original conversion path.

    Use solely on a runner whose output read completes before its next step.
    The caller copies the returned tensors into its fixed trace inputs.
    """
    if os.getenv("STRATA_REUSE_TRACE_INPUTS") != "1" or owner.chips != 4:
        return None
    key = (id(owner.device), ids_width, ple, index)
    if getattr(owner, "_trace_host_key", None) != key:
        try:
            cache = _replicated_inputs(owner.device, owner.chips, ids_width, ple, index)
        except (AttributeError, RuntimeError, TypeError):
            # Older releases may lack uint32 tensors or per-replica inspection.
            cache = None
        owner._trace_host_inputs = cache
        owner._trace_host_key = key
    if owner._trace_host_inputs is None:
        return None
    path_in_use("STRATA_REUSE_TRACE_INPUTS")
    tensors, tokens, positions = owner._trace_host_inputs
    for view in tokens:
        view[0] = token
    for view in positions:
        view[0] = pos
    return tensors
