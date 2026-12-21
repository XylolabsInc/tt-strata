# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only checks for serial trace input reuse."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tt_strata.runners.trace_inputs import cached_decode_inputs


def _owner():
    return SimpleNamespace(chips=4, device=object())


def _mock_tt(monkeypatch, copy_rank=None):
    calls = []

    def convert(tensor, *, dtype, layout, mesh_mapper):
        assert dtype == tensor.dtype
        calls.append(tensor.shape)
        return [tensor.clone() if r == copy_rank else tensor for r in range(4)]

    monkeypatch.setenv("STRATA_REUSE_TRACE_INPUTS", "1")
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(
        ReplicateTensorToMesh=lambda device: device, ROW_MAJOR_LAYOUT=0,
        uint32=torch.uint32, int32=torch.int32, from_torch=convert,
        get_device_tensors=lambda shards: shards, to_torch=torch.clone,
    ))
    return calls


def test_disabled_and_other_meshes(monkeypatch):
    owner = _owner()
    calls = _mock_tt(monkeypatch)
    monkeypatch.delenv("STRATA_REUSE_TRACE_INPUTS")
    assert cached_decode_inputs(owner, 1, 2) is None
    monkeypatch.setenv("STRATA_REUSE_TRACE_INPUTS", "1")
    owner.chips = 2
    assert cached_decode_inputs(owner, 1, 2) is None
    assert not calls


def test_one_copied_replica_disables_reuse(monkeypatch):
    calls = _mock_tt(monkeypatch, copy_rank=3)
    owner = _owner()
    for token in (10, 25):
        assert cached_decode_inputs(owner, token, 2) is None
    assert len(calls) == 1


@pytest.mark.parametrize("kw,widths", [
    ({}, [32, 1, 1]),
    ({"ple": True}, [32, 8, 1, 1]),
    ({"index": False}, [32, 1]),
    ({"ids_width": 1}, [1, 1, 1]),
])
def test_replicas_and_zero_padding(monkeypatch, kw, widths):
    calls = _mock_tt(monkeypatch)
    owner = _owner()
    buffers = cached_decode_inputs(owner, 1, 2, **kw)
    for token, pos in [(234567, 4223), (0, 0)]:
        assert cached_decode_inputs(owner, token, pos, **kw) is buffers
        for i, shards in enumerate(buffers):
            value = token if i == 0 or (i == 1 and kw.get("ple")) else pos
            for shard in shards:
                assert shard.flatten().tolist() == [value] + [0] * (widths[i] - 1)
    assert len(calls) == len(widths)
    owner.device = object()
    assert cached_decode_inputs(owner, 0, 0, **kw) is not buffers
