# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Weights reach the chips from ordinary memory, not from a mapped file."""

import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.kernels.host_memory import WeightsFile, check_not_mapped

RUNNERS = Path(__file__).parents[1] / "tt_strata/runners"


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/maps")
def test_weights_file_returns_copies(tmp_path):
    path = tmp_path / "w.safetensors"
    want = torch.arange(1 << 20, dtype=torch.int32).reshape(1024, 1024)
    save_file({"w": want}, path)
    copied = WeightsFile(path).get_tensor("w")
    check_not_mapped(copied, "w")
    assert torch.equal(copied, want)
    with safe_open(str(path), framework="pt") as f:
        mapped = f.get_tensor("w")
        with pytest.raises(RuntimeError, match="w.safetensors"):
            check_not_mapped(mapped, "w")


def test_check_reads_the_mapping_table(tmp_path):
    t = torch.zeros(4)
    p = t.data_ptr()
    maps = tmp_path / "maps"
    maps.write_text(f"{p:x}-{p + 64:x} rw-p 00000000 00:00 0\n")
    check_not_mapped(t, "t", maps)
    maps.write_text(f"{p:x}-{p + 64:x} rw-p 00000000 08:01 42   /data/my weights.safetensors\n")
    with pytest.raises(RuntimeError, match="/data/my weights.safetensors"):
        check_not_mapped(t, "t", maps)
    check_not_mapped(t, "t", tmp_path / "missing")


def test_runners_read_tensors_through_weights_file():
    direct = [p.name for p in sorted(RUNNERS.glob("*_runner.py")) if "safe_open" in p.read_text()]
    assert direct == []
