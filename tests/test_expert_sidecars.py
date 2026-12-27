# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Load tiny expert images written by the production packers."""

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tests.test_wave2_cpu import upstream_loader
from tt_strata.packers import pack_deepseek_v41 as deepseek, pack_ling32_flash as ling


@pytest.fixture(scope="module")
def packing_library(tmp_path_factory):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler required by the DeepSeek and Ling packers")
    source = Path(deepseek.__file__).with_name("_strata_fast_ldlq.c")
    library = tmp_path_factory.mktemp("g128-packer") / "packer.so"
    subprocess.run([cc, "-O2", "-std=c11", "-shared", "-fPIC", str(source), "-lm", "-o", str(library)], check=True)
    return library


def read_header(prefix, suffix="bh_ep4"):
    return json.loads(Path(f"{prefix}.{suffix}.json").read_text())


def bank_metadata(binary, header, name):
    item = header["tensors"][name]
    return np.memmap(binary, mode="r", dtype=np.uint8, shape=tuple(item["shape"]), offset=item["off"])


def assert_ep_load(prefix, header, *, group_size):
    with upstream_loader() as (loader, device, _):
        packed = loader.pack_layer_from_mixed_store(device, prefix, H=header["H"], I=header["I"], E=header["E"],
                                                   chips=header["chips"], gu_ps=header["gu_ps"],
                                                   dn_cpb=header["dn_cpb"], alloc_inv_sxd=False)
    assert packed["group_size"] == group_size
    for part in ("gu_meta", "dn_meta"):
        expected = bank_metadata(Path(f"{prefix}.bh_ep{header['chips']}.bin"), header, part)
        actual = packed[part].numpy()
        np.testing.assert_array_equal(actual, expected[0] if header["chips"] == 1 else expected)
    return packed


def test_ling_count_sidecar_from_packer(tmp_path, monkeypatch, caplog, packing_library):
    h, i, experts, layer = 512, 512, 4, 5  # Ling uses different codecs on GU and DN in layer 5.
    for name, value in (("H_DIM", h), ("I_MOE", i), ("E_TOT", experts), ("DN_CPB", 2)):
        monkeypatch.setattr(ling, name, value)
    tensors = {}
    for e in range(experts):
        root = f"model.layers.{layer}.mlp.experts.{e}."
        for projection, rows, cols in (("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)):
            tensors[root + projection + ".weight"] = torch.full((rows, cols), 56, dtype=torch.uint8)
            tensors[root + projection + ".weight_scale_inv"] = torch.ones(rows // 128, cols // 128)
    shard = tmp_path / "tiny.safetensors"
    save_file(tensors, str(shard))
    ling.pack_moe_layer(layer, {shard.name: shard}, dict.fromkeys(tensors, shard.name), tmp_path,
                        ling._load_lib(packing_library), ling._fp8_e4m3_lut(), workers=1)
    prefix = tmp_path / "experts/layer_05.mckp"
    header = read_header(prefix)
    assert header["codecs"] == {"gu": {"4": experts}, "dn": {"2": experts}}
    assert not assert_ep_load(prefix, header, group_size=128)["is_bfp4_only"]
    assert not caplog.records


def test_deepseek_count_sidecar_from_packer(tmp_path, caplog, packing_library):
    h, i, experts, layer = 512, 512, 12, 0
    tensors = {}
    for e in range(experts):
        root = f"layers.{layer}.ffn.experts.{e}."
        for projection, rows, cols in (("w1", i, h), ("w3", i, h), ("w2", h, i)):
            tensors[root + projection + ".weight"] = torch.full((rows, cols // 2), 0x42, dtype=torch.uint8)
            tensors[root + projection + ".scale"] = torch.full((rows, cols // 32), 127, dtype=torch.uint8)
    shard = tmp_path / "tiny.safetensors"
    save_file(tensors, str(shard))

    class IMatrix:
        def read(self, key):
            if key.endswith(".counts"):
                return np.full((experts, 1), 128, dtype=np.float32)
            if key.endswith(".in_sum2"):
                return np.full((experts, h), 128, dtype=np.float32)
            return np.zeros((experts, h), dtype=np.float32)

    (tmp_path / "experts").mkdir()
    deepseek.pack_layer_v2(layer, shard, tmp_path, deepseek._load_ldlq_lib(packing_library), IMatrix(),
                           np.repeat([2, 3, 4], 4), np.repeat([4, 2], [4, 8]),
                           H=h, I=i, E=experts, gu_ps=2, dn_cpb=2, workers=1)
    prefix = tmp_path / "experts/layer_00.mckp"
    header = read_header(prefix)
    assert header["codecs"] == {"gu": {"2": 4, "3": 4, "4": 4}, "dn": {"2": 8, "3": 0, "4": 4}}
    assert not assert_ep_load(prefix, header, group_size=128)["is_bfp4_only"]
    assert not caplog.records

    # Optional declarations cannot invalidate an otherwise usable EP image.
    header.pop("codecs")
    Path(f"{prefix}.bh_ep4.json").write_text(json.dumps(header))
    manifest = Path(f"{prefix}.json")
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "records": [{"e": 0, "codec": "legacy"}]}))
    assert not assert_ep_load(prefix, header, group_size=128)["is_bfp4_only"]
    assert "unrecognized expert record list" in caplog.text
