# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest
import torch

from tests.test_wave2_cpu import upstream_loader
from tt_strata.kernels.strata_moe_tp4i import check_sidecar_size, validate_tp4i_shape
from tt_strata.packers.pack_glm53_mckp import codes_to_bytes
from tt_strata.runners import expert_sharding, glm53_runner


def _mixed_codes(prefix, *, checksum=False, padding=b"", size=256):
    hidden = intermediate = size
    gu = 2 * hidden * intermediate
    down = hidden * intermediate
    lens = [gu // 4, gu // 32, down // 4, down // 32]
    payload = bytes(range(256)) * (4 * sum(lens) // 256)
    meta = dict(H=hidden, I=intermediate, E=4, bytes=len(payload),
                records=[dict(e=e, codec=2, off=e * sum(lens), lens=lens) for e in range(4)])
    if checksum:
        meta["codes_sha256"] = sha256(payload).hexdigest()
    Path(f"{prefix}.json").write_text(json.dumps(meta))
    Path(f"{prefix}.bin").write_bytes(payload + padding)


@pytest.mark.parametrize("checksum", (False, True))
@pytest.mark.parametrize("chips", (1, 4))
def test_v012_codes_store_with_a_binary_tail_loads(tmp_path, checksum, chips):
    prefix = tmp_path / "layer.mckp"
    _mixed_codes(prefix, checksum=checksum, padding=b"legacy alignment")
    with upstream_loader() as (sm, dev, tt):
        packed = sm.pack_layer_from_mixed_store(dev, prefix, H=256, I=256, E=4, chips=chips, alloc_inv_sxd=False)
    assert packed["chips"] == chips
    assert tt.from_torch.call_count == 4


@pytest.mark.parametrize("has_bytes", (False, True))
def test_tp4i_codes_selection_accepts_optional_size_and_padding(tmp_path, has_bytes):
    prefix = tmp_path / "layer.mckp"
    shape = validate_tp4i_shape(4096, 2048, 4, 4, dn_cpb=10)
    meta = dict(H=4096, I=2048, E=4,
                records=[dict(e=e, codec=2, off=4 * e, lens=[1, 1, 1, 1]) for e in range(4)])
    if has_bytes:
        meta["bytes"] = 16
    Path(f"{prefix}.json").write_text(json.dumps(meta))
    payload = Path(f"{prefix}.bin")
    payload.write_bytes(bytes(20))
    assert expert_sharding.tp4i_source(prefix, shape) == "mckp"
    payload.write_bytes(bytes(15))
    with pytest.raises(ValueError, match="binary ends before the last record"):
        expert_sharding.tp4i_source(prefix, shape)


def test_glm_ep_accepts_a_standalone_image(tmp_path):
    prefix = tmp_path / "layer.mckp"
    Path(f"{prefix}.bh_ep4.json").write_text(json.dumps(dict(H=4096, I=2048, E=288, chips=4)))
    Path(f"{prefix}.bh_ep4.bin").touch()
    store = SimpleNamespace(cfg=dict(hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=288,
                                     mlp_layer_types=["sparse"]), expert_prefix=lambda _: prefix)
    glm53_runner.validate_expert_sharding(store, 4, "ep", [0])


@pytest.mark.parametrize("start", (-1, 3))
def test_sidecar_rejects_negative_and_overlapping_ranges(tmp_path, start):
    payload = tmp_path / "layer.bh_ep4.bin"
    payload.write_bytes(bytes(16))
    names = ("gu", "gu_meta", "dn", "dn_meta")
    meta = {"tensors": {name: dict(off=4 * i, nbytes=4, shape=[4]) for i, name in enumerate(names)}}
    meta["tensors"]["gu_meta"]["off"] = start
    with pytest.raises(ValueError, match="gu_meta byte range" if start < 0 else "overlapping gu_meta byte range"):
        check_sidecar_size(payload, meta)


def test_ep_loader_reports_rejected_images_before_using_codes(tmp_path, capsys):
    prefix = tmp_path / "layer.mckp"
    _mixed_codes(prefix, checksum=True)
    Path(f"{prefix}.bh_ep4.json").write_text(json.dumps(dict(H=256, I=256, E=4, banks=8, chips=4)))
    Path(f"{prefix}.bh_ep4.bin").touch()
    with upstream_loader() as (sm, dev, tt):
        packed = sm.pack_layer_from_mixed_store(dev, prefix, H=256, I=256, E=4, chips=4, alloc_inv_sxd=False)
    assert packed["chips"] == 4 and tt.from_torch.call_count == 4
    message = capsys.readouterr().out
    assert "unverified MCKP codes" in message and "packing MCKP codes on the host" in message


@pytest.mark.parametrize("chips", (1, 4))
def test_bfp4_rank_selection_uses_a_view(tmp_path, monkeypatch, chips):
    slices = []

    class Experts(np.ndarray):
        def __getitem__(self, index):
            slices.append(index)
            return np.asarray(super().__getitem__(index))

    experts = np.zeros((4, 3 * 8 * 8 * 576), dtype=np.uint8).view(Experts)
    monkeypatch.setattr(np, "memmap", lambda *a, **kw: experts)
    with upstream_loader() as (sm, dev, _):
        sm.pack_layer_from_bfp4_store(dev, tmp_path / "layer.bfp4.bin", H=256, I=256, E=4, chips=chips)
    assert slices == [slice(chip, None, chips) for chip in range(chips)]


def test_mixed_codes_loader_maps_the_file(tmp_path, monkeypatch):
    prefix = tmp_path / "layer.mckp"
    _mixed_codes(prefix)
    read_bytes = Path.read_bytes

    def reject_full_layer_read(path):
        assert path != Path(f"{prefix}.bin")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_full_layer_read)
    with upstream_loader() as (sm, dev, _):
        packed = sm.pack_layer_from_mixed_store(dev, prefix, H=256, I=256, E=4, chips=4)
    assert packed["gu"].numel() > 0


def test_in_memory_and_file_packing_put_the_same_bytes_in_each_bank(tmp_path):
    h = i = 256
    rng = torch.Generator().manual_seed(12)
    gate_up, down, records = [], [], []
    prefix = tmp_path / "layer.mckp"
    with Path(f"{prefix}.bin").open("wb") as file:
        for e, codec in enumerate((2, 3, 2, 3)):
            gu = dict(codec=codec, q=torch.randint(1 << codec, (2 * i, h), generator=rng, dtype=torch.uint8),
                      scales=torch.rand(2 * i, h // 64, generator=rng).bfloat16())
            dn = dict(codec=codec, q=torch.randint(1 << codec, (h, i), generator=rng, dtype=torch.uint8),
                      scales=torch.rand(h, i // 64, generator=rng).bfloat16())
            gate_up.append(gu)
            down.append(dn)
            blobs = codes_to_bytes(gu["q"], gu["scales"], dn["q"], dn["scales"], codec)
            records.append(dict(e=e, codec=codec, off=file.tell(), lens=list(map(len, blobs))))
            file.write(b"".join(blobs))
    Path(f"{prefix}.json").write_text(json.dumps(dict(H=h, I=i, E=4, records=records)))
    with upstream_loader() as (sm, dev, _):
        host_packed = sm.pack_layer(dev, gate_up, down, torch.ones((4, i)), H=h, I=i, dn_cpb=10)
        file_packed = sm.pack_layer_from_mixed_store(dev, prefix, H=h, I=i, E=4, chips=1)
    for part in ("gu", "gu_meta", "dn", "dn_meta"):
        assert torch.equal(host_packed[part], file_packed[part]), part


@pytest.mark.parametrize("kind", ("bfp4", "mixed"))
@pytest.mark.parametrize("chips", (1, 4))
def test_host_packing_releases_gu_source_before_staging_down(tmp_path, monkeypatch, kind, chips):
    prefix = tmp_path / "layer.mckp"
    if kind == "mixed":
        _mixed_codes(prefix)
    else:
        prefix.write_bytes(bytes(4 * 3 * 8 * 8 * 576))
    sources = []

    with upstream_loader() as (sm, dev, _):
        bank_pages = sm._bank_pages

        def repage(source, *args):
            if sources:
                assert sources[0]() is None
            sources.append(ref(source))
            staged, config = bank_pages(source, *args)
            return staged.clone(), config

        monkeypatch.setattr(sm, "_bank_pages", repage)
        load = sm.pack_layer_from_bfp4_store if kind == "bfp4" else sm.pack_layer_from_mixed_store
        load(dev, prefix, H=256, I=256, E=4, chips=chips)
    assert len(sources) == 2


def test_mckp_ep_uses_whole_down_banks_with_a_different_worker_split(tmp_path, monkeypatch):
    from tt_strata.packers.prepack_glm53_bh_ep4 import prepack_one_layer

    prefix = tmp_path / "layer.mckp"
    _mixed_codes(prefix, checksum=True, size=1024)
    assert prepack_one_layer(Path(f"{prefix}.json"), workers=1)
    sidecar = Path(f"{prefix}.bh_ep4.json")
    header = json.loads(sidecar.read_text())
    header["dn_cpb"] = 3
    sidecar.write_text(json.dumps(header))
    Path(f"{prefix}.bin").unlink()
    monkeypatch.delenv("STRATA_DN_CPB", raising=False)
    with upstream_loader() as (sm, dev, _):
        args = dict(H=1024, I=1024, E=4, chips=4, alloc_inv_sxd=False)
        original = sm.pack_layer_from_mixed_store(dev, prefix, dn_cpb=3, **args)
        changed = sm.pack_layer_from_mixed_store(dev, prefix, dn_cpb=4, **args)
        assert original["core_slices"] != changed["core_slices"]
        for part in ("gu", "gu_meta", "dn", "dn_meta"):
            assert torch.equal(original[part], changed[part]), part

        binary = Path(f"{prefix}.bh_ep4.bin")
        dnm = header["tensors"]["dn_meta"]
        with binary.open("r+b") as file:
            file.seek(dnm["off"])
            file.write(int(sm.CODEC_BFP4_R).to_bytes(4, "little"))
        with pytest.raises(FileNotFoundError, match="EP image layout differs"):
            sm.pack_layer_from_mixed_store(dev, prefix, dn_cpb=4, **args)
