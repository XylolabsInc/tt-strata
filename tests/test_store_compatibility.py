# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_wave2_cpu import upstream_loader
from tt_strata.kernels.strata_moe_tp4i import check_sidecar_size, validate_tp4i_shape
from tt_strata.runners import expert_sharding, glm53_runner


def _mixed_codes(prefix, *, checksum=False, padding=b""):
    hidden = intermediate = 256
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
