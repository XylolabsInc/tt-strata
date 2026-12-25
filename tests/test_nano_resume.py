# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The manifest should describe the whole requested store on every run."""

import json
import sys
from types import SimpleNamespace

import pytest

from tt_strata.packers import pack_nemochonk_nano as nano


def test_nano_resume_counts_existing_and_new_layers(tmp_path, monkeypatch):
    src, store = tmp_path / "src", tmp_path / "store"
    src.mkdir()
    experts = store / "experts"
    experts.mkdir(parents=True)
    params = {
        "hybrid_layer_pattern": "MEME",
        "moe": {"num_experts": 4, "expert_latent_dim": 128, "expert_hidden_dim": 128},
    }
    (src / "params.json").write_text(json.dumps(params))
    (src / "consolidated.safetensors.index.json").write_text('{"weight_map": {}}')
    monkeypatch.setattr(sys, "argv", ["nano", "--src-dir", str(src), "--out-dir", str(store), "--skip-dense"])
    monkeypatch.setattr(nano.shutil, "disk_usage", lambda _: SimpleNamespace(free=300 << 30))
    packed = []

    def pack(src_dir, wm, sub, out_dir, **options):
        packed.append(sub)
        stem = experts / f"layer_{sub:02d}_bfp8_ep4"
        with stem.with_suffix(".bin").open("wb") as f:
            f.truncate(4 << 20)
        entry = {"sublayer": sub, "per_chip_bytes": 1 << 20, "chips": 4}
        stem.with_suffix(".json").write_text(json.dumps(entry))
        return {"sublayer": sub, "per_chip_bytes": 1 << 20, "total_bytes": 4 << 20, "elapsed_s": 1.0}

    # The first layer exists but no manifest was written before interruption.
    pack(src, {}, 0, store)
    monkeypatch.setattr(nano, "pack_nano_moe_layer_ep4", pack)
    for _ in range(2):
        nano.main()
        meta = json.loads((store / "pack_meta.json").read_text())
        assert [entry["sublayer"] for entry in meta["layers"]] == [0, 2]
        assert meta["experts_per_chip_gib"] == round(2 / 1024, 4)
        assert packed == [0, 2]

    (experts / "layer_02_bfp8_ep4.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="--no-resume"):
        nano.main()


@pytest.mark.parametrize(("free_gib", "extra", "stops"), [(50, (), False), (5, (), True), (50, ("--min-free-gib", "60"), True)])
def test_nano_packs_until_the_disk_is_nearly_full(tmp_path, monkeypatch, free_gib, extra, stops):
    params = {
        "hybrid_layer_pattern": "ME",
        "moe": {"num_experts": 4, "expert_latent_dim": 128, "expert_hidden_dim": 128},
    }
    (tmp_path / "params.json").write_text(json.dumps(params))
    (tmp_path / "consolidated.safetensors.index.json").write_text('{"weight_map": {}}')
    store = tmp_path / "store"
    monkeypatch.setattr(
        sys, "argv", ["nano", "--src-dir", str(tmp_path), "--out-dir", str(store), "--skip-dense", *extra]
    )
    monkeypatch.setattr(nano.shutil, "disk_usage", lambda _: SimpleNamespace(free=free_gib << 30))
    monkeypatch.setattr(nano, "pack_nano_moe_layer_ep4", lambda *args, **options: {"per_chip_bytes": 1})
    if stops:
        with pytest.raises(OSError, match="min-free-gib"):
            nano.main()
    else:
        nano.main()
        assert (store / "pack_meta.json").exists()
