# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The DeepSeek-V4.1 store names its codec itself and refuses ternary tiles in the old 4 x 52 byte layout."""

import json

import numpy as np
import pytest
import torch

from tt_strata.format.tensix_format import CODEC_S15_5TRIT, CODEC_S2K, check_s15_5trit_layout, pack_s15_5trit_tiles
from tt_strata.runners.deepseek_v41_runner import DeepSeekV41Store

CHIPS, EXPERTS, BANKS, WIDTH, ROWS = 2, 4, 2, 192, 8


def old_layout(tile):
    """The same 1,024 values as four faces of 51 five-value bytes and one byte with the last value."""
    v = (tile[:205, None] // 3 ** np.arange(5) % 3).reshape(-1)[:1024].reshape(4, 256)
    five = (v[:, :255].reshape(4, 51, 5) * 3 ** np.arange(5)).sum(-1)
    return np.concatenate([five, v[:, 255:] + 120], axis=1).astype(np.uint8).reshape(-1)


def write_layer(prefix, old_part=None):
    tile = pack_s15_5trit_tiles(torch.randint(-1, 2, (32, 32), generator=torch.Generator().manual_seed(1)))[0, 0].numpy()
    blobs, tensors, pos = [], {}, 0
    for part in ("gu", "dn"):
        rows = np.zeros((CHIPS, ROWS, BANKS, WIDTH), np.uint8)
        pages = np.zeros((CHIPS, EXPERTS * BANKS, 16), np.uint32)
        pages[:, :, 0] = 255
        for chip in range(CHIPS):
            for n, e in enumerate(range(chip, EXPERTS, CHIPS)):
                start = n * 256  # the second tile crosses a row
                pages[chip, e * BANKS : (e + 1) * BANKS, 0] = CODEC_S15_5TRIT if e < 3 else CODEC_S2K
                pages[chip, e * BANKS : (e + 1) * BANKS, 1] = start
                data = old_layout(tile) if part == old_part and e == 2 else tile
                for i, byte in enumerate(data):
                    rows[chip, (start + i) // WIDTH, 0, (start + i) % WIDTH] = byte if e < 3 else 255
        for name, a in ((part, rows), (f"{part}_meta", pages)):
            tensors[name] = {"off": pos, "nbytes": a.nbytes}
            blobs.append(a.tobytes())
            pos += a.nbytes
    meta = {"chips": CHIPS, "E": EXPERTS, "banks": BANKS, "gu_wrow": WIDTH, "dn_wrow": WIDTH, "tensors": tensors}
    prefix.parent.mkdir(exist_ok=True)
    prefix.with_name(prefix.name + ".bh_ep4.json").write_text(json.dumps(meta))
    prefix.with_name(prefix.name + ".bh_ep4.bin").write_bytes(b"".join(blobs))


def make_store(root, old_part=None):
    (root / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    (root / "pack_meta.json").write_text(json.dumps({"codec": "NAME_FROM_THE_STORE"}))
    write_layer(root / "experts" / "layer_00.mckp")
    write_layer(root / "experts" / "layer_01.mckp", old_part)
    return root


def test_store_names_its_codec(tmp_path):
    assert DeepSeekV41Store(make_store(tmp_path)).codec == "NAME_FROM_THE_STORE"
    assert check_s15_5trit_layout(tmp_path / "experts" / "layer_01.mckp") == 6


def test_store_without_metadata_is_refused(tmp_path):
    (make_store(tmp_path) / "pack_meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="pack_meta.json"):
        DeepSeekV41Store(tmp_path)


@pytest.mark.parametrize("part", ["gu", "dn"])
def test_old_ternary_layout_is_refused(tmp_path, part):
    with pytest.raises(ValueError, match="layer_01.*expert 2.*old 4 x 52"):
        DeepSeekV41Store(make_store(tmp_path, part))
