# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A word that is wrong in host memory is found before the weights are used."""

from concurrent.futures import ThreadPoolExecutor
import json
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tt_strata.kernels import weight_sums as ws
from tt_strata.kernels.host_memory import WeightsFile
from tt_strata.kernels.strata_moe_tp4i import small_page_sharded_layout
from tt_strata.packers import weight_sums as tool

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads with preadv")


@pytest.fixture
def store(tmp_path):
    (tmp_path / "experts").mkdir()
    (tmp_path / "dense").mkdir()
    (tmp_path / "config.json").write_text("{}")
    rng = np.random.default_rng(3)
    parts = {"gu": rng.integers(0, 256, (4, 256, 8 * 40960), np.uint8), "gu_meta": rng.integers(0, 256, (4, 64, 64), np.uint8),
             "dn": rng.integers(0, 256, (4, 256, 8 * 4288), np.uint8), "dn_meta": rng.integers(0, 256, (4, 64, 64), np.uint8)}
    tensors, at = {}, 0
    with open(tmp_path / "experts/layer_00.mckp.bh_tp4i.bin", "wb") as f:
        for name, a in parts.items():
            f.write(a.tobytes())
            tensors[name] = {"off": at, "nbytes": a.nbytes, "shape": list(a.shape)}
            at += a.nbytes
    (tmp_path / "experts/layer_00.mckp.bh_tp4i.json").write_text(json.dumps({"chips": 4, "tensors": tensors}))
    save_file({"a": torch.arange(3001, dtype=torch.uint8), "b": torch.randn(700, 1300).to(torch.bfloat16)},
              tmp_path / "dense/layer_00.safetensors")
    tool.write(tmp_path)
    ws.report()
    return tmp_path, parts, tensors


IMAGE = "experts/layer_00.mckp.bh_tp4i.bin"


def test_every_tensor_has_a_sum(store):
    root, parts, _ = store
    files = json.loads((root / ws.NAME).read_text())["files"]
    assert files[IMAGE] == {n: [int(c.reshape(-1).view("<u4").sum(dtype=np.uint32)) for c in a] for n, a in parts.items()}
    assert files["dense/layer_00.safetensors"].keys() == {"a", "b"}


@pytest.mark.parametrize("copy", [False, True])
def test_right_parts_pass(store, copy):
    root, parts, tensors = store
    for name, want in parts.items():
        got = ws.part(root / IMAGE, tensors[name], name, copy=copy)
        assert np.array_equal(got, want) and ws.expected(got) is not None
    assert ws.stats["tensors"] == 4 and ws.stats["again"] == ws.stats["missing"] == 0


@pytest.mark.parametrize("wrong_readings", [1, 2])
def test_a_wrong_reading_is_repeated(store, monkeypatch, wrong_readings, capsys):
    root, parts, tensors = store
    plain, calls = ws.file_sums, []

    def misread(*args):
        calls.append(1)
        sums = plain(*args)
        return [sums[0], sums[1] ^ 1 << 13, *sums[2:]] if len(calls) <= wrong_readings else sums

    monkeypatch.setattr(ws, "file_sums", misread)
    got = ws.part(root / IMAGE, tensors["gu"], "gu")
    assert np.array_equal(got, parts["gu"]) and isinstance(got, np.memmap) == (wrong_readings < 2)
    assert ws.stats["again"] == wrong_readings and "layer_00.mckp.bh_tp4i.bin gu differs" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["gu", "dn_meta"])
def test_a_wrong_file_ends_the_load(store, name):
    root, _, tensors = store
    with open(root / IMAGE, "r+b") as f:
        f.seek(tensors[name]["off"] + 4097)
        byte = f.read(1)[0]
        f.seek(-1, 1)
        f.write(bytes([byte ^ 32]))
    with pytest.raises(ws.WrongWeights, match=name):
        ws.part(root / IMAGE, tensors[name], name, copy=name.endswith("_meta"))


def test_dense_tensors_are_read_again(store, monkeypatch):
    root, *_ = store
    file = WeightsFile(root / "dense/layer_00.safetensors")
    right = {k: file.get_tensor(k) for k in file.keys()}
    inner, count = file._file, []

    class Misreading:
        def get_tensor(self, key):
            t = inner.get_tensor(key).clone()
            count.append(1)
            t.reshape(-1).view(torch.uint8)[1000] ^= 32
            return t

    file._file = Misreading()
    for key, want in right.items():
        assert torch.equal(file.get_tensor(key), want)
    assert len(count) == 6  # twice from the mapping, then once from the disk


@pytest.mark.parametrize("name", ["gu", "dn"])
def test_the_sums_follow_the_pages(store, name):
    root, parts, tensors = store
    data = ws.part(root / IMAGE, tensors[name], name)
    pages, _, _ = small_page_sharded_layout(data, 256, data.shape[-1] // 8, 8)
    assert (pages.shape != data.shape) == (name == "gu")
    assert ws.expected(pages) == tuple(ws.array_sums(pages, 4))
    del data, pages
    assert ws.expected(parts[name]) is None


def test_a_derived_image_is_made_again(store):
    root, parts, _ = store
    listed = json.loads((root / ws.NAME).read_text())
    listed["files"][IMAGE] |= {f"{n}@other": ws.array_sums(a, 4) for n, a in parts.items()}
    (root / ws.NAME).write_text(json.dumps(listed))
    ws._list.cache_clear()
    made = []

    def make():
        arrays = {n: a.copy() for n, a in parts.items()}
        if not made:
            arrays["dn"][2, 5, 77] ^= 32
        made.append(1)
        return tuple(arrays.values()), "more"

    arrays, more = ws.derived(root / IMAGE, "other", make)
    assert len(made) == 2 and more == "more" and np.array_equal(arrays[2], parts["dn"])
    ws.derived(root / IMAGE, "unlisted", lambda: (arrays,))
    assert ws.stats["missing"] == 0
    ws.derived(root / IMAGE, "unlisted", make)
    assert ws.stats["missing"] == 1


def test_a_replaced_file_gets_new_sums(store):
    root, parts, tensors = store
    before = json.loads((root / ws.NAME).read_text())["files"]
    data = np.fromfile(root / IMAGE, np.uint8)
    data[9] ^= 1
    ws.forget(root / IMAGE)
    assert ws.recorded(root / IMAGE, "gu") is None and ws.recorded(root / "dense/layer_00.safetensors", "a")
    data.tofile(root / IMAGE)
    tool.extend(root)
    after = json.loads((root / ws.NAME).read_text())["files"]
    assert after.keys() == before.keys() and after[IMAGE]["gu"] != before[IMAGE]["gu"] and after[IMAGE]["dn"] == before[IMAGE]["dn"]
    ws.part(root / IMAGE, tensors["gu"], "gu")


def test_more_rows_keep_the_sums(store):
    root, parts, tensors = store
    data = ws.part(root / IMAGE, tensors["dn"], "dn")
    both = ws.joined(data, parts["dn"][:, :3], 4)
    assert ws.expected(both) == tuple(ws.array_sums(both, 4))


def test_a_whole_image_is_right_where_a_part_was_read_again(store, monkeypatch):
    root, parts, tensors = store
    plain = ws.file_sums
    monkeypatch.setattr(ws, "file_sums", lambda *a: [0] * 4 if a[1] == tensors["dn"]["off"] else plain(*a))
    data = ws.whole(root / IMAGE, {"tensors": tensors})
    assert not isinstance(data, np.memmap) and data.tobytes() == (root / IMAGE).read_bytes()


def test_two_conversions_must_agree():
    made = []

    def make(x):
        made.append(x.clone())
        if len(made) == 1:
            made[0][5] ^= 32
        return made[-1]

    got = ws.agreed(make)(torch.zeros(64, dtype=torch.uint8))
    assert len(made) == 3 and not got.any()
    assert ws.expected(got.numpy()) == (0,)
    both = ws.stacked([got, got + 1])
    assert ws.expected(both.numpy()) is None
    both = ws.stacked([got, got])
    assert ws.expected(both.numpy()) == (0, 0)


def test_threads_change_the_list_one_after_the_other(tmp_path):
    names = [f"experts/layer_{i:02d}.bin" for i in range(24)]
    (tmp_path / "experts").mkdir()
    ws.save(tmp_path, {n: {"gu": [i]} for i, n in enumerate(names)})
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: ws.forget(tmp_path / n), names[:-1]))
        list(pool.map(lambda n: ws.save(tmp_path, {n: {"gu": [7]}}, add=True), names[:4]))
    files = json.loads((tmp_path / ws.NAME).read_text())["files"]
    assert files == {names[-1]: {"gu": [23]}} | {n: {"gu": [7]} for n in names[:4]}


def test_a_pack_without_a_list_loads_with_a_note(store, monkeypatch):
    root, parts, tensors = store
    (root / ws.NAME).unlink()
    assert np.array_equal(ws.part(root / IMAGE, tensors["gu"], "gu"), parts["gu"])
    assert "no weight_sums.json" in ws.report()
