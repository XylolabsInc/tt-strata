# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import errno
import hashlib
import io
import json
from pathlib import Path
import sys
from threading import Event, Thread

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from tt_strata.packers import pack_ling32_air as air
from tt_strata.packers import prepack_bfp4_bh_ep4 as ep4
from tt_strata.packers import transcode_ling32_strata as old
from tt_strata.runners.ling32_runner import Ling32Store


@pytest.fixture
def sample(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    emb = "model.word_embeddings.weight"
    layout = air.Layout({"global": {emb: air.TensorSpec((2, 256), air.BF16, air.BF16)}}, 256, 768, 4, range(2, 3))
    rng = torch.Generator().manual_seed(703)
    inputs = [{emb: torch.randn(2, 256, generator=rng).bfloat16()}, {}]
    for e in range(layout.e):
        for name, shape, dtype in air.source_headers(layout.expert_specs(2, e)):
            value = torch.randn(shape, generator=rng)
            inputs[e % 2][name] = value.to(torch.float8_e4m3fn) if dtype == air.FP8 else value.abs() + .25
    weight_map = {}
    for i, tensors in enumerate(inputs):
        name = f"shard-{i}.safetensors"
        save_file(tensors, src / name)
        weight_map.update(dict.fromkeys(tensors, name))
    (src / air.INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (src / "config.json").write_text('{"text_config":{"hidden_size":256}}')
    (src / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(air, "PINNED_HASHES", {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()
    }, raising=False)
    return src, layout


def pack(sample, store, *, remote=False):
    src, layout = sample
    air.pack_store(store, None if remote else src, air.REPO, air.REVISION, 1, 0, layout)


def corrupt(shard):
    weights = load_file(shard)
    name = next(name for name in weights if name.endswith("weight_scale_inv"))
    weights[name].mul_(2)
    changed = shard.with_suffix(".new")
    save_file(weights, changed)
    changed.replace(shard)


def test_wrong_hash_same_headers(sample, tmp_path):
    src, _ = sample
    store = tmp_path / "store"
    shard = src / "shard-1.safetensors"
    original = shard.read_bytes()
    hlen = int.from_bytes(original[:8], "little")
    corrupt(shard)
    changed = shard.read_bytes()
    assert changed[:8 + hlen] == original[:8 + hlen] and len(changed) == len(original)
    with pytest.raises(ValueError, match="digest mismatch"):
        pack(sample, store)
    assert not (store / "config.json").exists()
    assert json.loads((store / "pack_state.json").read_bytes())["done"] == ["shard-0.safetensors"]
    shard.write_bytes(original)
    pack(sample, store)
    assert (store / "config.json").is_file()


def test_source_changes_after_hash(sample, tmp_path, monkeypatch):
    src, _ = sample
    store = tmp_path / "store"
    encode = air.pack_shard

    def replace_before_pack(path, *args):
        if path == src / "shard-1.safetensors":
            corrupt(path)
        encode(path, *args)

    with monkeypatch.context() as m:
        m.setattr(air, "pack_shard", replace_before_pack)
        with pytest.raises(ValueError, match="Source changed"):
            pack(sample, store)
    assert not (store / "config.json").exists()
    assert json.loads((store / "pack_state.json").read_bytes())["done"] == ["shard-0.safetensors"]


def fake_http(src, monkeypatch, bad=None):
    calls = []

    def fetch(url, *, timeout):
        name = url.rsplit("/", 1)[-1]
        calls.append(name)
        data = bad.read_bytes() if bad is not None and name == "shard-1.safetensors" else (src / name).read_bytes()
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        return response

    monkeypatch.setattr(air, "urlopen", fetch)
    return calls


def test_remote_rejects_wrong_download(sample, tmp_path, monkeypatch):
    src, _ = sample
    wrong = tmp_path / "wrong.safetensors"
    wrong.write_bytes((src / "shard-1.safetensors").read_bytes())
    corrupt(wrong)
    store = tmp_path / "store"
    fake_http(src, monkeypatch, bad=wrong)
    with pytest.raises(ValueError, match="digest mismatch"):
        pack(sample, store, remote=True)
    assert not (store / "source-shard/shard-1.safetensors").exists()
    assert not (store / "config.json").exists()
    assert json.loads((store / "pack_state.json").read_bytes())["done"] == ["shard-0.safetensors"]


def test_remote_bad_stage_is_reacquired(sample, tmp_path, monkeypatch):
    src, _ = sample
    store = tmp_path / "store"
    calls = fake_http(src, monkeypatch)
    encode = air.pack_shard

    def cut_after_download(path, *args):
        if path.name == "shard-1.safetensors":
            raise InterruptedError("cut after download")
        encode(path, *args)

    with monkeypatch.context() as m:
        m.setattr(air, "pack_shard", cut_after_download)
        with pytest.raises(InterruptedError, match="cut after download"):
            pack(sample, store, remote=True)
    staged = store / "source-shard/shard-1.safetensors"
    corrupt(staged)
    (staged.parent / "shard-1.safetensors.tmp").write_bytes(b"orphaned temporary download")
    pack(sample, store, remote=True)
    assert calls.count("shard-1.safetensors") == 2
    assert (store / "config.json").is_file()


def test_prepack_early_freezes_sparse_rows(sample, tmp_path, monkeypatch):
    _, layout = sample
    store = tmp_path / "store"
    encode = air.pack_shard

    def stop_at_shard1(path, *args):
        if path.name == "shard-1.safetensors":
            raise InterruptedError("half of the rows missing")
        encode(path, *args)

    with monkeypatch.context() as m:
        m.setattr(air, "pack_shard", stop_at_shard1)
        with pytest.raises(InterruptedError, match="half of the rows missing"):
            pack(sample, store)
    raw_path = air.expert_path(store, 2)
    raw = np.memmap(raw_path, mode="r", dtype=np.uint8, shape=(layout.e, layout.expert_bytes))
    assert raw[0].any() and not raw[1].any()
    assert raw_path.stat().st_size == layout.e * layout.expert_bytes
    options = dict(H=layout.h, I=layout.i, E=layout.e, dn_cpb=10, gu_ps=3)
    try:
        ep4.prepack_one(raw_path, **options)
    except ValueError as exc:
        assert "incomplete" in str(exc)
        with pytest.raises(ValueError, match="incomplete"):
            air.check_store(store, layout)
        with pytest.raises(ValueError, match="incomplete"):
            Ling32Store(store)
    else:
        # Show the resulting production failure before reporting the missing guard.
        image = Path(f"{raw_path}.bh_ep4_ps3.bin")
        initial = hashlib.sha256(image.read_bytes()).digest()
        pack(sample, store)
        assert raw[1].any()
        result = ep4.prepack_one(raw_path, **options)
        assert result.startswith("skip ") and hashlib.sha256(image.read_bytes()).digest() == initial
        pytest.fail("EP4 kept the all-zero expert row from the incomplete portable store after resume")
    pack(sample, store)
    assert raw[1].any()
    assert ep4.prepack_one(raw_path, **options).startswith("ok ")
    sidecar = Path(f"{raw_path}.bh_ep4_ps3.json")
    meta = json.loads(sidecar.read_bytes())
    assert meta["pack_id"] == Ling32Store(store).pack_id
    meta.pop("pack_id")
    sidecar.write_text(json.dumps(meta))
    assert ep4.prepack_one(raw_path, **options).startswith("ok ")
    assert ep4.prepack_one(raw_path, **options).startswith("skip ")


@pytest.mark.parametrize("write_number", range(1, 8))
@pytest.mark.parametrize("after", [False, True])
def test_resume_atomic_publish_boundaries(sample, tmp_path, monkeypatch, write_number, after):
    store, clean = tmp_path / "store", tmp_path / "clean"
    pack(sample, clean)
    write = air.atomic_write
    seen = []

    def cut(path, content):
        seen.append(path.name)
        if len(seen) != write_number:
            return write(path, content)
        if after:
            write(path, content)
        else:
            content(path.with_name(path.name + ".tmp"))
        raise InterruptedError("publication cut")

    with monkeypatch.context() as m:
        m.setattr(air, "atomic_write", cut)
        with pytest.raises(InterruptedError, match="publication cut"):
            pack(sample, store)
    if (store / "config.json").is_file():
        assert seen[-1] == "config.json" and (write_number >= 7)
        assert air.expert_path(store, 2).read_bytes() == air.expert_path(clean, 2).read_bytes()
    pack(sample, store)
    air.check_store(store, sample[1])
    assert air.expert_path(store, 2).read_bytes() == air.expert_path(clean, 2).read_bytes()
    assert not list(store.rglob("*.tmp"))


def test_enospc_leaves_no_published_store(sample, tmp_path, monkeypatch):
    store = tmp_path / "store"

    def no_space(_tensors, path):
        path.write_bytes(b"part of a dense tensor")
        raise OSError(errno.ENOSPC, "injected dense write failure")

    with monkeypatch.context() as m:
        m.setattr(air, "save_file", no_space)
        with pytest.raises(OSError) as exc:
            pack(sample, store)
    assert exc.value.errno == errno.ENOSPC
    assert not (store / "config.json").exists()
    assert not list(store.rglob("*.tmp"))
    assert json.loads((store / "pack_state.json").read_bytes())["done"] == []
    pack(sample, store)
    assert (store / "config.json").is_file()


def test_second_writer_and_same_source_repeat(sample, tmp_path, monkeypatch):
    src, layout = sample
    store = tmp_path / "store"
    encode = air.pack_shard
    active, resume = Event(), Event()
    errors = []

    def stall(path, *args):
        active.set()
        assert resume.wait(15)
        encode(path, *args)

    def worker():
        try:
            pack(sample, store)
        except Exception as exc:
            errors.append(exc)

    with monkeypatch.context() as m:
        m.setattr(air, "pack_shard", stall)
        t = Thread(target=worker)
        t.start()
        try:
            assert active.wait(15)
            with pytest.raises(ValueError, match="Another Ling32 pack"):
                pack(sample, store)
        finally:
            resume.set()
            t.join(15)
    assert not t.is_alive() and not errors
    raw = air.expert_path(store, 2).read_bytes()
    pack(sample, store)
    assert air.expert_path(store, 2).read_bytes() == raw
    with pytest.raises(ValueError, match="source or pack format changed"):
        air.pack_store(store, src, air.REPO, "1" * 40, 1, 0, layout)


def test_old_new_refuse_other_store(sample, tmp_path, monkeypatch):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    old_state = legacy / "pack_state.json"
    old_state.write_text('{"s1_done":true,"done_entries":[0]}')
    with pytest.raises(ValueError, match="source or pack format changed"):
        pack(sample, legacy)
    assert old_state.read_text() == '{"s1_done":true,"done_entries":[0]}'
    store = tmp_path / "direct"
    pack(sample, store)
    before = (store / "config.json").read_bytes()
    monkeypatch.setattr(sys, "argv", ["old", "--rtn", "--out-store", str(store)])
    monkeypatch.setattr(old, "VirtualStrataSource", lambda *_a, **_kw: pytest.fail("legacy writer reached source"))
    with pytest.raises(ValueError, match="direct store"):
        old.main()
    assert (store / "config.json").read_bytes() == before
