# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Uploads are compared with the host's copy on the chip, and a wrong one is loaded again."""

import hashlib
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tt_strata.kernels import upload_check as uc


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("bad_disk", [False, True])
def test_a_changed_host_copy_is_read_again(tmp_path, monkeypatch, copy, bad_disk):
    from tt_strata.kernels import weight_sums as ws

    original = np.arange(96, dtype=np.uint8)
    path = tmp_path / "expert.bin"
    path.write_bytes(original.tobytes())
    ws.save(tmp_path, {path.name: {"gu": ws.array_sums(original)}})
    data = ws.part(path, {"off": 0, "nbytes": len(original), "shape": [len(original)]}, "gu", copy=copy)
    data[31] ^= 8
    if bad_disk:
        path.write_bytes(data.tobytes())

    discarded, sent = [], []
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(deallocate=discarded.append))
    dev = SimpleNamespace(get_num_devices=lambda: 1, compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1))
    check = uc.UploadCheck(dev)
    monkeypatch.setattr(check, "raw_parts", lambda source, tensor: [source.numpy()])
    monkeypatch.setattr(check, "_equal", lambda tensor, parts, seen: uc.UploadCheck._hashes(parts))

    def send(source):
        sent.append(source.numpy().copy())
        return SimpleNamespace(buffer_page_size=lambda: len(original), buffer_num_pages=lambda: 1)

    try:
        if bad_disk:
            with pytest.raises(ws.WrongWeights, match="re-read from disk still differs"):
                check.upload(send, torch.from_numpy(data))
            assert len(sent) == int(not copy)
        else:
            check.upload(send, torch.from_numpy(data))
            assert np.array_equal(sent[-1], original)
            assert len(sent) == 1 + int(not copy)
            assert check.repaired == 1
        assert len(discarded) == int(not copy)
    finally:
        check.pool.shutdown()


def plain_sums(data):
    a = b = 0
    for w in np.frombuffer(data, "<u4").tolist():
        a = (a + w) & 0xFFFFFFFF
        b = (b + a) & 0xFFFFFFFF
    return a, b


@pytest.mark.parametrize("words", [8, 4096, 4104, 12288 + 24, 4096 * 256 + 8])
def test_host_sums_equal_the_running_sums(words):
    data = np.random.default_rng(words).integers(0, 256, words * 4 + 64, dtype=np.uint8)
    assert uc.word_sums(data, 64, 64 + words * 4) == plain_sums(data[64:].tobytes())


def test_opposite_flips_of_the_same_bit_are_seen():
    data = np.zeros(4096, np.uint32)
    data[16] = 1 << 13
    moved = np.zeros(4096, np.uint32)
    moved[24] = 1 << 13
    a, b = uc.word_sums(data, 0, data.nbytes), uc.word_sums(moved, 0, moved.nbytes)
    assert a[0] == b[0] and a[1] != b[1]


def test_split_covers_every_page_once():
    for pages in (1, 219, 220, 221, 66048):
        parts = uc.split(pages, 220)
        assert [p for f, n in parts for p in range(f, f + n)] == list(range(pages))


def test_files_are_compared_with_their_list(tmp_path):
    (tmp_path / "experts").mkdir()
    for name in ("experts/a.bin", "b.safetensors", "README.md"):
        (tmp_path / name).write_bytes(name.encode() * 1000)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("".join(f"{hashlib.sha256(name.encode() * 1000).hexdigest()}  ./{name}\n"
                            for name in ("experts/a.bin", "b.safetensors")))
    assert uc.check_files(tmp_path, sums) == 26000
    data = bytearray((tmp_path / "experts/a.bin").read_bytes())
    data[77] ^= 32
    (tmp_path / "experts/a.bin").write_bytes(data)
    with pytest.raises(RuntimeError, match="experts/a.bin"):
        uc.check_files(tmp_path, sums)
    (tmp_path / "experts/a.bin").unlink()
    with pytest.raises(FileNotFoundError):
        uc.check_files(tmp_path, sums)


silicon = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def cases(ttnn):
    from tt_strata.kernels.strata_moe import _bank_grid

    rng = torch.Generator().manual_seed(17)
    raw = torch.randint(0, 256, (256, 8 * 3136), generator=rng, dtype=torch.uint8)
    sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                ttnn.ShardSpec(_bank_grid(8), (256, 3136), ttnn.ShardOrientation.ROW_MAJOR))
    real = torch.randn(1, 1, 1024, 2080, generator=rng)
    yield "raw sharded", raw, dict(dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=sharded)
    narrow = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                               ttnn.ShardSpec(_bank_grid(8), (256, 3168), ttnn.ShardOrientation.ROW_MAJOR))
    odd = torch.randint(0, 256, (256, 8 * 3168), generator=rng, dtype=torch.uint8)  # pages that the memory pads to 64 bytes
    yield "raw padded pages", odd, dict(dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=narrow)
    yield "raw small", raw[:8, :64], dict(dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for kind in ("bfloat8_b", "bfloat4_b", "bfloat16"):
        yield kind, real, dict(dtype=getattr(ttnn, kind), layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tiles = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                              ttnn.ShardSpec(_bank_grid(8), (1024, 288), ttnn.ShardOrientation.ROW_MAJOR))
    yield "sharded tiles", real[..., :2048], dict(dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=tiles)
    yield "from BF16", real.bfloat16(), dict(dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    yield "small tiles", real[..., :40, :40], dict(dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    yield "rows", real[0, 0].bfloat16(), dict(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@silicon
def test_right_uploads_pass_and_equal_the_plain_ones(device, monkeypatch):
    import ttnn

    monkeypatch.setattr(uc, "SMALL", 1 << 18)
    for name, x, kw in cases(ttnn):
        plain = ttnn.from_torch(x, device=device, **kw)
        want = ttnn.to_torch(plain)
        with uc.checked_uploads(device) as check:
            got = ttnn.from_torch(x, device=device, **kw)
        assert torch.equal(ttnn.to_torch(got), want), name
        assert (check.tensors, check.repaired) == (1, 0), name
        assert got.memory_config() == plain.memory_config(), name
        assert bool(check.programs) or "small" in name, name
        ttnn.deallocate(got)


@silicon
@pytest.mark.parametrize("times", [1, 4])
def test_a_flipped_bit_on_the_chip_is_sent_again(device, monkeypatch, capsys, times):
    import ttnn

    monkeypatch.setattr(uc, "SMALL", 1 << 18)
    plain = ttnn.from_torch
    for name, x, kw in cases(ttnn):
        raw, sent = name.startswith("raw"), []

        def spoiled(source, **k):
            y = plain(source, **k)
            sent.append(y)
            if len(sent) <= times:
                bytes_ = ttnn.from_device(y)
                view = torch.from_dlpack(bytes_.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))
                view[-31] ^= 1 << (len(sent) + 1)  # another bit every time: conversions are compared with each other
                ttnn.copy_host_to_device_tensor(bytes_, y)
            return y

        with monkeypatch.context() as m:
            m.setattr(ttnn, "from_torch", spoiled)
            if times == 1:
                with uc.checked_uploads(device) as check:
                    got = ttnn.from_torch(x, device=device, **kw)
                assert (len(sent), check.repaired) == ((2, 1) if raw else (3, 1)), name
                said = capsys.readouterr().out
                assert "sending it again" in said and (not raw or "1 words differ, byte" in said), said
                want = plain(x, device=device, **kw)
                assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(want)), name
                ttnn.deallocate(want)
                ttnn.deallocate(got)
            else:
                with pytest.raises(RuntimeError, match="no right upload in 4 attempts"), uc.checked_uploads(device):
                    ttnn.from_torch(x, device=device, **kw)
                assert len(sent) == 4, name
        assert ttnn.from_torch is plain


@silicon
def test_a_host_copy_that_changed_before_the_upload_is_refused(device, monkeypatch):
    import ttnn

    from tt_strata.kernels import weight_sums as ws

    monkeypatch.setattr(uc, "SMALL", 1 << 18)
    for name, x, kw in cases(ttnn):
        if not name.startswith("raw"):
            continue
        data = np.array(x.numpy())
        ws.expect(data, ws.array_sums(data))
        with uc.checked_uploads(device) as check:
            ttnn.deallocate(ttnn.from_torch(torch.from_numpy(data), device=device, **kw))
        assert (check.tensors, check.repaired) == (1, 0), name
        data.reshape(-1)[321] ^= 32
        with uc.checked_uploads(device), pytest.raises(ws.WrongWeights):
            ttnn.from_torch(torch.from_numpy(data), device=device, **kw)
