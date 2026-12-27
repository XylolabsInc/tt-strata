# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Run the fast and stock compute kernels on Blackhole simulator tensors."""

import hashlib
import json
import os
from pathlib import Path

import pytest

if os.path.basename(os.environ.get("TT_METAL_SIMULATOR", "")) != "libttsim_bh.so":
    pytest.skip("requires single-chip Blackhole ttsim", allow_module_level=True)

import numpy as np
import torch
import ttnn

from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K
from tt_strata.kernels import strata_moe as moe, strata_moe_prefill as prefill
from tt_strata.packers import pack_glm53_mckp as packer


CASES = (
    (512, 640, 1, "swiglu"),
    (512, 768, 1, "swiglu"),
    (768, 1024, 1, "clamped_relu2"),
    (1024, 1024, 2, "swiglu"),
)
GLM_CASE = (4096, 2048, 4, "swiglu")
ROWS = 7
EXPERTS = 2


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=0)
    dev.enable_program_cache()
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def fixture_prefix(path, case, codecs=(CODEC_S2K, CODEC_S3K)):
    H, I, _, activation = case
    generator = torch.Generator().manual_seed(H * 9 + I)
    gu_rows = I if activation == "clamped_relu2" else 2 * I
    records = []
    for expert, codec in enumerate(codecs):
        q_gu = torch.randint(1 << codec, (gu_rows, H), dtype=torch.uint8, generator=generator)
        q_dn = torch.randint(1 << codec, (H, I), dtype=torch.uint8, generator=generator)
        sc_gu = (0.5 + torch.rand(gu_rows, H // 64, generator=generator)) / 32
        sc_dn = (0.5 + torch.rand(H, I // 64, generator=generator)) / 32
        records.append((expert, codec, packer.codes_to_bytes(q_gu, sc_gu, q_dn, sc_dn, codec)))
    path.mkdir()
    packer._write_layer(path, 0, records, codecs.count(CODEC_S3K), H=H, I=I, E=EXPERTS, act_mode=activation)
    return path / "layer_00.mckp"


def run_case(dev, prefix, case, selector=None):
    H, I, gu_ps, activation = case
    glm_width = case == GLM_CASE
    packed = moe.pack_layer_from_mixed_store(
        dev, prefix, H=H, I=I, E=EXPERTS, chips=1, dn_cpb=10 if glm_width else 1, gu_ps=gu_ps,
        alloc_inv_sxd=False, use_ep_sidecar=False,
    )
    if selector is not None:
        selector.attach(packed)
    live = [value for value in packed.values() if isinstance(value, ttnn.Tensor)]
    generator = torch.Generator().manual_seed(77 + H + I)

    def upload(tensor, *, dtype=ttnn.bfloat16, tiled=False, l1=False):
        dev_tensor = ttnn.from_torch(
            tensor, dtype=dtype, device=dev, layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG,
        )
        live.append(dev_tensor)
        return dev_tensor

    def values(rows, width):
        return (torch.randn(1, 1, rows, width, generator=generator) / 4).to(torch.bfloat16)

    def words(tensor, count):
        try:
            result = ttnn.to_torch(tensor).reshape(-1)
            assert result.numel() == count and count > 0
            assert torch.isfinite(result).all() and torch.count_nonzero(result)
            return result.view(torch.int16).clone()
        finally:
            ttnn.deallocate(tensor)

    try:
        ids = torch.zeros((1, 1, ROWS, 32), dtype=torch.int32)
        ids[..., 1] = 1
        weights = torch.zeros_like(ids, dtype=torch.bfloat16)
        weights[..., :EXPERTS] = torch.tensor([0.375, 0.625])
        row_ids = upload(ids[:, :, :1], dtype=ttnn.uint16, l1=True)
        row_weights = upload(weights[:, :, :1], l1=True)
        x = upload(values(1, H), tiled=True, l1=True)
        h = upload(values(1, EXPERTS * I), tiled=True, l1=True)
        out = {
            "strata_gu_bh": words(moe.gate_up(x, packed, row_ids, row_weights, EXPERTS, exp_cpb=4 if glm_width else 2),
                                  EXPERTS * I),
            "strata_dn_bh": words(moe.down(h, packed, row_ids, EXPERTS), H),
        }
        assert all(chunk.count_nonzero() for chunk in out["strata_gu_bh"].split(I))

        # One bucket per expert. Read every word written by the two active tiles of rows.
        batch_ids = upload(ids, dtype=ttnn.uint16)
        batch_weights = upload(weights)
        hdr, desc, bw = prefill.bucket_local_experts(batch_ids, batch_weights, packed, T=ROWS, k=EXPERTS,
                                                     max_buckets=EXPERTS)
        live.extend((hdr, desc, bw))
        assert ttnn.to_torch(hdr).reshape(-1)[:2].tolist() == [EXPERTS, ROWS]
        assert ttnn.to_torch(desc).reshape(EXPERTS, 64)[:, :2].tolist() == [[0, ROWS], [1, ROWS]]
        batch_x = upload(values(32, H))
        out["strata_bmgu_mckp"] = words(prefill._gate_up_mckp_batch(
            batch_x, packed, hdr, desc, max_buckets=EXPERTS, exp_cpb=3 if glm_width else 2, act_mode=activation,
        ), EXPERTS * 32 * I)
        if I % 256 == 0:
            batch_h = upload(values(EXPERTS * 32, I), tiled=True)
            out["strata_bmdn_mckp"] = words(prefill._down_mckp_batch(
                batch_h, packed, hdr, desc, max_buckets=EXPERTS,
            ), EXPERTS * 32 * H)
        for name in out.keys() - {"strata_gu_bh", "strata_dn_bh"}:
            assert all(chunk.count_nonzero() for chunk in out[name].chunk(EXPERTS))
        return out
    finally:
        for tensor in live:
            ttnn.deallocate(tensor)


def compare_modes(device, prefix, monkeypatch, case, *, force_single=False, release=None):
    from tt_strata.kernels import mckp_dispatch as dispatch

    descriptors = []
    launch = ttnn.generic_op

    def observe(tensors, program):
        result = launch(tensors, program)
        if len(program.kernels) == 3:
            compute = program.kernels[2]
            sizes = {cb.format_descriptors[0].buffer_index: cb.total_size for cb in program.cbs}
            descriptors.append((str(compute.kernel_source), list(compute.compile_time_args), sizes))
        return result

    monkeypatch.setattr(ttnn, "generic_op", observe)
    H, I, _, _ = case
    monkeypatch.setenv("STRATA_FIDELITY", "hifi2")
    monkeypatch.delenv("STRATA_DN_CPB", raising=False)
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    stock = run_case(device, prefix, case, dispatch.ModeSelector("glm53", "ep", 4))
    stock_descriptors = descriptors.copy()
    descriptors.clear()
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    refused = []
    if force_single:
        prepare = dispatch._prepare

        def constrain_paired_mode(tensors, program):
            if list(program.kernels[2].compile_time_args)[-1] == dispatch.FAST_PAIRED:
                refused.append(program)
                raise RuntimeError("Statically allocated circular buffers clash with L1 buffers")
            prepare(tensors, program)

        monkeypatch.setattr(dispatch, "_prepare", constrain_paired_mode)
    selector = dispatch.ModeSelector("glm53", "ep", 4)
    fast = run_case(device, prefix, case, selector)
    expect = {name: dispatch.FAST_PAIRED if not force_single and (H if "gu" in name else I) >= 1024 else dispatch.FAST_UNPACK
              for name in stock}
    assert len(refused) == (len(stock) if force_single else 0)
    assert {key[0]: choice.mode for key, choice in selector.choices.items() if choice.checked} == expect
    assert stock.keys() == fast.keys()
    if release is not None:
        assert stock.keys() == release.keys()
    for name, (stock_source, stock_args, stock_cbs), (source, args, cbs) in zip(
        stock, stock_descriptors, descriptors, strict=True,
    ):
        assert "#define STRATA_MCKP_FAST 1\n" not in stock_source
        assert "#define STRATA_MCKP_FAST 1\n" in source and args == [*stock_args, expect[name]]
        pages = 32 if expect[name] == dispatch.FAST_PAIRED else 16
        assert stock_cbs[5] == 16 * 1088 and cbs[5] == pages * 1088
        if name.startswith("strata_bm"):
            assert stock_cbs[7] == 16 * 2048 and cbs[7] == pages * 2048
        torch.testing.assert_close(stock[name], fast[name], rtol=0, atol=0, msg=f"{case} {name}")
        if release is not None:
            torch.testing.assert_close(fast[name], release[name], rtol=0, atol=0, msg=f"v0.1.5 {case} {name}")
    return sum(result.numel() for result in fast.values())


@pytest.mark.parametrize("case", CASES)
def test_fast_compute_matches_stock(device, tmp_path, monkeypatch, case):
    compare_modes(device, fixture_prefix(tmp_path / "experts", case), monkeypatch, case)


@pytest.mark.parametrize("codec", (CODEC_S2K, CODEC_S3K), ids=("s2_k", "s3_k"))
@pytest.mark.parametrize("mode", (3, 1))
def test_full_glm_width_matches_stock(device, tmp_path, monkeypatch, codec, mode):
    real = os.environ.get("STRATA_TEST_GLM_EXPERTS")
    if real:
        prefix = Path(real) / f"s{codec}.mckp"
    else:
        prefix = fixture_prefix(tmp_path / "experts", GLM_CASE, (codec,) * EXPERTS)
    manifest = json.loads(prefix.with_suffix(".mckp.json").read_text())
    assert (manifest["H"], manifest["I"], manifest["E"]) == (4096, 2048, EXPERTS)
    assert [record["codec"] for record in manifest["records"]] == [codec] * EXPERTS
    with prefix.with_suffix(".mckp.bin").open("rb") as stream:
        fixture_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    assert fixture_hash == manifest["codes_sha256"]

    release = None
    baseline = os.environ.get("STRATA_TEST_GLM_V015")
    if baseline:
        root = Path(baseline)
        receipt = json.loads((root / f"s{codec}.json").read_text())
        assert receipt["head"] == "958110cb22d910dc546738dd9ce8658c75ea9451" and receipt["fixture_sha256"] == fixture_hash
        reference_file = root / f"s{codec}.npz"
        with reference_file.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["words_sha256"]
        with np.load(reference_file, allow_pickle=False) as words:
            release = {name: torch.from_numpy(words[name]) for name in words.files}
        assert sum(tensor.numel() for tensor in release.values()) == 401408
    count = compare_modes(device, prefix, monkeypatch, GLM_CASE, force_single=mode == 1, release=release)
    assert count == 401408
    print(f"GLM S{codec}_K mode={mode} words={count} fixture={fixture_hash} release_reference={release is not None}")
