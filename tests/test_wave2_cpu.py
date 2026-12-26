#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline Wave 2 gate: metadata, real loader ABI, shard replay, and FP32 parity."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import platform
import py_compile
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from tt_strata.wave2 import ROOT

from tt_strata.format import tensix_format as sf

from tt_strata.generic.arch_adapters import MODELS, Adapter, default_meta_dir, read_index
from tt_strata.generic.codecs import (
    _pack_strata,
    _pack_tile,
    bf16_bits,
    fwht128,
)
from tt_strata.generic.layout import codec_plan, matrix_bytes
from tt_strata.generic.stream_pack_strata_ep4 import RankStore
from tests.test_strata_generic_cpu import write_safetensors
from tt_strata.wave2.bh_store import (
    REQUIRED,
    BankImage,
    atomic_json,
    loader_schema,
    pack_codes,
    pack_scales,
    validate_image,
)
from tt_strata.wave2.cpu_reference import SyntheticLayer, pcc
from tt_strata.wave2.device_runtime import down_kw
from tt_strata.wave2.model_specs import PROFILES, ModelSpec
from tt_strata.wave2.run_stream_pack import (
    managed_cache,
    private_local_shard,
    source_revision,
    stream_pack,
)
from tt_strata.wave2.runner_common import (
    QUALITY,
    PowerSampler,
    load_tokenizer,
    quality_suite,
    trace_parity,
)

torch.set_num_threads(min(4, os.cpu_count() or 1))
REPORT = {
    "validation": "offline CPU; no Wave 2 silicon measurements",
    "parity": [],
    "metadata": {},
}
SOURCE = ROOT / "tt_strata/kernels/strata_moe.py"


@contextmanager
def upstream_loader():
    """Execute the actual loader with only its DMA boundary replaced by CPU copies."""
    tt = MagicMock(name="ttnn_dma_boundary")
    tt.from_torch.side_effect = lambda x, **kw: x.clone()
    with patch.dict(sys.modules, {"ttnn": tt}):
        name = "wave2_loader_under_test"
        module_spec = importlib.util.spec_from_file_location(name, SOURCE)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        device = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8, y=1))
        yield module, device, tt


def image_array(image, part):
    record = image.meta["tensors"][part]
    with image.bin.open("rb") as file:
        file.seek(record["off"])
        return np.frombuffer(file.read(record["nbytes"]), np.uint8).reshape(
            record["shape"]
        )


def undo_upload_pages(value, image, part):
    arr = value.numpy()
    if part.endswith("meta"):
        return arr
    rows, width = image.meta[part + "_r"], image.meta[part + "_wrow"]
    banks = image.meta["banks"]
    ranks, page_rows, columns = arr.shape
    linear = arr.reshape(ranks, page_rows, banks, columns // banks).transpose(0, 2, 1, 3).reshape(ranks, banks, -1)
    assert not linear[..., rows * width:].any()
    return linear[..., :rows * width].reshape(ranks, banks, rows, width).transpose(0, 2, 1, 3).reshape(ranks, rows, banks * width)


def make_fixture(root):
    """Two tiny real-format MoE layers with all required source keys."""
    root.mkdir()
    c = {
        "model_type": "qwen3_moe",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 32,
        "num_experts_per_tok": 2,
        "vocab_size": 128,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "norm_topk_prob": True,
        "rope_theta": 10000,
    }
    a = Adapter(MODELS["qwen3-235b-a22b-instruct-2507"], c)
    names = [a.embed_name, a.head_name, a.norm_name]
    for layer in range(2):
        pre = f"model.layers.{layer}."
        names += [
            pre + n
            for n in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "mlp.gate.weight",
            )
        ]
        names += [pre + f"self_attn.{p}_proj.weight" for p in "qkvo"]
        names += [pre + f"self_attn.{p}_norm.weight" for p in "qk"]
        names += [
            pre + f"mlp.experts.{e}.{p}_proj.weight"
            for e in range(32)
            for p in ("gate", "up", "down")
        ]
    rng = np.random.default_rng(231)
    shards = {f"part{n}.safetensors": {} for n in range(3)}
    weight_map = {}
    for pos, name in enumerate(names):
        t = a.spec(name)
        shard = f"part{pos % 3}.safetensors"
        value = bf16_bits(rng.normal(0, 0.04, t.shape).astype(np.float32))
        shards[shard][name] = "BF16", value
        weight_map[name] = shard
    for name, tensors in shards.items():
        write_safetensors(root / name, tensors)
    (root / "config.json").write_text(json.dumps(c))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    index = read_index(root / "model.safetensors.index.json")
    return ModelSpec.from_adapter("qwen3_235b", a, index), a, index


class TestMetadata(unittest.TestCase):
    def test_every_python_compiles(self):
        with tempfile.TemporaryDirectory(prefix="qb-wave2-compile-") as temp:
            files = sorted((ROOT / "tt_strata/wave2").rglob("*.py")) + sorted((ROOT / "tt_strata/generic").rglob("*.py"))
            for n, file in enumerate(files):
                py_compile.compile(
                    str(file), cfile=str(Path(temp) / f"{n}.pyc"), doraise=True
                )
        REPORT["py_compile_files"] = len(files)

    def test_all_ten_real_configs_and_indexes(self):
        expected = {
            "qwen35_122b": (48, 256, 8, 1024, 3072, "softmax", 36, 0),
            "nemotron3_super_120b": (88, 512, 22, 5376, 1024, "sigmoid", 0, 40),
            "nemotron35_super_vl_120b": (88, 512, 22, 5376, 1024, "sigmoid", 0, 40),
            "glm45_air": (46, 128, 8, 1408, 4096, "sigmoid", 0, 0),
            "solar_open_100b": (48, 128, 8, 1280, 4096, "sigmoid", 0, 0),
            "devstral2_123b": (88, 0, 0, 0, 12288, "softmax", 0, 0),
            "qwen3_235b": (94, 128, 8, 0, 4096, "softmax", 0, 0),
            "step37_flash": (45, 288, 8, 1280, 4096, "sigmoid", 0, 0),
            "solar_open2_250b": (48, 320, 8, 1280, 4096, "sigmoid", 0, 0),
            "k_exaone_236b": (48, 128, 8, 2048, 6144, "sigmoid", 0, 0),
        }
        if not (default_meta_dir(PROFILES["glm45_air"].meta) / "config.json").is_file():
            self.skipTest("local model metadata directory not present; set TT_STRATA_META_DIR")
        fit_path = ROOT / "fit_matrix_100b_250b.json"
        fit = json.loads(fit_path.read_text())["models"] if fit_path.is_file() else None
        for slug, profile in PROFILES.items():
            with self.subTest(model=slug):
                s, a, index = ModelSpec.load(slug)
                report = s.validate(a, index)
                got = (
                    len(s.layers),
                    s.experts,
                    s.top_k,
                    s.shared,
                    s.latent,
                    s.router,
                    sum(layer.kind == "gdn" for layer in s.layers),
                    sum(layer.kind == "mamba" for layer in s.layers),
                )
                self.assertEqual(got, expected[slug])
                self.assertEqual(set(a.inventory(index)), set(index["weight_map"]))
                if fit is not None:
                    self.assertEqual(s.index_sha256, fit[profile.meta]["index_sha256"])
                    self.assertEqual(
                        s.tensor_count, fit[profile.meta]["index_tensor_count"]
                    )
                if s.experts:
                    kw = down_kw(s.expert_hidden)
                    self.assertEqual((s.expert_hidden // 32) % kw, 0)
                    self.assertEqual((s.expert_hidden // 32 // kw) % 2, 0)
                if a.family == "qwen3_5_moe":
                    self.assertEqual(
                        [layer.kind for layer in s.layers],
                        ["gdn", "gdn", "gdn", "attention"] * 12,
                    )
                    self.assertEqual(s.layers[3].rotary_dim, 64)
                    self.assertEqual(s.norm_offset, 1)
                if a.family == "glm4_moe":
                    self.assertTrue(
                        all(
                            (not layer.rope_interleaved) and layer.rotary_dim == 64
                            for layer in s.layers
                        )
                    )
                if a.family == "solar_open2":
                    self.assertEqual(
                        [
                            i
                            for i, layer in enumerate(s.layers)
                            if layer.kind == "attention"
                        ],
                        a.c["gqa_layers"],
                    )
                    self.assertTrue(all(layer.rotary_dim == 0 for layer in s.layers))
                if a.family == "step3p7":
                    self.assertEqual(
                        [i for i, layer in enumerate(s.layers) if layer.moe],
                        list(range(3, 45)),
                    )
                    self.assertEqual(
                        {
                            (
                                layer.q_heads,
                                layer.window,
                                layer.rotary_dim,
                                layer.rope_scaled,
                            )
                            for layer in s.layers
                        },
                        {(64, 0, 64, True), (96, 512, 128, False)},
                    )
                    self.assertEqual(s.norm_offset, 1)
                if a.family == "nemotron_h":
                    self.assertEqual(
                        sum(layer.kind == "attention" for layer in s.layers), 8
                    )
                    self.assertTrue(all(layer.rotary_dim == 0 for layer in s.layers))
                if a.family == "exaone_moe":
                    self.assertEqual(
                        [(layer.window, layer.rotary_dim) for layer in s.layers],
                        [(128, 128), (128, 128), (128, 128), (0, 0)] * 12,
                    )
                REPORT["metadata"][slug] = report
                if profile.mode == "mckp":
                    inv = a.inventory(index)
                    plan, fixed = codec_plan(a, inv, profile.mode, profile.bpw)
                    self.assertIsNone(fixed)
                    self.assertEqual(set(plan.values()), {"bfp4_r", "s2_k", "s3_k"})
                    weights = sum(
                        t.params
                        for t in inv.values()
                        if t.precision == "expert" and not t.auxiliary
                    )
                    cost = sum(
                        (
                            matrix_bytes((a.h, a.i), codec)
                            + 2 * matrix_bytes((a.i, a.h), codec)
                        )
                        for (aux, _, _), codec in plan.items()
                        if not aux
                    )
                    self.assertLessEqual(cost * 800, weights * profile.bpw)

    def test_model_spec_rejects_missing_projection_and_modified_fields(self):
        if not (default_meta_dir(PROFILES["glm45_air"].meta) / "config.json").is_file():
            self.skipTest("local model metadata directory not present; set TT_STRATA_META_DIR")
        s, a, index = ModelSpec.load("glm45_air")
        with self.assertRaises(ValueError):
            replace(s, top_k=4).validate(a, index)
        bad = dict(index, weight_map=dict(index["weight_map"]))
        del bad["weight_map"]["model.layers.1.mlp.experts.127.down_proj.weight"]
        broken = ModelSpec.from_adapter(s.slug, a, bad)
        with self.assertRaisesRegex(ValueError, "incomplete expert"):
            broken.validate(a, bad)


class TestLayout(unittest.TestCase):
    def test_compiled_cpp_tail_addresses_decode_real_packed_words(self):
        import shutil

        compiler = shutil.which("clang++") or shutil.which("c++")
        self.assertIsNotNone(
            compiler, "A C++ compiler is required for the mixed prefill address gate"
        )
        with tempfile.TemporaryDirectory(prefix="qb-wave2-cpp-") as temp:
            root = Path(temp)
            program = root / "check.cpp"
            program.write_text("""#include <iostream>
#include "mixed_layout.h"
template<unsigned IT> void emit(unsigned cols) {
    for(unsigned c=0;c<cols;++c) for(unsigned b=0;b<(IT+15)/16;++b) {
        auto r=wave2::code_word<IT>(c,cols,b);
        std::cout<<IT<<" "<<c<<" "<<b<<" "<<r.low_index<<" "<<r.low_shift<<" "
                 <<r.high_index<<" "<<r.high_shift<<" "<<r.count<<"\\n";
    }
}
int main(){emit<40>(5);emit<48>(5);emit<64>(5);}
""")
            compiled = subprocess.run(
                [
                    compiler,
                    "-std=c++20",
                    "-O2",
                    "-I",
                    str(ROOT / "tt_strata/wave2/kernels"),
                    str(program),
                    "-o",
                    str(root / "check"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            lines = subprocess.check_output(
                [str(root / "check")], text=True
            ).splitlines()
            rng = np.random.default_rng(402)
            fixtures = {}
            for it in (40, 48, 64):
                q = rng.integers(0, 8, (it * 32, 5 * 32), dtype=np.uint8)
                lo, hi = pack_codes(q, 3)
                faces = (
                    q.reshape(it, 2, 16, 5, 2, 16)
                    .transpose(0, 3, 1, 4, 2, 5)
                    .reshape(it, 5, 1024)
                )
                fixtures[it] = faces, np.frombuffer(lo, "<u4"), np.frombuffer(hi, "<u4")
            for line in lines:
                it, c, block, li, ls, hi, hs, count = map(int, line.split())
                faces, low, high = fixtures[it]
                lw, hw = (
                    low[li * 1024 : (li + 1) * 1024],
                    high[hi * 1024 : (hi + 1) * 1024],
                )
                self.assertEqual(len(lw), 1024)
                self.assertEqual(len(hw), 1024)
                for j in range(count):
                    recovered = ((lw >> (ls + 2 * j)) & 3) | (
                        ((hw >> (hs + j)) & 1) << 2
                    )
                    np.testing.assert_array_equal(recovered, faces[block * 16 + j, c])

    def test_compact_bank_bytes_against_torch_including_shared_tails(self):
        rng = np.random.default_rng(101)
        for k in (128, 256, 640, 768, 1024, 1280, 1536, 2048):
            for n in (32, 96):
                for bits in (2, 3):
                    codes = rng.integers(0, 1 << bits, (k, n), dtype=np.uint8)
                    lo, hi = pack_codes(codes, bits)
                    ref_lo, ref_hi = sf.pack_strata_bank_codes(
                        torch.from_numpy(codes), bits
                    )
                    self.assertEqual(lo, ref_lo.numpy().tobytes(), (k, n, bits))
                    self.assertEqual(
                        hi, b"" if ref_hi is None else ref_hi.numpy().tobytes()
                    )
                scales = bf16_bits(
                    rng.uniform(0.01, 0.3, (n, k // 64)).astype(np.float32)
                )
                ref = sf.pack_scales_compact_bank(
                    torch.from_numpy(scales).view(torch.bfloat16)
                )
                self.assertEqual(pack_scales(scales), ref.numpy().tobytes())

    def test_native_bfp4_prepacker_is_bit_exact_ps1_and_ps3(self):
        from tt_strata.packers.prepack_bfp4_bh_ep4 import prepack_one

        rng = np.random.default_rng(102)
        for ps in (1, 3):
            with (
                self.subTest(gu_ps=ps),
                tempfile.TemporaryDirectory(prefix="qb-wave2-abi-") as temp,
            ):
                root = Path(temp)
                h, i, e = 256, 1280, 4
                image = BankImage(
                    root / "direct.bfp4.bin", h, i, e, ["bfp4_r"] * e, ps=ps
                )
                image.create()
                legacy = root / "reference.bfp4.bin"
                with legacy.open("wb") as file:
                    for expert in range(e):
                        g, u, d = [
                            rng.normal(0, 0.04, shape).astype(np.float32)
                            for shape in ((i, h), (i, h), (h, i))
                        ]
                        gt, ut, dt = [
                            np.frombuffer(
                                _pack_tile(fwht128(w).T, 4), np.uint8
                            ).reshape(w.shape[1] // 32, w.shape[0] // 32, 576)
                            for w in (g, u, d)
                        ]
                        file.write(np.stack([gt, ut], axis=2).tobytes())
                        file.write(dt.tobytes())
                        # Reverse arrival and repeated writes exercise the merge mask.
                        image.write_projection(expert, "up", u)
                        image.write_projection(expert, "down", d)
                        image.write_projection(expert, "gate", g)
                        image.write_projection(expert, "up", u)
                with upstream_loader() as (sm, device, _):
                    direct = sm.pack_layer_from_bfp4_store(device, legacy, H=h, I=i, E=e, chips=4, gu_ps=ps)
                prepack_one(legacy, H=h, I=i, E=e, gu_ps=ps)
                suffix = "" if ps == 1 else f"_ps{ps}"
                self.assertEqual(
                    image.bin.read_bytes(),
                    Path(str(legacy) + f".bh_ep4{suffix}.bin").read_bytes(),
                )
                self.assertTrue(REQUIRED <= validate_image(image.json).keys())
                with upstream_loader() as (sm, device, _):
                    # The base .bfp4.bin is deliberately absent: fallback cannot pass.
                    self.assertFalse(image.prefix.exists())
                    packed = sm.pack_layer_from_bfp4_store(
                        device, image.prefix, H=h, I=i, E=e, chips=4, gu_ps=ps
                    )
                    for part in ("gu", "gu_meta", "dn", "dn_meta"):
                        expected = image_array(image, part)
                        np.testing.assert_array_equal(undo_upload_pages(direct[part], image, part), expected)
                        np.testing.assert_array_equal(
                            undo_upload_pages(packed[part], image, part), expected,
                        )

    def test_mixed_loader_fallback_and_dma_agree_on_real_bytes(self):
        rng = np.random.default_rng(103)
        with tempfile.TemporaryDirectory(prefix="qb-wave2-mixed-") as temp:
            root = Path(temp)
            h, i, e = 256, 1280, 8
            codecs = ["s2_k"] * 4 + ["s3_k"] * 4
            image = BankImage(root / "direct.mckp", h, i, e, codecs)
            image.create()
            records, pos = [], 0
            with (root / "reference.mckp.bin").open("wb") as file:
                for expert in range(e):
                    matrices = [
                        rng.normal(0, 0.04, shape).astype(np.float32)
                        for shape in ((i, h), (i, h), (h, i))
                    ]
                    bits = 2 if codecs[expert] == "s2_k" else 3
                    for projection, value in zip(
                        ("up", "gate", "down"), (matrices[1], matrices[0], matrices[2])
                    ):
                        image.write_projection(expert, projection, value)
                    raws = [
                        _pack_strata(fwht128(w), bits)
                        for w in (np.concatenate(matrices[:2]), matrices[2])
                    ]
                    lens = [
                        2 * i * h * bits // 8,
                        2 * i * h // 64 * 2,
                        h * i * bits // 8,
                        h * i // 64 * 2,
                    ]
                    records.append(
                        {"e": expert, "codec": bits, "off": pos, "lens": lens}
                    )
                    for raw in raws:
                        file.write(raw)
                        pos += len(raw)
            (root / "reference.mckp.json").write_text(
                json.dumps({"H": h, "I": i, "E": e, "records": records})
            )
            with upstream_loader() as (sm, device, _):
                expected = sm.pack_layer_from_mixed_store(
                    device, root / "reference.mckp", H=h, I=i, E=e, chips=4
                )
                direct = sm.pack_layer_from_mixed_store(
                    device, image.prefix, H=h, I=i, E=e, chips=4
                )
                for part in ("gu", "gu_meta", "dn", "dn_meta"):
                    actual = image_array(image, part)
                    np.testing.assert_array_equal(
                        undo_upload_pages(expected[part], image, part), actual, err_msg=part
                    )
                    np.testing.assert_array_equal(
                        undo_upload_pages(direct[part], image, part), actual
                    )
            schema = loader_schema(SOURCE)
            self.assertEqual(
                set(schema),
                {"pack_layer_from_bfp4_store", "pack_layer_from_mixed_store"},
            )
            for fields in schema.values():
                self.assertTrue(fields <= image.meta.keys())

    def test_corrupt_header_and_truncated_binary_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="qb-wave2-bad-") as temp:
            image = BankImage(Path(temp) / "x.bfp4.bin", 256, 256, 4, ["bfp4_r"] * 4)
            image.create()
            with image.bin.open("r+b") as file:
                file.truncate(image.nbytes - 1)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                validate_image(image.json)


class TestForward(unittest.TestCase):
    def test_fp32_vs_resident_bytes_five_families_both_modes(self):
        for slug in (
            "glm45_air",
            "qwen3_235b",
            "solar_open_100b",
            "qwen35_122b",
            "nemotron3_super_120b",
        ):
            if not (default_meta_dir(PROFILES[slug].meta) / "config.json").is_file():
                self.skipTest("local model metadata directory not present; set TT_STRATA_META_DIR")
            spec, _, _ = ModelSpec.load(slug)
            layer = SyntheticLayer(spec)
            ref, branch, ids = layer.forward()
            for mode, threshold in (("bfp4_r", 0.99), ("mckp", 0.97)):
                with (
                    self.subTest(model=slug, mode=mode),
                    tempfile.TemporaryDirectory(prefix="qb-wave2-forward-") as temp,
                ):
                    (q, qb, qi), _image = layer.packed_forward(Path(temp), mode)
                    # The BFP8 mixer can move scores across the top-k boundary.
                    retained = sum(
                        len(set(original) & set(packed))
                        for original, packed in zip(ids, qi, strict=True)
                    )
                    self.assertGreaterEqual(retained, ids.size - len(ids))
                    value, branch_pcc = pcc(ref, q), pcc(branch, qb)
                    self.assertGreater(value, threshold)
                    row = {
                        "model": slug,
                        "mode": mode,
                        "layer_pcc": value,
                        "branch_pcc": branch_pcc,
                        "router_picks_retained": retained,
                        "router_picks_total": ids.size,
                        "threshold": threshold,
                        "hidden": 128,
                        "expert_intermediate": 256,
                        "experts": 32,
                    }
                    REPORT["parity"].append(row)
                    print(json.dumps(row), flush=True)


class TestStreaming(unittest.TestCase):
    def test_raw_cache_reaps_only_its_uncommitted_shards_and_resume_keeps_revision(
        self,
    ):
        with tempfile.TemporaryDirectory(prefix="qb-wave2-cache-") as temp:
            root = Path(temp)
            out = root / "output"
            with managed_cache(root, out) as cache:
                orphan = cache / "shard-0a1b2c3d"
                orphan.mkdir()
                (orphan / "source.safetensors").write_bytes(b"interrupted download")
                (cache / "metadata").write_text("config")
                with self.assertRaisesRegex(ValueError, "owns this raw shard cache"):
                    with managed_cache(root, out):
                        pass
            with managed_cache(root, root / "another-output"):
                self.assertTrue(orphan.is_dir())
            with managed_cache(root, out):
                self.assertFalse(orphan.exists())
                self.assertTrue((cache / "metadata").is_file())
            self.assertEqual(source_revision(out, None), "main")
            out.mkdir()
            (out / "pack_state.json").write_text(
                json.dumps({"signature": {"revision": "abc123"}})
            )
            self.assertEqual(source_revision(out, None), "abc123")
            self.assertEqual(source_revision(out, "main"), "main")

    def test_devstral_fp8_weights_and_scales_across_three_shards_resume(self):
        with tempfile.TemporaryDirectory(prefix="qb-wave2-fp8-") as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            c = {
                "model_type": "ministral3",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 128,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-5,
                "quantization_config": {"quant_method": "fp8"},
            }
            adapter = Adapter(MODELS["devstral-2-123b-instruct-2512"], c)
            matrices = [
                "model.layers.0.self_attn." + p + "_proj.weight" for p in "qkvo"
            ]
            matrices += [
                "model.layers.0.mlp." + p + "_proj.weight"
                for p in ("gate", "up", "down")
            ]
            shards = {
                name: {} for name in ("a.safetensors", "b.safetensors", "c.safetensors")
            }
            for name in (
                adapter.embed_name,
                adapter.head_name,
                adapter.norm_name,
                "model.layers.0.input_layernorm.weight",
                "model.layers.0.post_attention_layernorm.weight",
            ):
                shape = adapter.spec(name).shape
                shards["a.safetensors"][name] = (
                    "BF16",
                    bf16_bits(np.ones(shape, np.float32)),
                )
            for name in matrices:
                shards["a.safetensors"][name] = (
                    "F8_E4M3",
                    np.full(adapter.spec(name).shape, 0x38, np.uint8),
                )
                shards["b.safetensors"][
                    adapter.sidecar_key(name, "weight_scale_inv")
                ] = "BF16", bf16_bits(np.array(0.5, np.float32))
                shards["c.safetensors"][
                    adapter.sidecar_key(name, "activation_scale")
                ] = "BF16", bf16_bits(np.array(1.0, np.float32))
            weight_map = {}
            for shard, tensors in shards.items():
                write_safetensors(source / shard, tensors)
                weight_map.update({name: shard for name in tensors})
            index_file = source / "model.safetensors.index.json"
            index_file.write_text(json.dumps({"weight_map": weight_map}))
            index = read_index(index_file)
            spec = ModelSpec.from_adapter("devstral2_123b", adapter, index)

            def acquire(shard):
                return private_local_shard(source, root / "cache", shard, 0)

            kwargs = {
                "mode": "bfp4",
                "minimum": 0,
                "target": 450,
                "progress": lambda *_: None,
            }
            out = root / "packed"
            state = stream_pack(
                spec, adapter, index, out, acquire, stop_after_shards=1, **kwargs
            )
            self.assertEqual(len(state["pending"]), len(matrices))
            stream_pack(spec, adapter, index, out, acquire, **kwargs)
            store = object.__new__(RankStore)
            store.root = out
            store.manifest = json.loads((out / "manifest.json").read_text())
            store.records = store.manifest["records"]
            for name in matrices:
                np.testing.assert_array_equal(
                    store.tensor(name),
                    np.full(adapter.spec(name).shape, 0.5, np.float32),
                )
            self.assertFalse(list((out / "pending").iterdir()))

    def test_one_shard_resume_and_replay_match_uninterrupted_store(self):
        with tempfile.TemporaryDirectory(prefix="qb-wave2-resume-") as temp:
            root = Path(temp)
            spec, adapter, index = make_fixture(root / "source")
            active, maximum, acquired = 0, 0, []

            @contextmanager
            def acquire(shard):
                nonlocal active, maximum
                active += 1
                maximum = max(maximum, active)
                try:
                    with private_local_shard(
                        root / "source", root / "raw", shard, 0
                    ) as path:
                        acquired.append(shard)
                        yield path
                    self.assertFalse(path.exists())
                finally:
                    active -= 1

            kwargs = {
                "mode": "bfp4_r",
                "target": 450,
                "minimum": 0,
                "revision": "local:test",
                "progress": lambda *_: None,
            }
            full, resumed = root / "full", root / "resumed"
            stream_pack(spec, adapter, index, full, acquire, **kwargs)
            state = stream_pack(
                spec, adapter, index, resumed, acquire, stop_after_shards=1, **kwargs
            )
            self.assertEqual(len(state["completed_shards"]), 1)
            committed_shard = state["completed_shards"][0]
            with (resumed / "rank0.bin").open("ab") as file:
                file.write(b"uncommitted bytes")
            original = BankImage.apply_writes
            calls = 0

            def interrupt(image, *args):
                nonlocal calls
                original(image, *args)
                calls += 1
                if calls == 2:
                    raise OSError("injected mid-shard interruption")

            with (
                patch.object(BankImage, "apply_writes", interrupt),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                stream_pack(spec, adapter, index, resumed, acquire, **kwargs)
            acquired.clear()
            final = stream_pack(spec, adapter, index, resumed, acquire, **kwargs)
            self.assertTrue(final["complete"])
            self.assertNotIn(committed_shard, acquired)
            self.assertEqual(maximum, 1)
            self.assertEqual(active, 0)
            self.assertFalse(list((root / "raw").glob("*")))
            for path in full.rglob("*.bin"):
                self.assertEqual(
                    path.read_bytes(), (resumed / path.relative_to(full)).read_bytes()
                )
            self.assertEqual(
                json.loads((full / "manifest.json").read_text()),
                json.loads((resumed / "manifest.json").read_text()),
            )
            before = len(acquired)
            stream_pack(spec, adapter, index, resumed, acquire, **kwargs)
            self.assertEqual(len(acquired), before)
            with self.assertRaisesRegex(ValueError, "signature"):
                stream_pack(
                    spec, adapter, index, resumed, acquire, **(kwargs | {"target": 325})
                )

    def test_cli_requires_deletion_and_200_gib(self):
        command = [
            sys.executable,
            "-m",
            "tt_strata.wave2.run_stream_pack",
            "--model",
            "glm45_air",
            "--plan",
        ]
        missing = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("--delete-raw-shards", missing.stderr)
        small = subprocess.run(
            command + ["--delete-raw-shards", "--min-free-gib", "199"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(small.returncode, 0)
        self.assertIn("at least 200", small.stderr)


class TestHarness(unittest.TestCase):
    def test_prefill_embedding_leaves_l1_for_the_residual(self):
        from tt_strata import kernels
        from tt_strata.wave2.device_runtime import DeviceModel

        host = SimpleNamespace(spec=SimpleNamespace(hidden=12288), embedding=object())
        tt = MagicMock()
        sm = MagicMock()
        with patch.dict(sys.modules, {"ttnn": tt}), patch.object(
            kernels, "strata_moe", sm, create=True
        ):
            for rows in (1, 32, 512, 4096):
                with self.subTest(rows=rows):
                    ids = SimpleNamespace(shape=(1, rows))
                    DeviceModel.embed(host, ids)
                    tt.reshape.assert_called_with(
                        tt.embedding.return_value, (1, 1, rows, 3072)
                    )
                    sm.all_gather_mesh.assert_called_with(
                        tt.reshape.return_value, 4,
                        memory_config=None if rows == 1 else tt.DRAM_MEMORY_CONFIG,
                    )

    def test_nemotron_relu2_dispatches_all_22_picks_in_expert_buckets(self):
        from tt_strata import kernels
        from tt_strata.runners import bh_tp4_ops

        from tt_strata.wave2.device_runtime import StrataMoE

        moe = object.__new__(StrataMoE)
        moe.host = SimpleNamespace(
            spec=SimpleNamespace(latent=128, expert_hidden=256, top_k=22), h128=None
        )
        moe.latent_in = "identity"
        moe.P, moe.up_P = {"E_loc": 128}, {"E_loc": 128}
        x = torch.linspace(-0.5, 0.5, 32 * 128).reshape(1, 1, 32, 128)
        ids = torch.arange(22).repeat(3, 1).reshape(1, 1, 3, 22)
        weights = torch.softmax(ids.float() / 12, dim=-1)
        used = []

        def bucket(ids, weights, pack, *, T, k, max_buckets):
            self.assertEqual((T, k), (3, 22))
            self.assertIs(pack, moe.P)
            descriptors = torch.full((1, 1, max_buckets, 64), 65535, dtype=torch.int32)
            picks = torch.zeros(1, 1, max_buckets, 32)
            for bucket_id, expert in enumerate(range(k)):
                descriptors[0, 0, bucket_id, :2] = torch.tensor([expert, T])
                descriptors[0, 0, bucket_id, 32 : 32 + T] = torch.arange(T)
                picks[0, 0, bucket_id, :T] = weights[0, 0, :, expert]
            return k, descriptors, picks

        def matmul(h, packed, count, desc, *, max_buckets):
            used.append(packed)
            result = torch.zeros(
                1, 1, max_buckets * 32, 256 if packed is moe.up_P else 128
            )
            for bucket_id in range(count):
                scale = float(desc[0, 0, bucket_id, 0] + 1)
                rows = slice(bucket_id * 32, (bucket_id + 1) * 32)
                result[..., rows, :] = (
                    h[..., rows, :].repeat(1, 1, 1, 2) * scale
                    if packed is moe.up_P
                    else h[..., rows, :128] / scale
                )
            return result

        def scatter(h, count, _desc, picks, *, T, t_pad, H, max_buckets):
            out = torch.zeros(1, 1, t_pad, H)
            for bucket_id in range(count):
                out[..., :T, :] += (
                    h[..., bucket_id * 32 : bucket_id * 32 + T, :]
                    * picks[:, :, bucket_id, :T, None]
                )
            return out

        sp = SimpleNamespace(
            bucket_local_experts=bucket,
            _down_bfp4_batch=matmul,
            _scatter_add_buckets=scatter,
            _fwht128_batched_tile=lambda v, *_args, **_kwargs: v,
        )
        tt = SimpleNamespace(
            typecast=lambda v, dtype: v.to(dtype),
            float32=torch.float32,
            uint32=torch.int64,
            reshape=torch.reshape,
            clamp=torch.clamp,
            relu=torch.relu,
            square=torch.square,
            embedding=lambda i, table, **_: torch.nn.functional.embedding(i, table),
            to_layout=lambda v, _: v,
            TILE_LAYOUT=object(),
        )
        with (
            patch.object(kernels, "strata_moe_prefill", sp, create=True),
            patch.object(bh_tp4_ops, "local_linear", side_effect=lambda v, _: v),
            patch.dict(sys.modules, {"ttnn": tt}),
        ):
            result = moe.relu2_batch(x, ids, weights, 3)
        self.assertEqual(used, [moe.up_P, moe.P])
        coefficient = (weights * (ids + 1)).sum(-1, keepdim=True)
        torch.testing.assert_close(
            result[..., :3, :], torch.relu(x[..., :3, :]).square() * coefficient
        )
        self.assertEqual(torch.count_nonzero(result[..., 3:, :]), 0)

    def test_sliding_positions_match_the_retained_pages_across_wraparound(self):
        from tt_strata.wave2.device_runtime import DeviceModel, sliding_position

        for window, blocks in ((128, 5), (512, 17)):
            for position in (0, 31, 32, 127, 128, 159, 160, 511, 512, 4096, 32767):
                relative, phase = sliding_position(position, blocks)
                table = [(phase + i) % blocks for i in range(blocks)]
                for absolute in range(max(0, position + 1 - window), position + 1):
                    logical = relative - (position - absolute)
                    self.assertGreaterEqual(logical, 0)
                    self.assertEqual(table[logical // 32], (absolute // 32) % blocks)
                    self.assertEqual(logical % 32, absolute % 32)
        model = object.__new__(DeviceModel)
        model.device, model.windows = object(), {128: 5, 512: 17}
        tt = SimpleNamespace(
            ReplicateTensorToMesh=lambda _: "replicate",
            from_torch=lambda t, **_: t,
            int32=torch.int32,
            uint32=torch.uint32,
            ROW_MAJOR_LAYOUT=object(),
        )
        with patch.dict(sys.modules, {"ttnn": tt}):
            args = model.inputs(77, 160, device=False)
        self.assertEqual(
            [a.tolist() for a in args[:5]],
            [[[77]], [160], [[160]], [128], [[1, 2, 3, 4, 0]]],
        )
        self.assertEqual(args[5].tolist(), [160])
        self.assertEqual(args[6].tolist(), [list(range(17))])

    def test_identical_rope_tables_are_shared(self):
        from tt_strata.wave2.device_runtime import DeviceModel

        model = object.__new__(DeviceModel)
        if not (default_meta_dir(PROFILES["step37_flash"].meta) / "config.json").is_file():
            self.skipTest("local model metadata directory not present; set TT_STRATA_META_DIR")
        model.spec, _, _ = ModelSpec.load("step37_flash")
        model.device, model.max_seq, model.rope_tables = object(), 32768, {}
        with patch(
            "tensix_runner.rope.HfRope", side_effect=lambda *_a, **_kw: object()
        ) as upload:
            self.assertIs(model.rope_for(0), model.rope_for(4))
            self.assertIs(model.rope_for(1), model.rope_for(2))
            self.assertIsNot(model.rope_for(0), model.rope_for(1))
            self.assertEqual(upload.call_count, 2)

    def test_decode_rope_shares_rows_only_within_one_step_and_table(self):
        from tt_strata.wave2.device_runtime import DeviceModel, GQAAttention

        model = object.__new__(DeviceModel)
        model.windows = {}
        model.embed = model.top1 = lambda x: x
        model.head_configs = lambda heads, width: {"rope": width}
        tables = [MagicMock(), MagicMock()]
        for table in tables:
            table.decode.side_effect = lambda idx, width: (idx, width)

        def layer(table, width):
            attention = object.__new__(GQAAttention)
            attention.host, attention.rope, attention.heads = model, table, 8
            attention.layer = SimpleNamespace(rotary_dim=width)

            def run(x, pos, idx, *, window_inputs, rope_rows):
                return x + [attention._decode_rope(idx, rope_rows)]

            return run

        model.layers = [layer(tables[0], 128), layer(tables[1], 64), layer(tables[0], 128)]
        model.reuse_decode_rope = True
        for i in [0, 4096]:
            self.assertEqual(model._body([], i, i), [(i, 128), (i, 64), (i, 128)])
        self.assertEqual([t.decode.call_count for t in tables], [2, 2])
        model.reuse_decode_rope = False
        model._body([], 0, 0)
        self.assertEqual([t.decode.call_count for t in tables], [4, 3])

    def test_full_decode_rope_keeps_head_shards(self):
        from tt_strata.wave2.device_runtime import GQAAttention

        attention = object.__new__(GQAAttention)
        attention.rope, attention.d = object(), 128
        attention.layer = SimpleNamespace(rotary_dim=128, rope_interleaved=False)
        tt = MagicMock()
        x, cos, sin = object(), object(), object()
        with patch.dict(sys.modules, {"ttnn": tt}):
            attention._rotate(x, cos, sin, decode=True, sharded=True)
            tt.experimental.rotary_embedding_hf.assert_called_once_with(x, cos, sin, is_decode_mode=True)
            tt.to_memory_config.assert_not_called()
            tt.slice.assert_not_called()
            attention.layer.rotary_dim = 64
            attention.host, attention.heads = MagicMock(), 8
            tt.to_memory_config.return_value.shape = (1, 8, 1, 128)
            attention._rotate(x, cos, sin, decode=True, sharded=True)
            self.assertEqual(tt.slice.call_count, 2)
            tt.concat.assert_called_once()

    def test_qwen35_uses_silu_with_the_strata_gdn_state_and_convolution(self):
        from tt_strata.runners.qwen38_runner import BlackholeQwen38GDN

        from tt_strata.wave2.device_runtime import qwen35_gdn

        host = SimpleNamespace(cfg=SimpleNamespace(k_dim=128, v_dim=128))
        tt = SimpleNamespace(reshape=torch.reshape, bfloat16=torch.bfloat16)
        verify = MagicMock()
        with (
            patch.object(BlackholeQwen38GDN, "__init__", return_value=None),
            patch.dict(
                sys.modules,
                {"ttnn": tt, "gdn_verify": SimpleNamespace(gated_delta_verify=verify)},
            ),
        ):
            gdn = qwen35_gdn(host, 0)
            gdn.model, gdn.state = host, object()
            gdn.kh_loc, gdn.vh_loc, gdn.kd_loc, gdn.conv_loc = 4, 16, 512, 3072
            gdn.conv_state_3d, gdn.conv_taps_3d, gdn.norm_3d = (
                object(),
                object(),
                object(),
            )
            gdn.eps = 1e-6
            for prefill, rows in ((True, 8), (False, 1)):
                result = gdn._run_verify_chunk(
                    torch.zeros(1, 1, rows, 5120),
                    object(),
                    object(),
                    rows,
                    is_prefill=prefill,
                )
                self.assertIs(result, verify.return_value)
                args, kwargs = verify.call_args
                self.assertEqual(args[0].shape, (1, rows, 5120))
                self.assertIs(args[3], gdn.state)
                self.assertEqual(args[4], None if prefill else [])
                self.assertEqual(
                    kwargs["conv"][:2], (gdn.conv_state_3d, gdn.conv_taps_3d)
                )
                self.assertEqual(kwargs["output_gate_type"], "silu")

    def test_glm_dense_tp4_padding_preserves_the_exact_mlp(self):
        from tt_strata.wave2.device_runtime import padded_mlp_ranks

        gen = torch.Generator().manual_seed(405)
        up, gate = [torch.randn(10944, 128, generator=gen) * 0.02 for _ in range(2)]
        down, x = (
            torch.randn(128, 10944, generator=gen) * 0.02,
            torch.randn(5, 128, generator=gen),
        )
        ups, downs, gates = padded_mlp_ranks(up, down, gate)
        self.assertEqual(ups[0].shape, (2752, 128))
        self.assertEqual(downs[0].shape, (128, 2752))
        expected = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
        actual = sum(
            (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ d.T
            for g, u, d in zip(gates, ups, downs)
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(down_kw(1408), 2)

    def test_solar_kda_device_step_matches_independent_fp32_recurrence(self):
        from tt_strata.wave2.solar_kda import SolarKDA

        rng = np.random.default_rng(403)
        mixer = object.__new__(SolarKDA)
        mixer.heads, mixer.dim, mixer.width, mixer.conv_k = 2, 32, 64, 4
        mixer.beta_scale, mixer.lower_bound = 2.0, -5.0
        mixer.host = SimpleNamespace(spec=SimpleNamespace(eps=1e-5))
        mixer.history = torch.zeros(1, 1, 3, 192)
        mixer.state = torch.zeros(1, 2, 32, 32)
        mixer.norm = torch.ones(1, 1, 1, 32)
        mixer.taps = [
            torch.from_numpy(rng.normal(0, 0.2, (1, 1, 1, 192)).astype(np.float32))
            for _ in range(4)
        ]
        mixer.dt = torch.from_numpy(
            rng.normal(0, 0.1, (1, 1, 1, 64)).astype(np.float32)
        )
        mixer.a = torch.full((1, 1, 1, 64), 0.3)

        def mul(a, b, dtype=None):
            value = torch.mul(a, b)
            return value.to(dtype) if dtype else value

        tt = SimpleNamespace(
            concat=lambda xs, dim: torch.cat(xs, dim),
            copy=lambda a, b: b.copy_(a),
            multiply=mul,
            add=torch.add,
            subtract=torch.subtract,
            silu=torch.nn.functional.silu,
            square=torch.square,
            sum=torch.sum,
            rsqrt=torch.rsqrt,
            neg=torch.neg,
            softplus=torch.nn.functional.softplus,
            exp=torch.exp,
            sigmoid=torch.sigmoid,
            clamp=torch.clamp,
            reshape=torch.reshape,
            transpose=torch.transpose,
            float32=torch.float32,
            rms_norm=lambda x, epsilon, weight: (
                x * torch.rsqrt((x * x).mean(-1, keepdim=True) + epsilon) * weight
            ),
        )
        history, state = (
            np.zeros((3, 192), np.float32),
            np.zeros((2, 32, 32), np.float32),
        )
        weights = np.stack([t.numpy().ravel() for t in mixer.taps])
        with patch.dict(sys.modules, {"ttnn": tt}):
            for _ in range(7):
                raw, f, g, b = [
                    rng.normal(0, 0.4, shape).astype(np.float32)
                    for shape in ((192,), (64,), (64,), (32,))
                ]
                window = np.concatenate((history, raw[None]), axis=0)
                conv = (window * weights).sum(0)
                conv = conv / (1 + np.exp(-conv))
                q, k, v = conv.reshape(3, 2, 32)
                q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(32)
                k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
                decay = np.maximum(
                    -0.3 * np.logaddexp(0, f + mixer.dt.numpy().ravel()), -5
                )
                state *= np.exp(decay).reshape(2, 32, 1)
                memory = (state * k[:, :, None]).sum(1)
                delta = (v - memory) * (2 / (1 + np.exp(-b[:2])))[:, None]
                state += k[:, :, None] * delta[:, None, :]
                out = (state * q[:, :, None]).sum(1)
                out /= np.sqrt((out * out).mean(-1, keepdims=True) + 1e-5)
                out = out.reshape(64) / (1 + np.exp(-g))
                actual = mixer._step(
                    *[torch.from_numpy(x.reshape(1, 1, 1, -1)) for x in (raw, f, g, b)]
                )
                np.testing.assert_allclose(
                    actual.numpy().ravel(), out, atol=1e-5, rtol=1e-5
                )
                np.testing.assert_allclose(
                    mixer.state.numpy()[0], state, atol=1e-6, rtol=1e-5
                )
                history = window[1:]

    def test_step_clips_after_silu_and_restores_original_sources(self):
        from tt_strata.wave2.device_runtime import step_clamp_order

        with patch.dict(sys.modules, {"ttnn": MagicMock(name="ttnn")}):
            from tt_strata.kernels import strata_moe as sm
            from tt_strata.kernels import strata_moe_prefill as sp

            before = sm._source, sp._source
            with step_clamp_order(True):
                for module, filename, role in (
                    (sm, "strata_moe_gu.cpp", "STRATA_GU_COMPUTE"),
                    (sp, "strata_moe_gu_bfp4_batch.cpp", "STRATA_BGU_COMPUTE"),
                    (sp, "strata_moe_gu_mckp_batch.cpp", "STRATA_BMGU_COMPUTE"),
                ):
                    text = module._source(filename, role)
                    if filename.endswith("mckp_batch.cpp"):
                        self.assertRegex(text, r"silu_tile\(2u \* p\);\s*\}?\s*smoe_mc::clamp_gu_")
                    else:
                        self.assertIn("CLAMP_AFTER_SILU = true;", text)
                        self.assertRegex(text, r"if constexpr \(CLAMP_AFTER_SILU\) \{\s*(?:smoe_c::|smoe_bc::)?clamp_gu_")
            self.assertIs(sm._source, before[0])
            self.assertIs(sp._source, before[1])

    def test_fp32_control_tensors_keep_their_original_precision(self):
        from tt_strata.wave2.device_runtime import WaveStore

        store = object.__new__(WaveStore)
        store.records = {"control": [{"codec": "fp32"}], "norm": [{"codec": "bf16"}]}
        source = np.array([0.12345678], np.float32)
        store.tensor = lambda _: source.copy()
        self.assertEqual(store.get("control").dtype, torch.float32)
        self.assertEqual(store.get("norm").dtype, torch.bfloat16)
        np.testing.assert_array_equal(store.get("control").numpy(), source)

    def test_trace_gate_uses_two_independent_sequences(self):
        class Model:
            def prefill(self, _):
                return 7

            def step(self, token, *, traced):
                return token + 1

            def capture(self, _):
                pass

        result = trace_parity(Model(), [1, 2])
        self.assertEqual((result["matched"], result["total"]), (32, 32))

        class Bad(Model):
            def step(self, token, *, traced):
                return token + (2 if traced else 1)

        parity = trace_parity(Bad(), [1, 2])
        self.assertFalse(parity["pass"])
        self.assertEqual((parity["matched"], parity["total"]), (0, 32))
        self.assertEqual(len(QUALITY), 8)

    def test_energy_integrates_each_physical_sensor_once(self):
        with tempfile.TemporaryDirectory(prefix="qb-wave2-power-") as temp:
            sensor = Path(temp) / "power1_input"
            sensor.write_text("100000000")
            p = PowerSampler([sensor, sensor])
            self.assertEqual(len(p.sensors), 1)
            p.samples = [(10.0, 100.0), (11.0, 120.0)]
            result = p.result(10, 10.2, 10.8)
            self.assertAlmostEqual(result["power_w"], 110.0)
            self.assertAlmostEqual(result["joules_per_token"], 6.6)
            self.assertIsNone(PowerSampler([]).result(10, 10, 11)["power_w"])

    def test_quality_uses_the_local_chat_template_and_scores_final_answers(self):
        if importlib.util.find_spec("tensix_runner") is None:
            self.skipTest("tensix_runner is not installed (it ships with tensix-runner)")
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {
            token: i
            for i, token in enumerate(
                (
                    "[UNK]",
                    "user",
                    "assistant",
                    "Paris",
                    "cold",
                    "서울",
                    "사과",
                    "95",
                    "156",
                    "10",
                    "[",
                    "1",
                    ",",
                    "2",
                    "3",
                    "]",
                    "<eos>",
                )
            )
        }
        with tempfile.TemporaryDirectory(prefix="qb-wave2-tokenizer-") as temp:
            root = Path(temp)
            raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            raw.pre_tokenizer = Whitespace()
            raw.save(str(root / "tokenizer.json"))
            (root / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<eos>"})
            )
            (root / "chat_template.jinja").write_text(
                "{{ messages[0].role }} {{ messages[0].content }} assistant"
            )
            cfg = {"eos_token_id": vocab["<eos>"]}
            store = SimpleNamespace(text_config=cfg, manifest={"config": cfg})
            tokenizer, chat_ids, eos = load_tokenizer(root, store)
            self.assertEqual(
                chat_ids("Paris"),
                [vocab[word] for word in ("user", "Paris", "assistant")],
            )
            self.assertEqual(eos, {vocab["<eos>"]})
            answers = [
                "Paris",
                "cold",
                "서울",
                "사과",
                "95",
                "156",
                "10",
                "[ 1 , 2 , 3 ]",
            ]
            with patch(
                "tt_strata.wave2.runner_common.generate",
                side_effect=(tokenizer.encode(answer).ids for answer in answers),
            ):
                result = quality_suite(object(), tokenizer, chat_ids, eos, traced=False)
            self.assertEqual((result["passed"], result["total"]), (8, 8))


class TestKernelRegressions(unittest.TestCase):
    def test_mixed_down_keeps_cb_wdeq_aligned_on_tail_blocks(self):
        src = (ROOT / "tt_strata/wave2/kernels/mixed_down.cpp").read_text()
        self.assertIn("cb_reserve_back(cb_wdeq, 16);", src)
        self.assertIn("cb_push_back(cb_wdeq, 16);", src)
        self.assertIn("cb_wait_front(cb_wdeq, 16);", src)
        self.assertIn("sm_ops::pop(cb_wdeq, 16);", src)
        self.assertNotIn("cb_reserve_back(cb_wdeq, COUNT);", src)
        self.assertNotIn("cb_push_back(cb_wdeq, COUNT);", src)

    def test_moe_bucketer_tables_live_in_scratch_cb_not_brisc_stack(self):
        src = (ROOT / "tt_strata/kernels/cpp/bh_moe_bucket.cpp").read_text()
        self.assertNotIn("uint8_t is_local[576];", src)
        self.assertNotIn("uint16_t cnt[576];", src)
        self.assertIn("tt_l1_ptr uint8_t* is_local", src)
        self.assertIn("tt_l1_ptr uint16_t* cnt", src)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    )
    REPORT.update(
        cpu_environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        tests_run=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        passed=result.wasSuccessful(),
    )
    out = Path(tempfile.gettempdir()) / "tt_strata_wave2_cpu_results.json"
    out.parent.mkdir(exist_ok=True)
    atomic_json(out, REPORT)
    raise SystemExit(0 if result.wasSuccessful() else 1)
