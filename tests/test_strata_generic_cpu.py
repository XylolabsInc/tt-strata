#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline adapter, rank placement, codec, and streaming tests."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tt_strata.generic.arch_adapters import Adapter, MODELS, ROOT, default_meta_dir, load_model
from tt_strata.generic.codecs import (
    bf16_bits, decode_matrix, dequant_fp8, dequant_mxfp8, dequant_nvfp4, encode_matrix, fwht128,
)
from tt_strata.generic.layout import codec_plan, experts_for, matrix_bytes, rank_shape
from tt_strata.generic.stream_pack_strata_ep4 import RankStore, hub_source, stream_checkpoint


def write_safetensors(path, tensors):
    header, chunks = {}, []
    offset = 0
    for name, (dtype, array) in tensors.items():
        payload = array.tobytes()
        header[name] = {"dtype": dtype, "shape": array.shape, "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
        chunks.append(payload)
    buffer = json.dumps(header, separators=(",", ":")).encode()
    buffer += b" " * (-len(buffer) % 8)
    path.write_bytes(struct.pack("<Q", len(buffer)) + buffer + b"".join(chunks))


def pcc(x, y):
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


class TestAdapters(unittest.TestCase):
    def cover(self, slug):
        meta = default_meta_dir(slug)
        if not (meta / "config.json").is_file():
            self.skipTest(f"local metadata directory not present: {meta}")
        adapter, index = load_model(meta, MODELS[slug])
        specs = adapter.inventory(index)
        self.assertEqual(specs.keys(), index["weight_map"].keys())
        for spec in specs.values():
            if spec.shape is None or spec.precision == "sidecar":
                continue
            if spec.placement == "expert":
                ids = [e for rank in range(4) for e in experts_for(spec, rank)]
                expected = [spec.expert] if spec.expert is not None else list(range(adapter.e))
                self.assertEqual(sorted(ids), expected)
                continue
            for rank in range(4):
                shape, _, _ = rank_shape(adapter, spec, rank)
                self.assertTrue(all(dim > 0 for dim in shape))
        print(f"{slug}: {len(specs):,} mapped keys")
        return adapter, specs

    def test_real_indexes(self):
        for slug in sorted(MODELS.keys() - {"minimax-m3_1-flash"}):
            with self.subTest(model=slug):
                self.cover(slug)

    def test_minimax_real_index(self):
        a, specs = self.cover("minimax-m3_1-flash")
        meta = default_meta_dir("minimax-m3_1-flash")
        self.assertEqual(len(specs), 89632)
        self.assertEqual(a.spec("language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_packed").shape,
                         (3072, 6144))
        routed = sum(s.params for s in specs.values() if s.role == "routed_experts")
        self.assertEqual(routed, 413122166784)

    def test_kv_heads_are_repeated_by_gqa_group(self):
        a, specs = self.cover("qwen3_5-122b-a10b")
        k = specs["model.language_model.layers.3.self_attn.k_proj.weight"]
        regions = [rank_shape(a, k, r)[2] for r in range(4)]
        self.assertEqual(regions, [((0, 256),), ((0, 256),), ((256, 512),), ((256, 512),)])

    def test_mckp_is_deterministic_bounded_and_rank_balanced(self):
        a, specs = self.cover("solar-open2-250b")
        plan, fixed = codec_plan(a, specs, "mckp", 310)
        self.assertIsNone(fixed)
        self.assertEqual(set(plan.values()), {"s2_k", "s3_k", "bfp4_r"})
        self.assertEqual(plan, codec_plan(a, dict(reversed(list(specs.items()))), "mckp", 310)[0])
        by_rank = [sum(matrix_bytes((a.h, a.i), codec) + 2 * matrix_bytes((a.i, a.h), codec)
                       for (_, _, expert), codec in plan.items() if expert % 4 == rank)
                   for rank in range(4)]
        self.assertEqual(len(set(by_rank)), 1)
        weights = 48 * (320 // 4) * 3 * 4096 * 1280
        self.assertLessEqual(by_rank[0] * 800, weights * 310)


class TestCodecs(unittest.TestCase):
    def test_rotated_bfp4_payload(self):
        rng = np.random.default_rng(1)
        rotated = rng.integers(-7, 8, size=(64, 256)).astype(np.float32) / 16
        rotated[::16] = np.float32(7 / 16)
        source = fwht128(rotated)
        data = encode_matrix(source, "bfp4_r")
        decoded = decode_matrix(data.data, data.shape, data.codec)
        self.assertEqual(len(data.data), 16 * 576)
        self.assertGreater(pcc(source, decoded), .99)
        np.testing.assert_allclose(fwht128(fwht128(source)), source, atol=1e-6)

    def test_compact_strata_payload(self):
        rng = np.random.default_rng(2)
        for codec, bits in (("s2_k", 2), ("s3_k", 3)):
            with self.subTest(codec=codec):
                levels = (1 << bits) - 1
                code = rng.integers(0, levels + 1, (64, 4, 64))
                code[..., :2] = [0, levels]
                scale = rng.choice([.0625, .125, .25, .5], size=(64, 4, 1))
                rotated = ((2 * code - levels) * scale).astype(np.float32).reshape(64, 256)
                source = fwht128(rotated)
                data = encode_matrix(source, codec)
                count = source.size
                self.assertEqual(len(data.data), count * bits // 8 + count // 64 * 2)
                self.assertEqual(data.data[0] & 15, (levels & 3) << 2)
                if bits == 3:
                    self.assertEqual((data.data[count // 4] >> 1) & 1, 1)
                decoded = decode_matrix(data.data, data.shape, data.codec)
                self.assertGreater(pcc(source, decoded), .99)
                np.testing.assert_allclose(decoded, source, atol=4e-6)

    def test_bfp_input_and_output_face_order(self):
        x = np.zeros((32, 32), dtype=np.float32)
        x[17, 5] = 3
        x[2, 23] = -2
        for codec in ("bfp4_i", "bfp4", "bfp8"):
            packed = encode_matrix(x, codec)
            np.testing.assert_equal(decode_matrix(packed.data, x.shape, codec), x)
        raw = encode_matrix(x, "bfp4_i").data
        self.assertEqual(raw[33], 128)
        self.assertEqual(raw[64 + (33 * 16 + 5) // 2] >> 4, 6)
        np.testing.assert_equal(dequant_fp8(np.array([0, 56, 184, 126], dtype=np.uint8)), [0, 1, -1, 448])

    def test_minimax_source_quantizers(self):
        bits = np.full((1, 64), 0x38, dtype=np.uint8)  # E4M3FN 1.0
        mx = dequant_mxfp8(bits, np.array([[126, 129]], dtype=np.uint8))
        np.testing.assert_equal(mx, np.array([[.5] * 32 + [4.] * 32], dtype=np.float32))
        packed = np.full((1, 16), 0xB7, dtype=np.uint8)  # E2M1 6.0 and -1.5
        local = np.array([[0x40, 0x48]], dtype=np.uint8)  # E4M3FN 2.0 and 4.0
        nv = dequant_nvfp4(packed, local, weight_global_scale=4.0)
        np.testing.assert_equal(nv, np.array([[3., -.75] * 8 + [6., -1.5] * 8], dtype=np.float32))
        with self.assertRaises(ValueError):
            dequant_nvfp4(packed, local, weight_global_scale=0.0)


class TestStreaming(unittest.TestCase):
    def test_mxfp4_sidecars_can_arrive_after_raw_deletion(self):
        cfg = {
            "model_type": "gpt_oss", "hidden_size": 128, "num_hidden_layers": 1,
            "vocab_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4,
            "head_dim": 32, "num_local_experts": 4, "intermediate_size": 128,
            "quantization_config": {"quant_method": "mxfp4"},
        }
        a = Adapter(MODELS["gpt-oss-120b"], cfg)
        weight = "model.layers.0.mlp.experts.down_proj_blocks"
        scale = weight.removesuffix("_blocks") + "_scales"
        other = {
            a.embed_name: ("BF16", bf16_bits(np.eye(128, dtype=np.float32))),
            a.head_name: ("BF16", bf16_bits(np.eye(128, dtype=np.float32))),
            a.norm_name: ("BF16", bf16_bits(np.ones(128, dtype=np.float32))),
        }
        blocks = np.full((4, 128, 4, 16), 0x64, dtype=np.uint8)
        scales = np.full((4, 128, 4), 126, dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix=".cpu-stream-") as tmp:
            root = Path(tmp)
            seen = []
            shards = {"a.safetensors": other | {weight: ("U8", blocks)},
                      "b.safetensors": {scale: ("U8", scales)}}
            index = {"weight_map": {k: shard for shard, tensors in shards.items() for k in tensors}}

            @contextmanager
            def acquire(name):
                self.assertEqual(list(root.glob("*.safetensors")), [])
                path = root / name
                seen.append(path)
                write_safetensors(path, shards[name])
                try:
                    yield path
                finally:
                    path.unlink()

            dest = root / "out"
            stream_checkpoint(a, index, dest, acquire, mode="bfp4", minimum=0, progress=lambda _: None)
            self.assertEqual(len(seen), 2)
            self.assertFalse(any(path.exists() for path in seen))
            store = RankStore(dest)
            self.assertEqual([(r["rank"], r["expert"]) for r in store.records[weight]], [(i, i) for i in range(4)])
            np.testing.assert_equal(store.tensor(a.head_name), np.eye(128))
            for rec in store.records[weight]:
                np.testing.assert_equal(store.values(rec)[0, :4], [1, 2, 1, 2])
            aborted = root / "abort"
            with self.assertRaises(OSError):
                stream_checkpoint(a, index, aborted, acquire, mode="bfp4", minimum=1 << 60)
            self.assertFalse(aborted.exists())

    def test_hub_cache_deletes_each_raw_file_on_success_and_error(self):
        from types import SimpleNamespace

        def download(repo, shard, *, revision, cache_dir):
            path = Path(cache_dir) / shard
            path.write_bytes(b"raw checkpoint")
            return str(path)

        class Api:
            def model_info(self, repo, revision):
                return SimpleNamespace(sha="0" * 40)

        hub = SimpleNamespace(
            HfApi=Api, hf_hub_download=download, hf_hub_url=lambda *a, **k: "unused",
            get_hf_file_metadata=lambda _: SimpleNamespace(size=14),
        )
        with tempfile.TemporaryDirectory(prefix=".cpu-cache-") as temp:
            cache = Path(temp)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict(os.environ):
                acquire, revision = hub_source("fixtures/model", "main", cache, 0, True)
                self.assertEqual(len(revision), 40)
                with acquire("a.safetensors") as raw:
                    self.assertTrue(raw.is_file())
                self.assertEqual(list(cache.iterdir()), [])
                with self.assertRaisesRegex(RuntimeError, "pack failed"):
                    with acquire("b.safetensors") as raw:
                        self.assertTrue(raw.is_file())
                        raise RuntimeError("pack failed")
                self.assertEqual(list(cache.iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
