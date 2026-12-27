# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

from tests.test_wave2_cpu import upstream_loader
from tt_strata.format.tensix_format import bfp4_tiles_bytes, fwht128
from tt_strata.packers import pack_ling32_air as air
from tt_strata.packers.prepack_bfp4_bh_ep4 import prepack_one
from tt_strata.runners.ling32_runner import Ling32Store


def test_public_store_layout():
    fixture = json.loads((Path(__file__).parent / "fixtures/ling32_air_layout.json").read_text())
    assert air.REVISION == fixture["original_revision"]
    layout = air.air_layout()
    expected = {"global": fixture["dense"]["global"]}
    for layer in range(42):
        group = "dense_kda" if layer < 2 else "moe_mla" if layer in (5, 11, 17, 23, 29, 35, 41) else "moe_kda"
        expected[f"layer_{layer:02d}"] = {
            f"model.layers.{layer}.{name}": spec for name, spec in fixture["dense"][group].items()
        }
    assert {
        part: {name: [s.packed, *s.shape] for name, s in specs.items()} for part, specs in layout.dense.items()
    } == expected
    assert len(layout.dense) == 43
    assert sum(len(v) for v in expected.values()) == 790
    assert list(layout.moe_layers) == list(range(fixture["moe_layers"][0], fixture["moe_layers"][1] + 1))
    assert [layout.e, layout.expert_bytes] == fixture["expert_shape"]


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.setattr(air, "urlopen", lambda *_args, **_kw: pytest.fail("unexpected network request"))
    layout = air.Layout({
        "global": {
            "model.word_embeddings.weight": air.TensorSpec((7, 256), air.BF16, air.BF16),
            "model.norm.weight": air.TensorSpec((256,), air.BF16, air.F32),
            "lm_head.weight": air.TensorSpec((7, 256), air.BF16, air.BF16),
        },
        "layer_02": {
            "model.layers.2.attention.kv_a_proj_with_mqa.weight": air.TensorSpec((129, 130), air.FP8, air.BF16),
        },
    }, 256, 768, 8, range(2, 3))
    g = torch.Generator().manual_seed(42)
    weight_map, decoded = {}, {}
    groups = [dict(), dict()]

    def add(shard, specs):
        for name, shape, dtype in air.source_headers(specs):
            t = torch.randn(shape, generator=g)
            if dtype == air.FP8:
                t = t.to(torch.float8_e4m3fn)
            elif dtype == air.BF16:
                t = t.to(torch.bfloat16)
            else:
                t = t.abs() + 0.125
            groups[shard][name] = t
        for name, spec in specs.items():
            t = groups[shard][name].float()
            if spec.source == air.FP8:
                scales = groups[shard][name + "_scale_inv"]
                t = t * scales[torch.arange(t.shape[0])[:, None] // 128, torch.arange(t.shape[1])[None, :] // 128]
            decoded[name] = t

    add(0, layout.dense["global"])
    add(1, layout.dense["layer_02"])
    for e in range(layout.e):
        add(e % 2, layout.expert_specs(2, e))
    for index, tensors in enumerate(groups):
        name = f"shard-{index}.safetensors"
        save_file(tensors, src / name)
        weight_map.update(dict.fromkeys(tensors, name))
    weight_map["model.layers.42.mlp.experts.0.gate_proj.weight"] = "unused.safetensors"
    (src / air.INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (src / "config.json").write_text('{"text_config":{"hidden_size":256}}')
    (src / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(air, "PINNED_HASHES", {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()
    })
    return src, layout, decoded


def pack(snapshot, store):
    src, layout, _ = snapshot
    air.pack_store(store, src, air.REPO, air.REVISION, workers=2, floor=0, layout=layout)


def test_pack_local_shards_and_prepack(snapshot, tmp_path):
    _, layout, decoded = snapshot
    store = tmp_path / "store"
    pack(snapshot, store)
    reader = Ling32Store(store)
    for specs in layout.dense.values():
        for name, spec in specs.items():
            torch.testing.assert_close(reader.get(name), decoded[name].to(air.TORCH_DTYPES[spec.packed]), rtol=0, atol=0)
    path = reader.expert_path(2)
    raw = np.memmap(path, dtype=np.uint8, mode="r", shape=(layout.e, layout.expert_bytes))
    kt, it = layout.h // 32, layout.i // 32
    gu_bytes = 2 * kt * it * 576
    for expert, slab in enumerate(raw):
        g, u, d = [
            bfp4_tiles_bytes(fwht128(decoded[k]).T.contiguous()).numpy()
            for k in layout.expert_specs(2, expert)
        ]
        gu = slab[:gu_bytes].reshape(kt, 2 * it, 576)
        np.testing.assert_array_equal(gu[:, 0::2], g)
        np.testing.assert_array_equal(gu[:, 1::2], u)
        np.testing.assert_array_equal(slab[gu_bytes:].reshape(it, kt, 576), d)

    prepack_one(path, H=layout.h, I=layout.i, E=layout.e, dn_cpb=10, gu_ps=3)
    sidecar = json.loads(Path(f"{path}.bh_ep4_ps3.json").read_text())
    assert sidecar["chips"] == 4 and sidecar["gu_ps"] == 3
    images = np.memmap(f"{path}.bh_ep4_ps3.bin", dtype=np.uint8, mode="r")
    arrays = {}
    for name, t in sidecar["tensors"].items():
        arrays[name] = images[t["off"]:t["off"] + t["nbytes"]].reshape(t["shape"])
    with upstream_loader() as (loader, device, _):
        packed = loader.pack_layer_from_bfp4_store(device, path, H=layout.h, I=layout.i, E=layout.e, chips=4,
                                                  gu_ps=3, dn_cpb=10, expected_pack_id=sidecar["pack_id"])
    assert packed["is_bfp4_only"] and packed["routed_codecs"] == {0}
    for part in ("gu_meta", "dn_meta"):
        np.testing.assert_array_equal(packed[part].numpy(), arrays[part])
    gu_meta = arrays["gu_meta"].view("<u4").reshape(4, layout.e, 8, 16)
    dn_meta = arrays["dn_meta"].view("<u4").reshape(4, layout.e, 8, 16)
    for expert in range(layout.e):
        rank = expert % 4
        gu = raw[expert, :gu_bytes].reshape(kt, 2 * it, 576)
        dn = raw[expert, gu_bytes:].reshape(it, kt, 576)
        for bank in range(8):
            first = ((bank - expert) % 8) * 3
            gu_expected = np.concatenate([gu[:, 2*j:2*j + 2].reshape(-1) for j in range(first, first + 3)])
            dn_expected = dn[:, bank, :].reshape(-1)
            for name, table, expected in (("gu", gu_meta, gu_expected), ("dn", dn_meta, dn_expected)):
                assert list(table[:, expert, bank, 0]).count(0) == 1
                assert int(table[rank, expert, bank, 0]) == 0
                offset = table[rank, expert, bank, 1]
                bank_bytes = arrays[name][rank].reshape(256, 8, -1)[:, bank, :].reshape(-1)
                np.testing.assert_array_equal(bank_bytes[offset:offset + expected.size], expected)
    air.check_store(store, layout)


def test_resume_after_interrupted_shard(snapshot, tmp_path, monkeypatch):
    _, layout, _ = snapshot
    store = tmp_path / "store"
    original = air.pack_shard
    calls = []

    def interrupt(path, job, *args):
        calls.append(path.name)
        original(path, job, *args)
        if len(calls) == 2:
            raise RuntimeError("interrupted before checkpoint")

    with monkeypatch.context() as m:
        m.setattr(air, "pack_shard", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            pack(snapshot, store)
    assert not (store / "config.json").exists()
    state = store / "pack_state.json"
    assert json.loads(state.read_text())["done"] == ["shard-0.safetensors"]
    path = air.expert_path(store, 2)
    completed = path.read_bytes()
    with path.open("r+b") as raw:
        raw.seek(layout.expert_bytes)
        raw.write(bytes(layout.expert_bytes))
    pack(snapshot, store)
    assert path.read_bytes() == completed
    assert json.loads(state.read_text())["done"] == calls
    with pytest.raises(ValueError, match="source or pack format changed"):
        air.pack_store(store, snapshot[0], air.REPO, "1" * 40, 2, 0, layout)


def test_rejects_wrong_dtype_and_missing_scale(snapshot, tmp_path):
    src, layout, _ = snapshot
    store = tmp_path / "store"
    pack(snapshot, store)
    dense = store / "dense" / "global.safetensors"
    tensors = load_file(dense)
    tensors["model.norm.weight"] = tensors["model.norm.weight"].to(torch.bfloat16)
    save_file(tensors, dense)
    with pytest.raises(ValueError, match="model.norm.weight.*F32"):
        air.check_store(store, layout)

    shard = src / "shard-1.safetensors"
    name = next(iter(layout.dense["layer_02"])) + "_scale_inv"
    with safe_open(shard, framework="pt") as reader:
        tensors = {k: reader.get_tensor(k) for k in reader.keys() if k != name}
    temp = src / "drop-scale.safetensors"
    save_file(tensors, temp)
    temp.replace(shard)
    with safe_open(shard, framework="pt") as reader, pytest.raises(SafetensorError, match=name):
        air.read_weights(reader, layout.dense["layer_02"])
    with pytest.raises(ValueError, match="digest mismatch"):
        pack(snapshot, tmp_path / "incomplete")


def test_space_floor(tmp_path):
    with pytest.raises(OSError, match="free bytes"):
        air.require_free(tmp_path, floor=1 << 60)


def test_remote_staging_uses_one_shard(snapshot, tmp_path, monkeypatch):
    src, layout, _ = snapshot
    store = tmp_path / "store"
    files = []

    def public_file(url, *, timeout):
        assert url.startswith(f"https://huggingface.co/{air.REPO}/resolve/{air.REVISION}/")
        name = url.rsplit("/", 1)[-1]
        if name.endswith(".safetensors"):
            assert not list((store / "source-shard").iterdir())
            files.append(name)
        data = (src / name).read_bytes()
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        return response

    monkeypatch.setattr(air, "urlopen", public_file)
    air.pack_store(store, None, air.REPO, air.REVISION, workers=2, floor=0, layout=layout)
    assert files == ["shard-0.safetensors", "shard-1.safetensors"]
    assert not (store / "source-shard").exists()
    air.check_store(store, layout)


def test_deferred_logits_reset_text_positions(tmp_path):
    from tt_strata.verify.kl_ling32_air import save_logits

    class ToyWeights:
        cfg = {
            "rms_norm_eps": 1e-6, "num_hidden_layers": 2, "layer_group_size": 2, "first_k_dense_replace": 1,
            "vocab_size": 11, "num_attention_heads": 2, "head_dim": 4, "short_conv_kernel_size": 2,
            "kda_lower_bound": -5.0, "kv_lora_rank": 4, "qk_nope_head_dim": 2, "qk_rope_head_dim": 2,
            "v_head_dim": 2, "rope_theta": 10000, "num_experts_per_tok": 2, "n_group": 2,
            "topk_group": 1, "routed_scaling_factor": 2.5, "norm_topk_prob": True,
            "expert_swiglu_limit_list": [0, 4], "share_expert_swiglu_limit_list": [0, 5],
        }

        def __init__(self):
            self.rng = torch.Generator().manual_seed(123)
            self.parts = {"global": {
                "model.word_embeddings.weight": self.tensor(11, 8),
                "model.norm.weight": torch.ones(8),
                "lm_head.weight": self.tensor(11, 8),
            }}
            for layer in range(2):
                prefix = f"model.layers.{layer}."
                norms = {n: torch.ones(8) for n in ("input_layernorm.weight", "post_attention_layernorm.weight")}
                if layer == 0:
                    attn = {f"{m}_proj.weight": self.tensor(8, 8) for m in ("q", "k", "v", "f", "g", "o")}
                    attn.update({f"{m}_conv1d.weight": self.tensor(8, 1, 2) for m in ("q", "k", "v")})
                    attn.update({"A_log": self.tensor(2), "dt_bias": self.tensor(8),
                                 "b_proj.weight": self.tensor(2, 8), "o_norm.weight": torch.ones(4)})
                    mlp = self.mlp()
                else:
                    attn = {
                        "q_proj.weight": self.tensor(8, 8), "g_proj.weight": self.tensor(2, 8),
                        "kv_a_proj_with_mqa.weight": self.tensor(6, 8), "kv_b_proj.weight": self.tensor(8, 4),
                        "kv_a_layernorm.weight": torch.ones(4), "dense.weight": self.tensor(8, 4),
                    }
                    mlp = {"gate.weight": self.tensor(4, 8), "gate.expert_bias": self.tensor(4)} | self.mlp("shared_experts.")
                self.parts[f"layer_{layer:02d}"] = {prefix + k: t for k, t in norms.items()}
                self.parts[f"layer_{layer:02d}"].update({prefix + "attention." + k: t for k, t in attn.items()})
                self.parts[f"layer_{layer:02d}"].update({prefix + "mlp." + k: t for k, t in mlp.items()})
            self.routed = [tuple(self.mlp().values()) for _ in range(4)]

        def tensor(self, *shape):
            return torch.randn(shape, generator=self.rng) * 0.1

        def mlp(self, prefix=""):
            return {prefix + name: self.tensor(*shape) for name, shape in (
                ("gate_proj.weight", (4, 8)), ("up_proj.weight", (4, 8)), ("down_proj.weight", (8, 4)),
            )}

        def dense(self, part, names=None):
            tensors = self.parts[part]
            return tensors if names is None else {k: tensors[k] for k in names}

        def experts(self, layer, selected):
            for expert in sorted(selected, reverse=True):
                yield expert, self.routed[expert]

    weights = ToyWeights()
    a, b = [1, 2, 3], [7, 6]
    device = torch.device("cpu")
    together = save_logits(weights, [a, b], tmp_path, "both", device)
    for tokens, expected in zip((a, b), together, strict=True):
        got, = save_logits(weights, [tokens], tmp_path, "single", device)
        assert np.load(got).shape == (len(tokens), weights.cfg["vocab_size"])
        np.testing.assert_allclose(np.load(expected), np.load(got), atol=1e-6, rtol=1e-6)
