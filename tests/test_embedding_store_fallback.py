# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file

from tt_strata.runners.deepseek_v41_runner import DeepSeekV41Store
from tt_strata.runners.ling32_flash_runner import Ling32FlashStore


MODELS = [
    (Ling32FlashStore, "get", "model.word_embeddings.weight"),
    (DeepSeekV41Store, "get_global", "embed.weight"),
]


def make_store(root, model, tensors):
    (root / "dense_q8").mkdir()
    (root / "config.json").write_text(json.dumps(dict(vocab_size=4, hidden_size=128, num_hidden_layers=0)))
    (root / "pack_meta.json").write_text(json.dumps(dict(codec="test")))
    save_file(tensors, root / "dense_q8/global.safetensors")
    return model(root)


@pytest.mark.parametrize("model,get,key", MODELS)
@pytest.mark.parametrize("kind", ["shape", "scale", "incomplete"])
def test_malformed_embedding_uses_raw_or_fails_clearly(tmp_path, model, get, key, kind):
    q = torch.ones((4, 128), dtype=torch.int8)
    s = torch.ones((4, 4), dtype=torch.bfloat16)
    if kind == "shape":
        s = s[:1].contiguous()
    elif kind == "scale":
        s[0, 0] = float("nan")
    tensors = {key + ".q8": q}
    if kind != "incomplete":
        tensors[key + ".q8_s"] = s

    root = tmp_path / "raw"
    root.mkdir()
    raw = torch.full(q.shape, 7, dtype=torch.bfloat16)
    store = make_store(root, model, {**tensors, key: raw})
    assert store.packed_embedding is None
    assert torch.equal(getattr(store, get)(key), raw)

    store = make_store(tmp_path, model, tensors)
    with pytest.raises(ValueError, match=key):
        getattr(store, get)(key)


@pytest.mark.parametrize("model,get,key", MODELS)
def test_ineligible_pack_is_read_once_before_bf16_fallback(tmp_path, monkeypatch, model, get, key):
    q = torch.full((4, 128), -3, dtype=torch.int8)
    s = torch.full((4, 4), 0.25, dtype=torch.float32)
    store = make_store(tmp_path, model, {key + ".q8": q, key + ".q8_s": s})
    original = store._open
    reads = []

    class Handle:
        def __init__(self, handle):
            self.handle = handle

        def keys(self):
            return self.handle.keys()

        def get_tensor(self, tensor_key):
            reads.append(tensor_key)
            return self.handle.get_tensor(tensor_key)

    def traced_open(path):
        value = original(path)
        return (Handle(value[0]), value[1]) if isinstance(value, tuple) else Handle(value)

    monkeypatch.setattr(store, "_open", traced_open)
    assert store.packed_embedding is None
    assert torch.equal(getattr(store, get)(key), torch.full((4, 128), -0.75, dtype=torch.bfloat16))
    assert reads == [key + ".q8", key + ".q8_s"]
