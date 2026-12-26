# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tt_strata.kernels.q8_embedding import packed_embedding_pair, read_embedding
from tt_strata.runners.deepseek_v41_runner import DeepSeekV41Store, DeepSeekV41StrataHost
from tt_strata.runners.ling32_flash_runner import Ling32FlashStore


def test_every_finite_scale_word_and_code(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("host C++ compiler required to run the device arithmetic on the host")
    cpp = Path(__file__).resolve().parents[1] / "tt_strata/kernels/cpp"
    program = tmp_path / "expand"
    subprocess.run([cxx, "-O2", "-std=c++17", "-I", str(cpp), "-x", "c++", "-", "-o", str(program)],
                   input=b"""
#include "q8_embedding.h"
#include <cstdio>
int main() {
    uint16_t words[255];
    for (uint32_t scale = 0; scale < 65536; ++scale) {
        if ((scale & 0x7F80u) == 0x7F80u) continue;
        for (int code = -127; code <= 127; ++code) {
            words[code + 127] = expand_q8_embedding(code, scale);
        }
        if (std::fwrite(words, sizeof(uint16_t), 255, stdout) != 255) return 1;
    }
}
""", check=True)
    actual = np.frombuffer(subprocess.check_output([program]), dtype=np.int16).reshape(-1, 255)
    scale_bits = np.arange(65536, dtype=np.uint16)
    scale_bits = scale_bits[(scale_bits & 0x7F80) != 0x7F80]
    scales = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).float()
    codes = torch.arange(-127, 128, dtype=torch.float32)
    for start in range(0, len(scales), 1024):
        expected = (scales[start:start + 1024, None] * codes).to(torch.bfloat16).view(torch.int16).numpy()
        np.testing.assert_array_equal(actual[start:start + 1024], expected)


def test_store_pair_and_raw_precedence(tmp_path):
    (tmp_path / "dense_q8").mkdir()
    (tmp_path / "config.json").write_text(json.dumps(dict(vocab_size=4, hidden_size=128, num_hidden_layers=0)))
    (tmp_path / "pack_meta.json").write_text(json.dumps(dict(codec="test")))
    q = torch.full((4, 128), -11, dtype=torch.int8)
    s = torch.full((4, 4), 0.25, dtype=torch.bfloat16)
    raw = torch.ones_like(q, dtype=torch.bfloat16)
    ling_key, ds_key = "model.word_embeddings.weight", "embed.weight"
    path = tmp_path / "dense_q8/global.safetensors"
    save_file({
        ling_key: raw, ling_key + ".q8": q, ling_key + ".q8_s": s,
        ds_key: raw.clone(), ds_key + ".q8": q.clone(), ds_key + ".q8_s": s.clone(),
    }, path)
    ling, ds = Ling32FlashStore(tmp_path), DeepSeekV41Store(tmp_path)
    lq, ls = ling.packed_embedding
    assert torch.equal(lq, q) and torch.equal(ls, s)
    assert torch.equal(ling.get(ling_key), torch.full_like(raw, -2.75))
    assert ds.packed_embedding is None
    assert torch.equal(ds.get_global(ds_key), raw)
    other = tmp_path / "other"
    other.mkdir()
    for name in ("config.json", "pack_meta.json"):
        shutil.copyfile(tmp_path / name, other / name)
    (other / "dense_q8").mkdir()
    save_file({ling_key: raw, ds_key + ".q8": q, ds_key + ".q8_s": s}, other / "dense_q8/global.safetensors")
    assert Ling32FlashStore(other).packed_embedding is None
    dq, ds = DeepSeekV41Store(other).packed_embedding
    assert torch.equal(dq, q) and torch.equal(ds, s)


@pytest.mark.parametrize("kind", ["shape", "dtype", "code", "scale", "pair"])
def test_ineligible_pack(kind):
    q = torch.zeros((4, 128), dtype=torch.int8)
    s = torch.ones((4, 4), dtype=torch.bfloat16)
    if kind == "shape":
        s = s[:, :3]
    if kind == "dtype":
        s = s.float()
    if kind == "code":
        q[0, 0] = -128
    if kind == "scale":
        s[0, 0] = float("inf")
    pairs = {"w.q8": q, "w.q8_s": s}
    if kind == "pair":
        del pairs["w.q8_s"]
    handle = type("Handle", (), {"get_tensor": staticmethod(pairs.__getitem__)})
    if kind in ("shape", "scale", "pair"):
        with pytest.raises(ValueError, match="w"):
            read_embedding(handle, pairs, "w", (4, 128))
    else:
        assert packed_embedding_pair(read_embedding(handle, pairs, "w", (4, 128))) is None



def test_deepseek_real_vocabulary_borders_and_padding():
    host = DeepSeekV41StrataHost.__new__(DeepSeekV41StrataHost)
    host.chips, host.embed_sharded, host.embed_part_v = 4, True, 32320
    tokens = [0, 32319, 32320, 64639, 64640, 96959, 96960, 129279] + [0] * 24
    local, masks = host._embedding_inputs(tokens)
    for row, token in enumerate(tokens):
        rank, index = divmod(token, host.embed_part_v)
        assert masks[:, 0, row, 0].tolist() == [float(r == rank) for r in range(4)]
        assert local[:, row].tolist() == [index if r == rank else 0 for r in range(4)]
