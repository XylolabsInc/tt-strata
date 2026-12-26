# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tiny random models through the real hosts: right after the warm-up no request builds a kernel, whatever its length."""

import glob
import os
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
DIM, VOCAB, HEADS, HD, LORA = 128, 256, 2, 64, 64
LENGTHS = (1, 3, 14, 30, 32, 33, 100, 129, 300, 512, 513, 530, 560, 640)


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    yield dev
    ttnn.close_device(dev)


class TinyStore:
    """Random weights by name. Two layers: one recurrent, one with latent attention, both with a dense MLP."""

    def __init__(self, cfg, shapes):
        self.cfg, self.shapes, self.rng, self.cache = cfg, shapes, torch.Generator().manual_seed(11), {}

    def get(self, name):
        if name not in self.cache:
            shape = self.shapes[max((end for end in self.shapes if name.endswith(end)), key=len)]
            if callable(shape):
                self.cache[name] = shape()
            else:
                scale = 0.3 if "conv1d" in name else 1.5 / shape[-1] ** 0.5
                self.cache[name] = (torch.randn(shape, generator=self.rng) * scale).to(torch.bfloat16)
        return self.cache[name]


COMMON = {
    "input_layernorm.weight": lambda: torch.ones(DIM), "post_attention_layernorm.weight": lambda: torch.ones(DIM),
    "norm.weight": lambda: torch.ones(DIM), "conv1d.weight": (HEADS * HD, 1, 4), "b_proj.weight": (HEADS, DIM),
    "A_log": lambda: torch.zeros(HEADS), "dt_bias": lambda: torch.zeros(HEADS * HD), "o_norm.weight": lambda: torch.ones(HD),
    "kv_a_layernorm.weight": lambda: torch.ones(LORA), "lm_head.weight": (VOCAB, DIM),
    "gate_proj.weight": (256, DIM), "up_proj.weight": (256, DIM), "down_proj.weight": (DIM, 256),
}


def ling(device):
    from tt_strata.runners.ling32_runner import Ling32StageHost

    cfg = dict(
        hidden_size=DIM, vocab_size=VOCAB, rms_norm_eps=1e-5, layer_group_size=2, num_attention_heads=HEADS, head_dim=HD,
        kv_lora_rank=LORA, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=64, first_k_dense_replace=9,
        kda_lower_bound=-5.0, short_conv_kernel_size=4, rope_theta=10000.0,
    )
    shapes = {
        **COMMON, "word_embeddings.weight": (VOCAB, DIM), "layers.1.attention.q_proj.weight": (HEADS * 64, DIM),
        "layers.1.attention.g_proj.weight": (HEADS, DIM), "kv_a_proj_with_mqa.weight": (LORA + 32, DIM),
        "kv_b_proj.weight": (HEADS * (32 + 64), LORA), "dense.weight": (DIM, HEADS * 64), "o_proj.weight": (DIM, HEADS * HD),
        **{f"layers.0.attention.{k}_proj.weight": (HEADS * HD, DIM) for k in "qkvfg"},
    }
    host = Ling32StageHost(TinyStore(cfg, shapes), device, [0, 1], chips=1, has_embed=True, has_head=True, max_seq=768)
    return host, lambda ids: host.prefill_stage(ids, None, return_logits=True), lambda tok, pos: host.decode_stage(tok, pos, None)


def glm(device):
    from tt_strata.runners.glm53_runner import Glm53StageHost

    cfg = dict(
        hidden_size=DIM, vocab_size=VOCAB, rms_norm_eps=1e-5, hc_mult=4, layer_types=["linear_attention", "attention"],
        mlp_layer_types=["dense", "dense"], num_attention_heads=HEADS, kv_lora_rank=LORA, qk_nope_head_dim=64,
        qk_rope_head_dim=0, v_head_dim=64, linear_attn_config=dict(num_heads=HEADS, head_dim=HD),
    )
    shapes = {
        **COMMON, "embed_tokens.weight": (VOCAB, DIM), "q_a_proj.weight": (64, DIM), "q_a_layernorm.weight": lambda: torch.ones(64),
        "q_b_proj.weight": (HEADS * 64, 64), "kv_a_proj_with_mqa.weight": (LORA, DIM), "kv_b_proj.weight": (HEADS * 128, LORA),
        "f_a_proj.weight": (32, DIM), "f_b_proj.weight": (HEADS * HD, 32), "g_a_proj.weight": (32, DIM),
        "g_b_proj.weight": (HEADS * HD, 32), "o_proj.weight": (DIM, HEADS * HD),
        **{f"layers.0.self_attn.{k}_proj.weight": (HEADS * HD, DIM) for k in "qkv"},
        "_fn": (24, 4 * DIM), "_base": lambda: torch.zeros(24), "_scale": lambda: torch.ones(3),
    }
    host = Glm53StageHost(TinyStore(cfg, shapes), device, [0, 1], chips=1, has_embed=True, has_head=True, max_seq=768)
    return host, lambda ids: host.prefill_stage(ids, None, return_logits=True), lambda tok, pos: host.step(tok, pos, None)[0]


def ling_flash(device):
    from tt_strata.runners.ling32_flash_runner import Ling32FlashHost

    cfg = dict(
        hidden_size=DIM, vocab_size=VOCAB, rms_norm_eps=1e-5, num_hidden_layers=2, layer_group_size=2, num_attention_heads=HEADS,
        head_dim=HD, kv_lora_rank=LORA, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=64, first_k_dense_replace=9,
        kda_lower_bound=-5.0, short_conv_kernel_size=4, rope_theta=10000.0,
    )
    shapes = {
        **COMMON, "word_embeddings.weight": (VOCAB, DIM), "q_a_proj.weight": (64, DIM), "q_a_layernorm.weight": lambda: torch.ones(64),
        "q_b_proj.weight": (HEADS * 64, 64), "layers.1.attention.g_proj.weight": (HEADS, DIM), "o_proj.weight": (DIM, HEADS * HD),
        "kv_a_proj_with_mqa.weight": (LORA + 32, DIM), "kv_b_proj.weight": (HEADS * (32 + 64), LORA), "dense.weight": (DIM, HEADS * 64),
        **{f"layers.0.attention.{k}_proj.weight": (HEADS * HD, DIM) for k in "qkvfg"},
    }
    host = Ling32FlashHost(TinyStore(cfg, shapes), device, chips=1, max_seq=768)
    return host, lambda ids: host.prefill(ids, return_logits=True), host.decode


def glimmer(device):
    """One layer with a sliding window and one without. A plain matrix stands in for the packed experts."""
    import ttnn
    from tensix_runner import ops

    from tt_strata.runners import glimmer_runner as r

    class Matrix:
        def __init__(self, dev, chips, store, lid, *_, **__):
            self.w = ttnn.from_torch(store.get(f"layers.{lid}.matrix"), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def forward_seq(self, x, real_n, **_):
            return ttnn.matmul(x, self.w)

        def forward_row(self, x):
            return ops.rows(ttnn.matmul(x, self.w), 1)

    class Store(TinyStore):
        meta = {"E_virtual": 16}

        def get_layer(self, lid, name):
            return self.get(f"layers.{lid}.{name}")

        get_global = TinyStore.get

    cfg = dict(
        hidden_size=DIM, vocab_size=VOCAB, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=HD,
        layer_types=["sliding_attention", "full_attention"], sliding_window=100, qk_scale_factor=2.0,
    )
    shapes = {
        "norm.weight": lambda: torch.zeros(DIM), "embed_tokens.weight": (VOCAB, DIM), "lm_head.weight": (VOCAB, DIM), "matrix": (1, 1, DIM, DIM),
        **{f"{k}_proj.weight": (heads * HD, DIM) for k, heads in (("q", 4), ("gate", 4), ("k", 2), ("v", 2))}, "o_proj.weight": (DIM, 4 * HD),
        **{f"{k}_layernorm.weight": lambda: torch.zeros(DIM) for k in ("input", "post_attention", "pre_feedforward", "post_feedforward")},
    }
    store = Store(cfg, shapes)
    store.cache["norm.weight"] = torch.ones(DIM)
    with patch.object(r, "BlackholeGlimmerStrataMLP", Matrix):
        host = r.GlimmerStrataHost(store, device, chips=1, max_seq=768, attn_fmt="bf16")

    def prefill(ids):
        token, logits = host.prefill(ids, return_logits=True)
        return token, {"logits": logits}

    return host, prefill, lambda tok, pos: host.decode_step(tok, pos)[0]


def test_glimmer_decode_body_matches_eager(device):
    import ttnn

    host, prefill, _ = glimmer(device)
    inputs = host._decode_inputs(0, 0, device=True)
    ids = torch.randint(1, VOCAB, (513,), generator=torch.Generator().manual_seed(12)).tolist()
    try:
        for length in (1, 31, 33, 512, 513):
            token, _ = prefill(ids[:length])
            for pos in range(length, length + 2):
                expected, old_logits = host.decode_step(token, pos, return_logits=True)
                for src, dst in zip(host._decode_inputs(token, pos, device=False), inputs):
                    ttnn.copy_host_to_device_tensor(src, dst, cq_id=0)
                h, out, picked = host._decode_body(*inputs, return_logits=True)
                # Each path overwrites the same KV row from the same token and preceding rows.
                actual, logits = host._read_lm_head(h, out, picked, return_logits=True)
                ttnn.deallocate(out)
                ttnn.deallocate(h)
                assert actual == expected, (length, pos, actual, expected)
                assert torch.equal(logits.view(torch.int32), old_logits.view(torch.int32)), (length, pos)
                token = actual
            print(f"glimmer: {length} prompt tokens, two identical decode tokens and logits", flush=True)
    finally:
        for t in inputs:
            ttnn.deallocate(t)


@pytest.mark.parametrize("model", [ling, glm, ling_flash, glimmer])
def test_a_request_after_the_warm_up(device, model):
    def built():
        return set(glob.glob(os.environ["TT_METAL_CACHE"] + "/*/kernels/*/*"))

    host, prefill, decode = model(device)
    for what, run in host.warm_up_steps():
        run()
        print(f"{model.__name__}: {what}, {len(built())} kernels", flush=True)
    before = built()
    ids = torch.randint(1, VOCAB, (672,), generator=torch.Generator().manual_seed(12)).tolist()
    for length in LENGTHS:
        # The prompt at once, and the same prompt with its last three tokens decoded one by one.
        token, dumps = prefill(ids[:length])
        logits = dumps["logits"]
        assert not built() - before, (length, sorted(built() - before))
        if length > 3:
            prefill(ids[:length - 3])
            for pos in range(length - 3, length):
                stepped = decode(ids[pos], pos)
            gap = (logits.max() - logits[stepped]).item() / logits.std().item()
            print(f"{model.__name__}, {length} tokens: token {int(token)}, step by step {int(stepped)}, gap {gap:.3f}", flush=True)
            assert gap < 0.25, (length, token, stepped, gap)  # block formats round a prompt and a single row differently
        assert not built() - before, (length, sorted(built() - before))
