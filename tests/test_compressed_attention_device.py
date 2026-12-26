# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""DeepSeek-V4.1 and INTELLECT-4: a padded or split prompt equals the tokens fed one by one, and builds no kernel of its own."""

import glob
import os

import pytest
import torch

from tt_strata.runners.prompt_pieces import prompt_pieces

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
H, D, HEADS, GROUPS, LORA, MAX_SEQ = 128, 128, 4, 2, 32, 1280


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev, topk = ttnn.open_device(device_id=0, l1_small_size=24576), ttnn.topk
    if os.getenv("TT_METAL_SIMULATOR"):  # it lacks an instruction of ttnn.topk
        ttnn.topk = host_topk
    yield dev
    ttnn.topk = topk
    ttnn.close_device(dev)


def host_topk(x, *, k, dim, largest, sorted):
    import ttnn

    scores = ttnn.to_torch(x)
    values, indices = scores.float().topk(k, dim=dim, largest=largest, sorted=sorted)
    wide = scores.dtype == torch.float32 or x.padded_shape[dim] > 65536
    idx_dtype, tt_idx_dtype = (torch.uint32, ttnn.uint32) if wide else (torch.uint16, ttnn.uint16)
    kw = dict(layout=ttnn.TILE_LAYOUT, device=x.device())
    return ttnn.from_torch(values.to(scores.dtype), dtype=x.dtype, **kw), ttnn.from_torch(indices.to(idx_dtype), dtype=tt_idx_dtype, **kw)


class TinyStore:
    """Random weights by name."""

    def __init__(self, cfg, shapes):
        self.cfg, self.shapes, self.rng = cfg, shapes, torch.Generator().manual_seed(3)

    def get_layer(self, lid, name):
        shape = self.shapes[name.removeprefix("attn.")]
        if name.endswith("norm.weight"):
            return torch.ones(shape)
        return (torch.randn(shape, generator=self.rng) * (0.2 if "ape" in name or "sink" in name else 1.5 / shape[-1] ** 0.5)).to(torch.bfloat16)


CFG = dict(
    hidden_size=H, num_attention_heads=HEADS, head_dim=D, qk_rope_head_dim=64, o_lora_rank=LORA, o_groups=GROUPS,
    sliding_window=128, rms_norm_eps=1e-6,
)
SHAPES = {
    "wq_a.weight": (LORA, H), "q_norm.weight": (LORA,), "wq_b.weight": (HEADS * D, LORA), "wkv.weight": (D, H), "kv_norm.weight": (D,),
    "wo_a.weight": (GROUPS * LORA, HEADS * D // GROUPS), "wo_b.weight": (H, GROUPS * LORA), "attn_sink": (HEADS,),
    "compressor.norm.weight": (D,),
}


def intellect(device, kind, rate):
    from tt_strata.runners import intellect4_runner as r

    width = D * (2 if kind == "compressed_sparse_attention" else 1)
    cfg = dict(CFG, layer_types=[kind], compress_rates={kind: rate})
    store = TinyStore(cfg, {**SHAPES, "compressor.wkv.weight": (width, H), "compressor.wgate.weight": (width, H), "compressor.ape": (rate, width)})
    layer = r.BlackholeDeepseekV4Attention(
        device, 1, store, 0, max_seq=MAX_SEQ, rope_dev=rope(r, device, {rate}), j64=r._make_j64_dev(device, 1), attn_fmt="bf16",
    )
    return [layer], lambda x, n, start: [layer.forward(x, n, start)]


def rope(r, device, rates):
    """Rotary tables in the form of both runners."""
    import ttnn

    rows = -(-MAX_SEQ // 512) * 512 + 32  # a padded last piece may end behind the limit
    angle = torch.arange(rows)[:, None] / 10000 ** (torch.arange(0, 64, 2) / 64)
    cos, sin = (f(angle).repeat_interleave(2, dim=1).to(torch.bfloat16).contiguous() for f in (torch.cos, torch.sin))
    both = lambda index: tuple(r._to_dev_rep(device, t[index].reshape(1, 1, -1, 64).contiguous(), 1) for t in (cos, sin))
    flat = tuple(r._to_dev_rep(device, t, 1, layout=ttnn.ROW_MAJOR_LAYOUT) for t in (cos, sin))
    out = {name: both(torch.arange(rows)) + flat for name in ("main", "compress")}
    for rate in rates - {0}:
        groups = max(32, (MAX_SEQ // rate + 31) // 32 * 32) + 32
        out[f"compress_g{rate}"] = both((torch.arange(groups) * rate).clamp_max(rows - 1))
    return out


def deepseek(device, ratio, topk):
    """A layer that fills the compressed cache and picks from it, and one that only uses both."""
    from tt_strata.runners import deepseek_v41_runner as r

    cfg = dict(CFG, compress_ratios=[ratio, ratio], kv_source_layer_ids=[0], index_source_layer_ids=[0], index_n_heads=4, index_head_dim=128, index_topk=topk)
    store = TinyStore(cfg, {
        **SHAPES, "compressor.wkv.weight": (D, H), "compressor.wgate.weight": (D, H), "indexer.wk.weight": (128, D),
        "indexer.k_norm.weight": (128,), "indexer.wq_b.weight": (4 * 128, LORA), "indexer.weights_proj.weight": (4, H),
    })
    tables, j64 = rope(r, device, {1, 2}), r._make_j64_dev(device, 1)
    layers = [r.BlackholeDeepSeekV41Attention(device, 1, store, i, max_seq=MAX_SEQ, rope_dev=tables, j64=j64, attn_fmt="bf16") for i in (0, 1)]
    shared = r.SharedKVState()
    return layers, lambda x, n, start: [layer.forward(x, n, start, shared) for layer in layers]


KINDS = {
    "intellect-window": lambda d: intellect(d, "sliding_attention", 0),
    "intellect-4": lambda d: intellect(d, "compressed_sparse_attention", 4),
    "intellect-128": lambda d: intellect(d, "heavily_compressed_attention", 128),
    "deepseek-1": lambda d: deepseek(d, 1, 512),
    "deepseek-2": lambda d: deepseek(d, 2, 512),
}


def run(device, layers, forward, x, prompt):
    """The outputs of all layers: `prompt` tokens as a prompt, the rest one by one."""
    import ttnn

    def step(rows, count, start):
        out = forward(ttnn.from_torch(rows.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device), count, start)
        return torch.stack([ttnn.to_torch(o).float()[0, 0, :count] for o in out])

    for layer in layers:
        layer.reset()
    parts = []
    for start, count, rows in prompt_pieces(prompt, MAX_SEQ) if prompt else ():
        part = torch.full((1, 1, rows, H), 3.0)  # what follows the prompt must not matter
        part[0, 0, :count] = x[start:start + count]
        parts.append(step(part, count, start))
    parts += [step(x[None, None, i:i + 1], 1, i) for i in range(prompt, len(x))]
    return torch.cat(parts, dim=1)


def difference(a, b):
    return ((a - b).double().norm() / b.double().norm()).item()


@pytest.mark.parametrize("name", KINDS)
def test_a_prompt_equals_one_token_at_a_time(device, name):
    layers, forward = KINDS[name](device)
    x = torch.randn(530, H, generator=torch.Generator().manual_seed(5))
    single = run(device, layers, forward, x, 0)
    for prompt in (1, 2, 5, 31, 127, 130, 257, 512, 515):
        got = run(device, layers, forward, x[:prompt + 9], prompt)
        inside, behind = difference(got[:, :prompt], single[:, :prompt]), difference(got[:, prompt:], single[:, prompt:prompt + 9])
        print(f"{name}, {prompt} tokens: prompt {inside:.2e}, what follows {behind:.2e}")
        assert max(inside, behind) < 0.03, (name, prompt, inside, behind)


@pytest.mark.parametrize("name", KINDS)
def test_no_kernels_of_its_own_for_any_length(device, name):
    """After one prompt per piece size at each step of the compressed cache, other lengths build nothing."""
    layers, forward = KINDS[name](device)
    x = torch.randn(MAX_SEQ, H, generator=torch.Generator().manual_seed(6))
    cache = os.environ.get("TT_METAL_CACHE")
    if not cache:
        pytest.skip("needs TT_METAL_CACHE")
    built = lambda: len(glob.glob(f"{cache}/**/*.elf", recursive=True))
    for length in (2, 31, 127, 511, 512 + 31, 512 + 127, 1023, 1024 + 31, 1024 + 127):
        run(device, layers, forward, x[:length + 4], length)
    before = built()
    for length in (1, 7, 32, 33, 100, 129, 300, 512, 513, 530, 700, 1024, 1025, 1026, 1100):
        run(device, layers, forward, x[:length + 5], length)
        print(f"{name}, {length} tokens: {built() - before} new kernels")
    assert built() == before
