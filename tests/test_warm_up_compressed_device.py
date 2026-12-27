# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tiny random DeepSeek-V4.1 and INTELLECT-4 through the real hosts, with a plain matrix in place of the experts.

Right after the warm-up no request builds a kernel, whatever its length, and a prompt equals the tokens fed one by one.
"""

import glob
import os

import pytest
import torch
from test_compressed_attention_device import CFG, LORA, MAX_SEQ, SHAPES, D, H, TinyStore, device, rope  # noqa: F401

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
VOCAB = 256
HYPER = {f"hc_{part}_{name}": shape for part in ("attn", "ffn") for name, shape in (("fn", (24, 4 * H)), ("base", (24,)), ("scale", (3,)))}


class Store(TinyStore):
    def get_layer(self, lid, name):
        if name.endswith("_base"):
            return torch.zeros(self.shapes[name])
        if name.endswith("_scale"):
            return torch.ones(self.shapes[name])
        return super().get_layer(lid, name)

    def get_global(self, name):
        return self.get_layer(0, name)


class Matrix:
    """Stands in for the experts, whose packed file a test cannot make up."""

    def __init__(self, dev, chips, store, lid, h128, *, expert_sharding="ep", mckp_selector=None):
        import ttnn

        weight = torch.randn(1, 1, H, H, generator=torch.Generator().manual_seed(lid)) / H ** 0.5
        self.w = ttnn.from_torch(weight.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    def prefill(self, x, real_n, *_):
        import ttnn

        return ttnn.matmul(x, self.w)

    def decode(self, x, *_):
        import ttnn
        from tensix_runner import ops

        return ops.rows(ttnn.matmul(x, self.w), 1)


COMMON = {
    **SHAPES, **HYPER, "attn_norm.weight": (H,), "ffn_norm.weight": (H,), "norm.weight": (H,), "embed.weight": (VOCAB, H),
    "head.weight": (VOCAB, H), "compressor.wkv.weight": (D, H), "compressor.wgate.weight": (D, H),
}
SIZES = dict(CFG, vocab_size=VOCAB, num_hidden_layers=3, hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20)


def deepseek(dev, monkeypatch, *, use_trace=False, engram_provider=None):
    from tt_strata.runners import deepseek_v41_runner as r

    monkeypatch.setattr(r, "BlackholeDeepSeekV41MoE", Matrix)
    monkeypatch.setattr(r, "_build_dsv41_rope_dev", lambda dev, chips, cfg, max_seq: rope(r, dev, {1, 2}))
    cfg = dict(
        SIZES, compress_ratios=[0, 2, 1], kv_source_layer_ids=[1, 2], index_source_layer_ids=[1, 2], index_n_heads=4,
        index_head_dim=128, index_topk=512,
    )
    shapes = {
        **COMMON, "indexer.wk.weight": (128, D), "indexer.k_norm.weight": (128,), "indexer.wq_b.weight": (4 * 128, LORA),
        "indexer.weights_proj.weight": (4, H),
    }
    if engram_provider is not None:
        cfg["engram_layer_ids"] = [0]
        shapes.update({"engram.wkv.weight": (5 * H, 32), "engram.q_weight": (4, H), "engram.k_weight": (4, H)})
    host = r.DeepSeekV41StrataHost(
        Store(cfg, shapes), dev, chips=1, max_seq=MAX_SEQ, attn_fmt="bf16",
        use_trace=use_trace, engram_provider=engram_provider,
    )
    return host, host._prefill, host._decode_step


def intellect(dev, monkeypatch, *, use_trace=False):
    from tt_strata.runners import intellect4_runner as r

    class ByRate(Store):
        def get_layer(self, lid, name):
            if "compressor.w" in name and lid == 1:
                return torch.cat([super().get_layer(lid, name) for _ in range(2)])
            if name.endswith("ape"):
                rate = (4, 128)[lid - 1]
                return (torch.randn(rate, D * (2 if lid == 1 else 1), generator=self.rng) * 0.2).to(torch.bfloat16)
            return super().get_layer(lid, name)

    if use_trace:
        from tt_strata.runners import bh_tp4_ops as tp4

        head = tp4.sharded_col_lm_head
        monkeypatch.setattr(tp4, "sharded_col_lm_head", lambda dev, w, fmt, chips: head(dev, w[:VOCAB], fmt, chips))
    monkeypatch.setattr(r, "BlackholeDeepseekV4MoE", Matrix)
    monkeypatch.setattr(r, "_build_dsv4_rope_dev", lambda dev, chips, cfg, max_seq: rope(r, dev, {4, 128}))
    kinds = ["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"]
    cfg = dict(SIZES, layer_types=kinds, compress_rates=dict(zip(kinds, (0, 4, 128))))
    shapes = {**COMMON, "hc_head_fn": (4, 4 * H), "hc_head_base": (4,), "hc_head_scale": (1,)}
    host = r.Intellect4StrataHost(ByRate(cfg, shapes), dev, chips=1, max_seq=MAX_SEQ, attn_fmt="bf16", use_trace=use_trace)
    return host, host.prefill, host.decode_step


@pytest.mark.parametrize("model", [deepseek, intellect])
def test_a_request_after_the_warm_up(device, model, monkeypatch):  # noqa: F811
    import ttnn

    from tt_strata.runners import bh_tp4_ops as tp4

    def built():
        return set(glob.glob(os.environ["TT_METAL_CACHE"] + "/*/kernels/*/*"))

    logits, linear = [], tp4.lm_head_linear

    def keep(*args, **kw):
        out = linear(*args, **kw)
        logits.append(ttnn.to_torch(out).float().reshape(-1)[:VOCAB])
        return out

    monkeypatch.setattr(tp4, "lm_head_linear", keep)
    host, prefill, decode = model(device, monkeypatch)
    reset = getattr(host, "reset_states", None) or host.reset
    for what, run in host.warm_up_steps():
        run()
        print(f"{model.__name__}: {what}, {len(built())} kernels", flush=True)
    before = built()
    ids = torch.randint(1, VOCAB, (1200,), generator=torch.Generator().manual_seed(12)).tolist()
    for length in (1, 3, 14, 33, 129, 300, 512, 513, 640, 1024, 1025, 1026, 1027, 1100):
        reset()
        token = prefill(ids[:length])
        whole = logits[-1]
        if length > 3:
            reset()
            prefill(ids[:length - 3])
            for pos in range(length - 3, length):
                stepped = decode(ids[pos], pos)
            gap, off = (whole.max() - whole[stepped]).item() / whole.std().item(), ((whole - logits[-1]).norm() / whole.norm()).item()
            print(f"{model.__name__}, {length} tokens: token {token}, step by step {stepped}, gap {gap:.3f}, logits {off:.2e}", flush=True)
            assert gap < 0.1 and off < 0.05, (length, token, stepped, gap, off)
        assert not built() - before, (length, sorted(built() - before))
