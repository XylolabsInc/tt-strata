# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""CPU byte accounting for the rank store and its planned resident tensors."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from math import prod

from .arch_adapters import CHIPS, DTYPE_BYTES, shard_slices

GIB = 1 << 30
SCRATCH = 3 * GIB // 2
TILE_BYTES = {"bfp4": 576, "bfp4_i": 576, "bfp4_r": 576, "bfp8": 1088}
CODEC_BPW = {"s2_k": 225, "s3_k": 325, "bfp4_r": 450}


def round_up(value, unit):
    return -(-value // unit) * unit


def encoded_shape(shape, codec):
    rows, cols = shape
    return round_up(rows, 32), round_up(cols, 128 if codec in CODEC_BPW else 32)


def matrix_bytes(shape, codec):
    rows, cols = encoded_shape(shape, codec)
    if codec in TILE_BYTES:
        return (rows // 32) * (cols // 32) * TILE_BYTES[codec]
    if codec in {"s2_k", "s3_k"}:
        return rows * cols * (2 if codec == "s2_k" else 3) // 8 + rows * cols // 64 * 2
    raise ValueError(f"Unknown matrix codec {codec}")


def rank_shape(adapter, spec, rank):
    q, kv = (0, 0) if spec.layer is None or spec.placement != "kv" else adapter.heads(spec.layer, spec.auxiliary)
    axis, spans = shard_slices(spec, rank, kv, q)
    shape = list(spec.shape)
    if axis is not None:
        shape[axis] = sum(hi - lo for lo, hi in spans)
    return tuple(shape), axis, spans


def experts_for(spec, rank):
    if spec.expert is not None:
        return (spec.expert,) if spec.expert % CHIPS == rank else ()
    return range(rank, spec.shape[0], CHIPS)


def expert_shape(spec):
    return spec.shape if spec.expert is not None else spec.shape[1:]


def _depth_weight(layer, layers):
    # GLM53's edge emphasis, using six roughly equal depth bands.
    edge = min(layer, layers - 1 - layer)
    if edge < max(1, layers // 8):
        return 160
    return 115 if edge < max(2, layers // 4) else 75


def codec_plan(adapter, inventory, mode, hundredths, sensitivity=None):
    """Bound routed bytes independently on each rank, with one codec per expert.

    Prioritize layer edges. A supplied down-projection Frobenius score table breaks
    ties inside each layer using the same salience measure as the GLM53 packer.
    """
    if mode in {"bfp4", "bfp4_r"}:
        return {}, "bfp4_i" if mode == "bfp4" else mode
    if mode != "mckp" or not 300 <= hundredths <= 350:
        raise ValueError("MCKP target must be in [3.00, 3.50] bits per routed weight")
    banks = defaultdict(list)
    for spec in inventory.values():
        if spec.precision == "expert":
            banks[spec.auxiliary, spec.layer].append(spec)
    if not banks:
        raise ValueError("MCKP requires routed expert matrices")

    groups = defaultdict(dict)
    for layer_aux, projections in banks.items():
        for spec in projections:
            shape = expert_shape(spec)
            counts = (prod(shape), *(matrix_bytes(shape, codec) for codec in CODEC_BPW))
            ids = [spec.expert] if spec.expert is not None else range(spec.shape[0])
            for e in ids:
                key = (*layer_aux, e)
                bank = groups[layer_aux[0], e % CHIPS]
                previous = bank.get(key, (0, 0, 0, 0))
                bank[key] = tuple(a + b for a, b in zip(previous, counts))

    chosen = {}
    for bank in groups.values():
        params = sum(cost[0] for cost in bank.values())
        limit = params * hundredths // 800
        used = sum(cost[1] for cost in bank.values())
        if used > limit:
            raise ValueError(f"MCKP budget too small after per-expert padding: {used} > {limit}")
        order = sorted(bank, key=lambda key: (
            -_depth_weight(min(key[1], adapter.layers - 1), adapter.layers),
            -(sensitivity or {}).get(f"{int(key[0])}:{key[1]}:{key[2]}", 0.0),
            key[2], key[1],
        ))
        # Preserve a small high-priority BFP4_R tier. The remaining groups each
        # choose the best affordable compact option, with identical quotas per rank
        # for these equally sized expert banks.
        n_anchor = max(1, len(order) // 64)
        for pos, key in enumerate(order):
            _, s2, s3, bfp4 = bank[key]
            options = (("bfp4_r", bfp4), ("s3_k", s3)) if pos < n_anchor else (("s3_k", s3),)
            chosen[key] = "s2_k"
            for codec, cost in options:
                if used + cost - s2 <= limit:
                    chosen[key] = codec
                    used += cost - s2
                    break
    return chosen, None


def weight_budget(adapter, inventory, mode, hundredths):
    plan, uniform = codec_plan(adapter, inventory, mode, hundredths)
    resident = [Counter() for _ in range(CHIPS)]
    optional = [Counter() for _ in range(CHIPS)]
    hist = [Counter() for _ in range(CHIPS)]
    expert_params = [0] * CHIPS
    expert_bytes = [0] * CHIPS
    unknown = []
    for name, spec in inventory.items():
        if spec.precision == "sidecar":
            continue
        if spec.shape is None:
            unknown.append(name)
            continue
        for rank in range(CHIPS):
            dest = optional[rank] if spec.auxiliary else resident[rank]
            if spec.precision == "expert":
                shape = expert_shape(spec)
                for e in experts_for(spec, rank):
                    codec = uniform or plan[spec.auxiliary, spec.layer, e]
                    count = matrix_bytes(shape, codec)
                    dest[spec.role] += count
                    if not spec.auxiliary:
                        hist[rank][codec] += prod(shape)
                        expert_params[rank] += prod(shape)
                        expert_bytes[rank] += count
            elif spec.placement == "expert":
                # Bias vectors are in a contiguous expert table.
                dest[spec.role] += len(experts_for(spec, rank)) * round_up(expert_shape(spec)[0], 32) * 2
            else:
                shape, _, _ = rank_shape(adapter, spec, rank)
                if spec.precision in TILE_BYTES:
                    count = matrix_bytes(shape, spec.precision)
                elif spec.role == "embedding":
                    count = prod(shape) * 2
                elif spec.role == "vision" or spec.precision == "raw" or len(shape) > 2:
                    size = DTYPE_BYTES[spec.dtype] if spec.precision == "raw" else (4 if spec.precision == "fp32" else 2)
                    count = round_up(prod(shape) * size, 32)
                else:
                    size = 4 if spec.precision == "fp32" else 2
                    rows, cols = shape if len(shape) == 2 else (1, prod(shape))
                    count = round_up(rows, 32) * round_up(cols, 32) * size
                dest[spec.role] += count

    return resident, optional, hist, [Fraction(8 * n, d) if d else None for n, d in
                                      zip(expert_bytes, expert_params)], unknown


def recurrent_bytes(adapter):
    c = adapter.c
    kinds = Counter(adapter.layer_kind(i) for i in range(adapter.layers))
    if adapter.family == "nemotron_h":
        heads = c["mamba_num_heads"] // CHIPS
        channels = heads * c["mamba_head_dim"] + 2 * c["n_groups"] // CHIPS * c["ssm_state_size"]
        ssm = heads * c["mamba_head_dim"] * c["ssm_state_size"] * 4
        conv = channels * c["conv_kernel"] * 2
        return kinds["mamba"] * (ssm + conv)
    if adapter.family == "qwen3_5_moe":
        kh, vh = c["linear_num_key_heads"] // CHIPS, c["linear_num_value_heads"] // CHIPS
        kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        conv = (2 * kh * kd + vh * vd) * c["linear_conv_kernel_dim"] * 2
        return kinds["gdn"] * (vh * kd * vd * 4 + conv)
    if adapter.family == "solar_open2":
        n = c["linear_attn_config"]["num_heads"] // CHIPS
        d = c["linear_attn_config"]["head_dim"]
        conv = 3 * n * d * c["linear_attn_config"]["short_conv_kernel_size"] * 2
        return kinds["kda"] * (n * d * d * 4 + conv)
    return 0


def kv_bytes(adapter, context, *, compact_windows=False):
    total = 0
    for layer in range(adapter.layers):
        if adapter.layer_kind(layer) != "attention":
            continue
        _, kv = adapter.heads(layer)
        local_kv = max(1, kv // CHIPS)
        window = adapter.window(layer)
        seq = min(context, window + 31) if compact_windows and window else context
        total += 2 * local_kv * adapter.head_dim * round_up(seq, 32) * 2
    if adapter.family == "minimax_m3_vl":
        sparse = adapter.c["sparse_attention_config"]
        heads = max(1, sparse["sparse_num_index_heads"] // CHIPS)
        total += adapter.layers * heads * sparse["sparse_index_dim"] * round_up(context, 32) * 2
    return total
