# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""NemoChonk request limits and Strata resident DRAM preflight."""

from bisect import bisect_right
import json
from numbers import Integral
import os
from pathlib import Path

from safetensors import safe_open

from tt_strata.format.mckp_metadata import check_prefill_placement
from tt_strata.kernels.bh_dsa_topk_mask import MAX_DSA_SEQ
from tt_strata.kernels.strata_moe_tp4i import validate_tp4i_shape
from . import bh_tp4_ops as tp4
from .prompt_pieces import configured_prompt_piece

TILE = tp4.TILE
TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048, "fp32": 4096}
DRAM_ALIGNMENT = 64


class ContextLimitError(ValueError):
    """The requested sequence cannot be loaded on this configuration."""


def validate_max_seq(store, max_seq: int, *, force_sparse: bool = False) -> None:
    if max_seq < 1:
        raise ContextLimitError("--max-seq must be positive")
    if any(block.get("has_indexer") for block in store.blocks):
        if force_sparse or max_seq > int(store.params["dsa"]["topk"]):
            if max_seq > MAX_DSA_SEQ or max_seq % TILE:
                raise ContextLimitError(
                    f"--max-seq {max_seq} must be a multiple of {TILE} up to {MAX_DSA_SEQ} for sparse DSA"
                )


def validate_prompt_length(store, max_seq: int, length: int) -> None:
    if length < 1:
        raise ContextLimitError("Prompt must contain at least one token")
    if length > max_seq:
        raise ContextLimitError(f"Prompt has {length} tokens and exceeds --max-seq {max_seq}")
    if any(block.get("mixer_type") == "dsa" for block in store.blocks):
        topk = int(store.params["dsa"]["topk"])
        if length > topk:
            raise ContextLimitError(f"Prompt has {length} tokens and exceeds the DSA prefill limit of {topk}")


def validate_decode_position(max_seq: int, position: int) -> None:
    if not isinstance(position, Integral) or not 0 <= position < max_seq:
        raise ContextLimitError(
            f"Decode position {position!r} must be an integer in [0, {max_seq}) for --max-seq {max_seq}"
        )


def validate_strata_profile(store, chips: int, max_seq: int, trunk_profile: str | None) -> None:
    # Flash has 52 blocks and 36 routed MoE blocks. At 4,224 positions its GDP
    # weights alone would add about 1.64 GiB/chip over gdp_bfp8's 0.37 GiB/chip free.
    if (
        chips == 4 and trunk_profile == "bf16" and max_seq >= 4224
        and len(store.blocks) == 52 and sum(b["ffn_type"] == "moe" for b in store.blocks) == 36
    ):
        raise ContextLimitError(
            f"Flash TP4 Strata with --trunk-profile bf16 and --max-seq {max_seq} "
            "exceeds the Blackhole DRAM budget. Use --trunk-profile gdp_bfp8 or balanced."
        )


def validate_prompt_piece(
    store,
    chips: int,
    max_seq: int,
    trunk_profile: str | None,
    expert_sharding: str,
    moe_mode: str,
) -> int:
    """Validate STRATA_PROMPT_PIECE against NemoChonk bucket and DRAM limits."""
    try:
        piece = configured_prompt_piece()
    except ValueError as exc:
        raise ContextLimitError(str(exc)) from exc
    if piece == 512:
        return piece
    if moe_mode != "strata":
        return piece
    if chips == 1:
        raise ContextLimitError(
            f"Single-chip Strata NemoChonk is limited to 512-token pieces (STRATA_PROMPT_PIECE={piece}); "
            "EP1 DRAM headroom does not cover 1,024- or 2,048-token piece temporaries."
        )
    moe = store.params.get("moe")
    if moe:
        E_tot = int(moe["num_experts"])
        k = int(moe["num_experts_per_tok"])
        local_experts = E_tot if expert_sharding == "tp4_i" else (E_tot + chips - 1) // chips
        try:
            check_prefill_placement(f"NemoChonk {expert_sharding}", 0, local_experts, k, (piece,))
        except ValueError as exc:
            raise ContextLimitError(str(exc)) from exc
    effective_profile = "balanced" if trunk_profile is None else trunk_profile
    is_flash = len(store.blocks) == 52 and sum(b["ffn_type"] == "moe" for b in store.blocks) == 36
    if chips == 4 and is_flash and piece == 2048 and effective_profile not in ("balanced", "bfp4"):
        raise ContextLimitError(
            f"Flash TP4 Strata with --trunk-profile {effective_profile} cannot run STRATA_PROMPT_PIECE=2048 "
            "(~303 MiB temporary DRAM peak vs ~0.37 GiB free on gdp_bfp8). "
            "Use --trunk-profile balanced or STRATA_PROMPT_PIECE=1024."
        )
    return piece


def _ceil_div(size: int, unit: int) -> int:
    return (size + unit - 1) // unit


def _row_bytes(rows: int, width_bytes: int, banks: int) -> int:
    return _ceil_div(rows, banks) * _ceil_div(width_bytes, DRAM_ALIGNMENT) * DRAM_ALIGNMENT


def _tile_bytes(rows: int, cols: int, banks: int, fmt: str, *, batch: int = 1) -> int:
    tiles = batch * _ceil_div(rows, TILE) * _ceil_div(cols, TILE)
    return _ceil_div(tiles, banks) * TILE_BYTES[fmt]


def ep1_layout_paths(store) -> list[Path]:
    paths = []
    for block in store.blocks:
        if block["ffn_type"] != "moe":
            continue
        for index in range(4):
            prefix = store.expert_slice_prefix(block["mixer_idx"], index)
            manifest = Path(f"{prefix}.bh_ep1.json")
            for path in (manifest, manifest.with_suffix(".bin")):
                if not path.is_file():
                    raise ContextLimitError(
                        f"Cannot calculate the EP1 Strata DRAM budget because {path} is missing. "
                        "Use a store with prepacked Blackhole EP1 sidecars."
                    )
            paths.append(manifest)
    return paths


def _expert_bytes(store, banks: int, paths: list[Path]) -> int:
    moe = store.params["moe"]
    latent = int(moe.get("expert_latent_dim", moe.get("latent_dim")))
    width = int(moe["expert_hidden_dim"]) // 4
    experts = int(moe["num_experts"])
    workers = int(os.environ.get("STRATA_DN_CPB", "6"))
    bank_cols = _ceil_div(latent // TILE, banks)
    total = 0
    for path in paths:
        try:
            meta = json.loads(path.read_text())
            if (
                (meta["H"], meta["I"], meta["E"], meta["banks"], meta.get("chips", 1))
                != (latent, width, experts, banks, 1)
                or meta.get("act_mode") != "clamped_relu2"
                or min(meta.get("dn_cpb", workers), bank_cols) != min(workers, bank_cols)
            ):
                raise ValueError("layout is incompatible with this EP1 configuration")
            for name in ("gu", "dn"):
                total += _row_bytes(meta[f"{name}_r"], meta[f"{name}_wrow"], 1)
                _, rows, cols = meta["tensors"][f"{name}_meta"]["shape"]
                total += _row_bytes(rows, cols, banks)
        except (OSError, TypeError, ValueError, KeyError) as exc:
            raise ContextLimitError(f"Cannot calculate the EP1 Strata DRAM budget from {path} ({exc})") from exc
    return total


def _resident_bytes(host, head_fmt: str, banks: int, experts: int) -> int:
    store, p = host.store, host.params
    dim = host.dim

    def matrix(rows, cols, fmt, *, head=False):
        layout = tp4._fl_layout(host.device, rows, cols, fmt)
        if layout is not None:
            _, subblock_width, subblocks_per_bank = layout
            return (cols // TILE) * subblock_width * subblocks_per_bank * TILE_BYTES[fmt]
        if head and tp4._use_dr() and rows >= 512 and cols % TILE == 0:
            rows = _ceil_div(rows, TILE * banks) * TILE * banks
        return _tile_bytes(rows, cols, banks, fmt)

    def norm(width):
        return _row_bytes(_ceil_div(width, TILE), TILE * 2, banks)

    resident = experts + _tile_bytes(128, 128, banks, "bf16")  # FWHT matrix
    resident += _row_bytes(host.vocab, dim * 2, banks)  # embedding
    resident += matrix(host.vocab, dim, head_fmt, head=True) + norm(dim)
    gdp = p.get("gdp") or p["gated_delta_product"]
    g_heads, key_dim, value_dim = (int(gdp[k]) for k in ("n_qk_heads", "qk_head_dim", "v_head_dim"))
    updates, conv = (int(gdp[k]) for k in ("num_householder", "conv_kernel_size"))
    conv_width = g_heads * (key_dim * (updates + 1) + value_dim * updates)
    decay_width = _ceil_div(g_heads, TILE) * TILE
    decay_beta = decay_width + _ceil_div(g_heads * updates, TILE) * TILE
    dsa_heads, dsa_dim = int(p["n_heads"]), int(p["head_dim"])
    idx_heads, idx_dim = int(p["dsa"]["n_heads"]), int(p["dsa"]["head_dim"])
    moe = p["moe"]
    latent = int(moe.get("expert_latent_dim", moe.get("latent_dim")))
    num_experts = int(moe["num_experts"])
    for block in store.blocks:
        idx, sub = block["block_idx"], block["mixer_idx"]
        resident += norm(dim)
        if block["mixer_type"] == "gdp":
            fmt = "bfp8" if idx in host.bfp8_gdp_blocks else host.gdp_default_fmt
            resident += matrix(conv_width + g_heads * value_dim, dim, fmt)
            resident += matrix(decay_beta, dim, "bf16") + matrix(dim, g_heads * value_dim, fmt)
            resident += (2 * conv - 1) * _tile_bytes(1, conv_width, banks, "bf16")
            resident += 2 * _tile_bytes(1, decay_width, banks, "fp32")
            resident += _tile_bytes(1, value_dim, banks, "fp32", batch=g_heads)
            resident += _tile_bytes(key_dim, value_dim, banks, "fp32", batch=g_heads)
        else:
            fmt = host.dsa_fmt
            resident += matrix((dsa_heads + 2) * dsa_dim, dim, fmt) + matrix(dim, dsa_heads * dsa_dim, fmt)
            if block["has_indexer"]:
                resident += 2 * (_tile_bytes(1, dim, banks, "bf16") + _tile_bytes(1, idx_dim, banks, "bf16"))
                resident += matrix(idx_heads * idx_dim, dim, fmt) + matrix(idx_dim, dim, "bf16")
                resident += matrix(TILE, dim, "bf16")

        if block["ffn_type"] == "none":
            continue
        resident += norm(dim)
        if block["ffn_type"] == "moe":
            resident += norm(dim) + norm(latent)
            resident += matrix(num_experts, dim, "bf16") + _tile_bytes(1, num_experts, banks, "fp32")
            resident += matrix(latent, dim, host.latent_fmt) + matrix(dim, latent, host.latent_fmt)
            prefix = f"layers.{sub}.shared_experts"
            fmt = "bfp8" if idx in host.bfp8_shared_blocks else host.shared_default_fmt
        else:
            prefix = f"layers.{block['ffn_idx']}.ffn.ffn"
            fmt = host.dense_fmt
        with safe_open(store.root / f"dense/block_{idx:02d}.safetensors", framework="pt", device="cpu") as weights:
            for proj in ("w1", "w2"):
                rows, cols = weights.get_slice(f"{prefix}.{proj}.weight").get_shape()
                resident += matrix(rows, cols, fmt)
    return resident


def check_ep1_context(host, head_fmt: str) -> None:
    """Budget resident buffers for a prepacked EP1 store before loading weights."""
    paths = ep1_layout_paths(host.store)
    if not paths:
        return

    import ttnn

    grid = host.device.dram_grid_size()
    banks = int(grid.x * grid.y)
    experts = _expert_bytes(host.store, banks, paths)
    free = ttnn.get_memory_view(host.device, ttnn.BufferType.DRAM).total_bytes_free_per_bank
    # EP1 loads retain one additional BF16 tile per bank in the allocator.
    fixed = _resident_bytes(host, head_fmt, banks, experts) + TILE_BYTES["bf16"]
    p = host.params
    dsa_count = sum(b["mixer_type"] == "dsa" for b in host.store.blocks)
    indexed_count = sum(b["has_indexer"] for b in host.store.blocks)

    def kv_bytes(seq):
        kv = _tile_bytes(seq, int(p["head_dim"]), banks, "bf16")
        index = _tile_bytes(seq, int(p["dsa"]["head_dim"]), banks, "bf16")
        return 2 * dsa_count * kv + indexed_count * index

    needed = fixed + kv_bytes(host.max_seq)
    if needed > free:
        sizes = range(0, host.max_seq + TILE, TILE)
        limit = sizes[max(0, bisect_right(sizes, free - fixed, key=kv_bytes) - 1)]
        raise ContextLimitError(
            f"--max-seq {host.max_seq} needs {needed / 2**20:.2f} MiB per DRAM bank; "
            f"{free / 2**20:.2f} MiB available with the configured trace reserve. "
            + (f"Use --max-seq {limit} or lower." if limit else "The model requires a smaller weight profile or store.")
        )


def validate_expert_sharding(store, chips: int, expert_sharding: str, moe_mode: str) -> None:
    """Validate opt-in `tp4_i` expert sharding; `ep` (default) is a no-op."""
    if expert_sharding == "ep":
        return
    if expert_sharding != "tp4_i":
        raise ContextLimitError(f"Unknown --expert-sharding {expert_sharding!r}; expected 'ep' or 'tp4_i'")
    if moe_mode != "strata":
        raise ContextLimitError("--expert-sharding tp4_i is only supported with --moe-mode strata")
    if chips != 4:
        raise ContextLimitError(f"--expert-sharding tp4_i requires --chips 4, got {chips}")

    moe = store.params.get("moe")
    if not moe:
        return
    H_lat = int(moe.get("expert_latent_dim", moe.get("latent_dim")))
    I_full = int(moe["expert_hidden_dim"])
    E_tot = int(moe["num_experts"])
    dn_cpb = int(os.environ.get("STRATA_DN_CPB", "6"))
    try:
        validate_tp4i_shape(H_lat, I_full, E_tot, chips, act_mode="clamped_relu2", dn_cpb=dn_cpb)
    except ValueError as exc:
        raise ContextLimitError(f"Store shape incompatible with TP4_I: {exc}") from exc

    for block in store.blocks:
        if block["ffn_type"] != "moe":
            continue
        sub = block["mixer_idx"]
        if store.has_tp4i(sub):
            continue
        has_ep4 = all(
            Path(f"{store.expert_slice_prefix(sub, s)}.bh_ep4.json").is_file()
            and Path(f"{store.expert_slice_prefix(sub, s)}.bh_ep4.bin").is_file()
            for s in range(chips)
        )
        if not has_ep4:
            tp_pref = store.expert_tp4i_prefix(sub)
            raise ContextLimitError(
                f"MoE sublayer {sub:02d} has neither {tp_pref}.bh_tp4i.{{json,bin}} "
                f"nor all {chips} EP4 slice sidecars for zero-requantization TP4_I loading."
            )
