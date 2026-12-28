# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-side layout selection for four-chip SwiGLU MCKP stores."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .prompt_pieces import TILE, prompt_lengths


def resolve_expert_sharding(expert_sharding: str | None) -> str:
    """The caller's choice, else STRATA_MOE_SHARDING, else ep."""
    return expert_sharding or os.environ.get("STRATA_MOE_SHARDING", "").strip().lower() or "ep"


def expert_dims(cfg: dict) -> tuple[int, int, int]:
    return int(cfg["hidden_size"]), int(cfg["moe_intermediate_size"]), int(cfg["n_routed_experts"])


def mckp_tp4i_shape(cfg: dict) -> dict:
    from tt_strata.kernels.strata_moe_tp4i import MAX_PREFILL_BUCKETS, MAX_PREFILL_EXPERTS, validate_tp4i_shape

    H, I, E = expert_dims(cfg)
    shape = validate_tp4i_shape(H, I, E, 4, dn_cpb=int(os.environ.get("STRATA_DN_CPB", "10")))
    rows, k = prompt_lengths()[-1], int(cfg["num_experts_per_tok"])
    if not 0 < k <= min(16, E) or E > MAX_PREFILL_EXPERTS:
        raise ValueError(f"unsupported routing shape E={E}, k={k}")
    if not shape["prefill_it_mod8_ok"] or shape["nc_max"] > 4 or E + rows * k // TILE + 8 > MAX_PREFILL_BUCKETS:
        raise ValueError(f"unsupported {rows}-row prefill for H={H}, I={I}, E={E}, k={k}, dn_cpb={shape['dn_cpb']}")
    return shape


def tp4i_source(prefix: Path, shape: dict, *, report_fallback: bool = False) -> str:
    """Choose a compatible expert image from the current pack."""
    from tt_strata.kernels.strata_moe_tp4i import CODEC_S2K, CODEC_S3K, check_sidecar_size
    from tt_strata.packers.prepack_glm53_bh_ep4 import ep4_codec_tables, sidecar_matches_mckp

    H, I, E, I_loc, banks = (shape[k] for k in ("H", "I_full", "E", "I_loc", "banks"))
    codecs = (CODEC_S2K, CODEC_S3K)
    errors = []
    # Fastest first: the EP4 image splits about ten times faster than the codes pack, to the same bytes.
    for kind in ("bh_tp4i", "bh_ep4", "mckp"):
        stem = str(prefix) if kind == "mckp" else f"{prefix}.{kind}"
        jp, bp = Path(f"{stem}.json"), Path(f"{stem}.bin")
        if not (jp.is_file() and bp.is_file()):
            continue
        try:
            m = json.loads(jp.read_text())
            if (m["H"], m["I"], m["E"]) != (H, I_loc if kind == "bh_tp4i" else I, E):
                raise ValueError("weight shape differs from config.json")
            if m.get("act_mode", "swiglu") != "swiglu" or m.get("group_size", 64) != 64:
                raise ValueError("expected SwiGLU and group size 64")
            if kind == "mckp":
                records = m["records"]
                if sorted(r["e"] for r in records) != list(range(E)) or any(r["codec"] not in codecs for r in records):
                    raise ValueError("expected one S2_K or S3_K record per expert")
                end = max(r["off"] + sum(r["lens"]) for r in records)
                if bp.stat().st_size < max(m.get("bytes", 0), end):
                    raise ValueError("binary ends before the last record")
            else:
                if not sidecar_matches_mckp(prefix, m):
                    raise ValueError("packed image is from different or unverified MCKP codes")
                if m["chips"] != 4 or m["banks"] != banks:
                    raise ValueError("expected four chips and eight banks")
                if kind == "bh_tp4i":
                    if m["sharding"] != "tp4_i" or m["I_full"] != I or m["gu_ps"] != shape["gu_ps"]:
                        raise ValueError("TP4_I sidecar layout differs from the requested layout")
                    if (len(m["codecs"]) != E or m.get("codecs_dn", m["codecs"]) != m["codecs"]
                            or any(c not in codecs for c in m["codecs"])):
                        raise ValueError("TP4_I sidecar must contain an S2_K or S3_K codec per expert")
                elif (H, I) != (4096, 2048) or E % 4:
                    raise ValueError("the EP4 conversion requires H=4096, I=2048, and E divisible by four")
                check_sidecar_size(bp, m)
                for name in ("gu", "dn", "gu_meta", "dn_meta"):
                    tensor = m["tensors"][name]
                    rows, width = (E * banks, 64) if name.endswith("_meta") else (m[f"{name}_r"], banks * m[f"{name}_wrow"])
                    if tensor["shape"] != [4, rows, width]:
                        raise ValueError(f"invalid {name} in packed image")
                if kind == "bh_ep4":
                    ep4_codec_tables(bp, m)
            if errors and report_fallback:
                print(f"[TP4_I] {prefix.name}: using {kind} after rejecting {', '.join(errors)}", flush=True)
            return kind
        except (KeyError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{jp.name} ({exc})")
    details = f" Rejected {', '.join(errors)}." if errors else ""
    raise ValueError(
        f"{prefix}: no compatible TP4_I source.{details} Restore the .mckp.json/.mckp.bin pair or "
        "the original EP4 files, or prepack with --sharding tp4_i."
    )


def tp4i_layout(shape: dict) -> str:
    """The name of the split image in the pack's list of sums."""
    return f"tp4_i-ps{shape['gu_ps']}"


def pack_tp4i(prefix: Path, shape: dict, *, workers: int = 8) -> dict:
    from tt_strata.kernels import weight_sums
    from tt_strata.kernels.strata_moe_tp4i import pack_tp4i_from_mckp_file, read_tp4i_sidecar

    source = tp4i_source(prefix, shape, report_fallback=True)
    if source == "bh_tp4i":
        packed = read_tp4i_sidecar(prefix)
        # The routed-only S2_K/S3_K image stores whole down banks regardless of the worker split.
        packed["meta"]["dn_cpb"] = shape["dn_cpb"]
        return packed
    if source == "bh_ep4":
        from tt_strata.packers.prepack_glm53_bh_ep4 import transcode_ep4_to_tp4i

        def split():
            packed = transcode_ep4_to_tp4i(prefix, shape, workers=workers)
            return tuple(packed[name] for name in weight_sums.PARTS), packed

        return weight_sums.derived(f"{prefix}.bh_ep4.bin", tp4i_layout(shape), split)[1]
    return pack_tp4i_from_mckp_file(
        prefix, H=shape["H"], I_full=shape["I_full"], E=shape["E"], chips=4, banks=shape["banks"],
        gu_ps=shape["gu_ps"], dn_cpb=shape["dn_cpb"], act_mode="swiglu", workers=workers,
    )
