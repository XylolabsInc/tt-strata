# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Validate the codec words of packed expert banks before device upload."""

import logging

import numpy as np

from .tensix_format import CODEC_BFP4_R, CODEC_NAME, CODEC_S15_5TRIT, CODEC_S2K, CODEC_S3K, TILE

SKIP = 255
MAX_PREFILL_BUCKETS = 768
MAX_PREFILL_TOKENS = 512
BATCHED_MCKP_CODECS = frozenset((CODEC_S2K, CODEC_S3K, CODEC_S15_5TRIT))
_CODEC_IDS = frozenset(map(str, CODEC_NAME))
_LOG = logging.getLogger(__name__)


def mckp_bucket_capacity(local_experts: int, k: int, padded_rows: int) -> int:
    """Workspace shape shared by all prompts of the same padded length."""
    need = local_experts + (padded_rows * k) // TILE + 8
    return min(MAX_PREFILL_BUCKETS, ((need + 15) // 16) * 16)


def _check_ep_placement(label, rank, local_experts, nominal, experts):
    # The old workspace size assumes nominal placement. For a top-k router,
    # an expert gets at most one assignment per input row and a new bucket
    # every 32 assignments. Check the supported padded shapes before upload.
    for rows in range(TILE, MAX_PREFILL_TOKENS + 1, TILE):
        for k in range(1, min(TILE, experts) + 1):
            assignments = rows * k
            active = min(local_experts, assignments)
            needed = min(active * (rows // TILE), active + (assignments - active) // TILE)
            capacity = mckp_bucket_capacity(nominal, k, rows)
            if needed > capacity:
                raise ValueError(f"{label}: EP rank {rank} owns {local_experts} routed experts with an allotment of "
                                 f"{nominal}. Prefill at {rows} rows and top-{k} can need {needed} buckets, "
                                 f"capacity is {capacity}. Repack with balanced EP placement.")


def record_codec_declaration(records, experts, *, label):
    """Read the optional raw-code records accompanying a packed bank image."""
    if not records:
        return None
    try:
        by_id = {int(record["e"]): record.get("codec") for record in records}
        if len(records) == experts and by_id.keys() == set(range(experts)):
            return [by_id[e] for e in range(experts)]
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        pass
    _LOG.warning("%s has an unrecognized expert record list. Using packed bank codecs.", label)
    return None


def _codec_counts(codes):
    ids, counts = np.unique(codes[codes != SKIP], return_counts=True)
    return dict(zip(map(int, ids), map(int, counts), strict=True))


def _check_declaration(codes, declared, *, label, part, sharding):
    if declared is None:
        return
    if isinstance(declared, dict):
        # DeepSeek and Ling describe each projection with counts, including
        # zero counts. EP has one owner per expert. TP4_I repeats the list on
        # each rank, so each rank has its own copy of the counts.
        counts = declared.get("gu" if part == "gate/up" else "dn")
        if isinstance(counts, dict) and all(
            str(codec) in _CODEC_IDS and type(count) is int and count >= 0
            for codec, count in counts.items()
        ):
            expected = {int(codec): count for codec, count in counts.items() if count}
            ranks = codes if sharding == "tp4_i" else (codes.ravel(),)
            if all(_codec_counts(rank) == expected for rank in ranks):
                return
        _LOG.warning("%s %s codec counts disagree with the store manifest. Using packed bank codecs.", label, part)
        return
    try:
        expected = np.asarray(declared)
    except (TypeError, ValueError):
        expected = None
    if (expected is not None and expected.shape == (codes.shape[-1],) and expected.dtype.kind in "iu"
            and np.all((codes == SKIP) | (codes == expected))):
        return
    _LOG.warning("%s %s codec list disagrees with the store manifest. Using packed bank codecs.", label, part)


def validate_banked_codecs(gu, dn, *, label, experts, banks, chips, decode_only=0, sharding="ep",
                           gu_declared=None, dn_declared=None, batched_prefill=True) -> tuple[frozenset[int], int]:
    """Return the routed codecs and the largest routed expert count on one rank."""
    if not 0 <= decode_only < experts:
        raise ValueError(f"{label}: invalid decode-only expert count {decode_only}")
    kinds = []
    for part, table, declared in (("gate/up", gu, gu_declared), ("down", dn, dn_declared)):
        if table.dtype != np.uint8 or table.size != chips * experts * banks * 64:
            raise ValueError(f"{label}: invalid {part} expert metadata shape or type")
        codes = table.reshape(chips, experts, banks, 64).view("<u4")[..., 0]
        first = codes[:, :, :1]
        codes_present = set(int(n) for n in np.unique(codes))
        unknown = sorted(codes_present - CODEC_NAME.keys() - {SKIP})
        if unknown:
            raise ValueError(f"{label}: unknown {part} expert codec(s) {unknown}")
        if np.any(codes != first):
            raise ValueError(f"{label}: inconsistent {part} codec across an expert's banks")
        per_expert = first[..., 0]
        _check_declaration(per_expert, declared, label=label, part=part, sharding=sharding)
        kinds.append(per_expert)

    gate, down = kinds
    if not np.array_equal(gate == SKIP, down == SKIP):
        raise ValueError(f"{label}: gate/up and down disagree about which experts are local")
    ranks_per_expert = chips if sharding == "tp4_i" else 1
    owners = gate != SKIP
    if np.any(np.count_nonzero(owners, axis=0) != ranks_per_expert):
        raise ValueError(f"{label}: each expert must have a codec on {ranks_per_expert} rank(s) for {sharding}")
    first_extra = experts - decode_only
    per_rank = np.count_nonzero(owners[:, :first_extra], axis=1)
    rank = int(per_rank.argmax())
    local_experts = int(per_rank[rank])
    # EP bucket capacities are based on the base experts allotted to each rank.
    # The shared experts appended for decode are outside that allotment.
    nominal = first_extra // chips
    if sharding != "tp4_i" and batched_prefill and local_experts > nominal:
        _check_ep_placement(label, rank, local_experts, nominal, first_extra)
    routed = set(int(n) for n in np.unique(np.stack((gate[:, :first_extra], down[:, :first_extra])))) - {SKIP}
    if decode_only:
        extra = set(int(n) for n in np.unique(np.stack((gate[:, first_extra:], down[:, first_extra:])))) - {SKIP}
        if extra != {CODEC_BFP4_R}:
            raise ValueError(f"{label}: appended decode-only experts must use BFP4_R")
    return frozenset(routed), local_experts
