# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Validate the codec words of packed expert banks before device upload."""

import numpy as np

from .tensix_format import CODEC_BFP4_R, CODEC_NAME, CODEC_S15_5TRIT, CODEC_S2K, CODEC_S3K

SKIP = 255
BATCHED_MCKP_CODECS = (CODEC_S2K, CODEC_S3K, CODEC_S15_5TRIT)


def validate_banked_codecs(gu, dn, *, label, experts, banks, chips, decode_only=0, sharding="ep",
                           gu_declared=None, dn_declared=None):
    """Read just the metadata, including codec words from every rank and bank."""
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
        if declared is not None:
            expected = np.asarray(declared)
            if expected.shape != (experts,) or np.any((first[..., 0] != SKIP) & (first[..., 0] != expected)):
                raise ValueError(f"{label}: {part} bank codec disagrees with the store manifest")
        kinds.append(first[..., 0])

    gate, down = kinds
    if not np.array_equal(gate == SKIP, down == SKIP):
        raise ValueError(f"{label}: gate/up and down disagree about which experts are local")
    ranks_per_expert = chips if sharding == "tp4_i" else 1
    if np.any(np.count_nonzero(gate != SKIP, axis=0) != ranks_per_expert):
        raise ValueError(f"{label}: each expert must have a codec on {ranks_per_expert} rank(s) for {sharding}")
    first_extra = experts - decode_only
    routed = set(int(n) for n in np.unique(np.stack((gate[:, :first_extra], down[:, :first_extra])))) - {SKIP}
    if decode_only:
        extra = set(int(n) for n in np.unique(np.stack((gate[:, first_extra:], down[:, first_extra:])))) - {SKIP}
        if extra != {CODEC_BFP4_R}:
            raise ValueError(f"{label}: appended decode-only experts must use BFP4_R")
    if routed == {CODEC_BFP4_R}:
        return True
    if not routed or not routed.issubset(BATCHED_MCKP_CODECS):
        names = ", ".join(CODEC_NAME[n] for n in sorted(routed)) or "none"
        raise ValueError(f"{label}: unsupported routed codecs for batched prefill ({names})")
    return False
