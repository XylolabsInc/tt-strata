# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-side scratch layout for `bh_moe_bucket.cpp` (no ttnn or torch imports).

Single source of truth for the circular-buffer byte offsets and page count of
the 1-core BRISC local-expert bucketer. The `constexpr` offsets in
`cpp/bh_moe_bucket.cpp` follow the same sequence.
"""

from __future__ import annotations

TILE = 32
SCR_PAGE = 4096
MAX_BUCKET_TOKENS = 2048
MAX_BUCKET_COUNT = 1024
MAX_BUCKET_EXPERTS = 576
# Conservative Blackhole worker L1 limit matching scatter_mm_layout.py.
MAX_BUCKET_CB_BYTES = 1_363_148


def align64(n: int) -> int:
    return (n + 63) & ~63


def bucket_scratch_layout(
    max_tokens: int,
    max_buckets: int,
    max_experts: int = MAX_BUCKET_EXPERTS,
) -> dict[str, int]:
    """Compute 64B-aligned L1 scratch byte offsets and CB page count for `bh_moe_bucket.cpp`.

    Args:
        max_tokens: Padded token row count (multiple of 32, in [32, MAX_PREFILL_TOKENS]).
        max_buckets: Maximum bucket count (in [1, MAX_PREFILL_BUCKETS]).
        max_experts: Global expert count E (in [1, MAX_BUCKET_EXPERTS]).
    """
    if not (TILE <= max_tokens <= MAX_BUCKET_TOKENS and max_tokens % TILE == 0):
        raise ValueError(
            f"max_tokens must be a multiple of {TILE} in [{TILE}, {MAX_BUCKET_TOKENS}], got {max_tokens}"
        )
    if not (1 <= max_buckets <= MAX_BUCKET_COUNT):
        raise ValueError(
            f"max_buckets must be in [1, {MAX_BUCKET_COUNT}], got {max_buckets}"
        )
    if not (1 <= max_experts <= MAX_BUCKET_EXPERTS):
        raise ValueError(
            f"max_experts must be in [1, {MAX_BUCKET_EXPERTS}], got {max_experts}"
        )

    ids_off = 0
    w_off = align64(ids_off + max_tokens * 64)
    meta_off = align64(w_off + max_tokens * 64)
    desc_off = align64(meta_off + max_experts * 64)
    bw_off = align64(desc_off + max_buckets * 128)
    hdr_off = align64(bw_off + max_buckets * 64)
    is_local_off = align64(hdr_off + 128)
    cnt_off = align64(is_local_off + max_experts)
    bbase_off = align64(cnt_off + max_experts * 2)
    filled_off = align64(bbase_off + max_experts * 2)
    total_bytes = align64(filled_off + max_experts * 2)
    pages = (total_bytes + SCR_PAGE - 1) // SCR_PAGE
    alloc_bytes = pages * SCR_PAGE
    if alloc_bytes > MAX_BUCKET_CB_BYTES:
        raise ValueError(
            f"bucket scratch CB requires {alloc_bytes} B > {MAX_BUCKET_CB_BYTES} B "
            f"(max_tokens={max_tokens}, max_buckets={max_buckets}, max_experts={max_experts})"
        )

    return {
        "max_tokens": max_tokens,
        "max_buckets": max_buckets,
        "max_experts": max_experts,
        "ids_off": ids_off,
        "w_off": w_off,
        "meta_off": meta_off,
        "desc_off": desc_off,
        "bw_off": bw_off,
        "hdr_off": hdr_off,
        "is_local_off": is_local_off,
        "cnt_off": cnt_off,
        "bbase_off": bbase_off,
        "filled_off": filled_off,
        "total_bytes": total_bytes,
        "pages": pages,
        "alloc_bytes": alloc_bytes,
    }
