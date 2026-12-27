# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device/simulator verification for long prompt pieces (up to T = 2,048 and 1,024 buckets).

1) Seeded random top-k routes through `bucket_local_experts` at T = 512, 1024, 2048, and 1500,
   compared word-by-word (`bkt_hdr`, `bkt_desc`, `bkt_w`) against a NumPy reference.
2) One small Strata MCKP MoE layer (`H=512, I=512, E=16, k=4`, mixed S2_K / S3_K) packed from
   random weights via `strata_moe_tp4i.build_tp4i_rank_buffers` + `upload_packed_layer`:
   one piece of 2,048 tokens compared against four pieces of 512 tokens, reporting the largest
   difference in ULPs.

Usage (simulator or single Blackhole chip):
  python3 tests/v2/test_long_piece_device.py
  python3 tests/v2/test_long_piece_device.py --host-only
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
import torch

from tt_strata.format.mckp_metadata import SKIP, mckp_bucket_capacity
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, fwht128_and_quantize_strata
from tt_strata.kernels import bucket_layout as bkl
from tt_strata.kernels import strata_moe_tp4i as tp4i

TILE = 32


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """Round finite float32 array to BF16 uint16 (round-to-nearest-even)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def bf16_is_nonfinite(u16: np.ndarray) -> np.ndarray:
    return (u16 & np.uint16(0x7FFF)) >= np.uint16(0x7F80)


def bf16_to_ordered_i32(u16: np.ndarray) -> np.ndarray:
    """Monotonic signed integer order over finite BF16 values (+0 and -0 both map to 0)."""
    u = u16.astype(np.int32)
    return np.where((u & 0x8000) != 0, -(u & 0x7FFF), u)


def numpy_bucket_reference(
    ids_u16: np.ndarray,
    w_u16: np.ndarray,
    is_local: np.ndarray,
    *,
    T: int,
    k: int,
    max_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy mirror of `bh_moe_bucket.cpp` returning `(hdr_u32, desc_u16, bw_u16)`."""
    E = len(is_local)
    by_expert: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for t in range(T):
        for s in range(k):
            e = int(ids_u16[t, s])
            if e < E and is_local[e]:
                by_expert[e].append((t, int(w_u16[t, s])))

    buckets: list[tuple[int, list[tuple[int, int]]]] = []
    for e in range(E):
        hits = by_expert.get(e)
        if not hits:
            continue
        for start in range(0, len(hits), TILE):
            buckets.append((e, hits[start : start + TILE]))

    required = len(buckets)
    n_b = 0 if required > max_buckets else required

    hdr = np.zeros((32,), dtype=np.uint32)
    hdr[0] = n_b
    hdr[1] = T
    hdr[2] = required

    desc = np.zeros((n_b, 64), dtype=np.uint16)
    desc[:, 32:] = np.uint16(0xFFFF)
    bw = np.zeros((n_b, 32), dtype=np.uint16)
    for b in range(n_b):
        e, hits = buckets[b]
        m = len(hits)
        desc[b, 0] = np.uint16(e)
        desc[b, 1] = np.uint16(m)
        for r, (tok, w_bits) in enumerate(hits):
            desc[b, 32 + r] = np.uint16(tok)
            bw[b, r] = np.uint16(w_bits)
    return hdr, desc, bw


def make_random_routes(
    seed: int,
    *,
    T: int,
    t_pad: int,
    E: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build seeded `[t_pad, 32]` uint16 expert IDs and BF16 uint16 routing weights."""
    rng = np.random.default_rng(seed)
    ids = np.full((t_pad, 32), 0xFFFF, dtype=np.uint16)
    w_u16 = np.zeros((t_pad, 32), dtype=np.uint16)
    for t in range(T):
        ids[t, :k] = rng.choice(E, size=k, replace=False).astype(np.uint16)
        raw = rng.uniform(0.05, 1.0, size=k).astype(np.float32)
        raw /= raw.sum()
        w_u16[t, :k] = f32_to_bf16_u16_rne(raw)
    return ids, w_u16


def run_bucket_tests(dev) -> None:
    import ttnn

    from tt_strata.kernels import strata_moe_prefill as pre

    E = 288
    E_loc = 72
    k = 8
    banks = int(dev.dram_grid_size().x * dev.dram_grid_size().y)
    is_local = (np.arange(E) % 4) == 0
    assert int(is_local.sum()) == E_loc

    # Minimal gu_meta table: codec != 255 on local experts, 255 on remote experts.
    gu_meta_u32 = np.zeros((E * banks, 16), dtype=np.uint32)
    for e in range(E):
        gu_meta_u32[e * banks : (e + 1) * banks, 0] = CODEC_S2K if is_local[e] else SKIP
    gu_meta_dev = ttnn.from_torch(
        torch.from_numpy(gu_meta_u32.view(np.uint8).reshape(E * banks, 64).copy()),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pack_stub = {"E": E, "E_loc": E_loc, "chips": 4, "banks": banks, "gu_meta": gu_meta_dev}

    try:
        for seed, T, t_pad in [
            (201, 512, 512),
            (202, 1024, 1024),
            (203, 2048, 2048),
            (204, 1500, 2048),
        ]:
            max_buckets = mckp_bucket_capacity(E_loc, k, t_pad)
            ids_u16, w_u16 = make_random_routes(seed, T=T, t_pad=t_pad, E=E, k=k)
            ref_hdr, ref_desc, ref_bw = numpy_bucket_reference(
                ids_u16, w_u16, is_local, T=T, k=k, max_buckets=max_buckets
            )

            ids_dev = ttnn.from_torch(
                torch.from_numpy(ids_u16.astype(np.int32).reshape(1, 1, t_pad, 32)),
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            w_dev = ttnn.from_torch(
                torch.from_numpy(w_u16.view(np.int16).copy()).view(torch.bfloat16).reshape(1, 1, t_pad, 32),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            hdr_dev = desc_dev = bw_dev = None
            try:
                hdr_dev, desc_dev, bw_dev = pre.bucket_local_experts(
                    ids_dev, w_dev, pack_stub, T=T, k=k, max_buckets=max_buckets, padded_rows=t_pad
                )
                ttnn.synchronize_device(dev)

                got_hdr = ttnn.to_torch(hdr_dev).reshape(-1).contiguous().numpy().view(np.uint32)
                n_b = int(ref_hdr[0])
                np.testing.assert_array_equal(got_hdr, ref_hdr, err_msg=f"T={T} hdr mismatch")

                got_desc = ttnn.to_torch(desc_dev).reshape(max_buckets, 64).contiguous().numpy().astype(np.uint16)[:n_b]
                got_bw = (
                    ttnn.to_torch(bw_dev)
                    .reshape(max_buckets, 32)
                    .contiguous()
                    .view(torch.int16)
                    .numpy()
                    .view(np.uint16)[:n_b]
                )
                np.testing.assert_array_equal(got_desc, ref_desc, err_msg=f"T={T} desc mismatch")
                np.testing.assert_array_equal(got_bw, ref_bw, err_msg=f"T={T} bw mismatch")
                print(
                    f"[PASS] bucket_local_experts T={T} (t_pad={t_pad}, cap={max_buckets}): "
                    f"{n_b} buckets, word-for-word identical to NumPy",
                    flush=True,
                )
            finally:
                for t in (bw_dev, desc_dev, hdr_dev, w_dev, ids_dev):
                    if t is not None:
                        ttnn.deallocate(t)
    finally:
        ttnn.deallocate(gu_meta_dev)


def build_small_random_moe_layer(dev, *, H: int = 512, I: int = 512, E: int = 16, seed: int = 707) -> dict:
    """Pack a small single-chip mixed S2_K / S3_K SwiGLU MoE layer from seeded random weights."""
    banks = int(dev.dram_grid_size().x * dev.dram_grid_size().y)
    gen = torch.Generator().manual_seed(seed)
    experts_gu = []
    experts_dn = []
    for e in range(E):
        codec = CODEC_S2K if (e % 2 == 0) else CODEC_S3K
        w_gu = torch.randn((2 * I, H), generator=gen, dtype=torch.float32) * (1.0 / np.sqrt(H))
        w_dn = torch.randn((H, I), generator=gen, dtype=torch.float32) * (1.0 / np.sqrt(I))
        q_gu, s_gu = fwht128_and_quantize_strata(w_gu, codec)
        q_dn, s_dn = fwht128_and_quantize_strata(w_dn, codec)
        experts_gu.append({"codec": codec, "q": q_gu, "scales": s_gu})
        experts_dn.append({"codec": codec, "q": q_dn, "scales": s_dn})

    packed = tp4i.build_tp4i_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I,
        chips=1,
        banks=banks,
        dn_cpb=2,
        act_mode="swiglu",
        workers=1,
    )
    return tp4i.upload_packed_layer(dev, packed, dn_cpb_override=2, prefill=(4, (512, 2048)))


def run_moe_piece_invariance_test(dev, *, seed: int = 909) -> int:
    """Compare one 2,048-token piece against four 512-token pieces on a small random MoE layer."""
    import ttnn

    from tt_strata.kernels import strata_moe as sm
    from tt_strata.kernels import strata_moe_prefill as pre

    H, I, E, k = 512, 512, 16, 4
    T_total = 2048
    piece = 512

    pack = build_small_random_moe_layer(dev, H=H, I=I, E=E, seed=seed)
    h128 = sm.fwht128_matrix(dev)
    gen = torch.Generator().manual_seed(seed + 1)
    x_host = (torch.randn((T_total, H), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    ids_u16, w_u16 = make_random_routes(seed + 2, T=T_total, t_pad=T_total, E=E, k=k)
    w_host = torch.from_numpy(w_u16.view(np.int16).copy()).view(torch.bfloat16)

    def _run_piece(x_slice: torch.Tensor, ids_slice: np.ndarray, w_slice: torch.Tensor) -> np.ndarray:
        t_rows = int(x_slice.shape[0])
        x_dev = ttnn.from_torch(
            x_slice.reshape(1, 1, t_rows, H).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ids_dev = ttnn.from_torch(
            torch.from_numpy(ids_slice.astype(np.int32).reshape(1, 1, t_rows, 32)),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        w_dev = ttnn.from_torch(
            w_slice.reshape(1, 1, t_rows, 32).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        y_dev = None
        try:
            y_dev = pre.moe_prefill_mckp_ep(
                x_dev,
                pack,
                ids_dev,
                w_dev,
                T=t_rows,
                k=k,
                h128=h128,
                gu_exp_cpb=3,
                swiglu_limit=10.0,
                reduce=False,
            )
            ttnn.synchronize_device(dev)
            return (
                ttnn.to_torch(y_dev)
                .reshape(t_rows, H)
                .contiguous()
                .view(torch.int16)
                .numpy()
                .view(np.uint16)
                .copy()
            )
        finally:
            for t in (y_dev, w_dev, ids_dev, x_dev):
                if t is not None:
                    ttnn.deallocate(t)

    prev_scatter = os.environ.get("STRATA_MATMUL_SCATTER")
    try:
        # Run 2,048 with STRATA_MATMUL_SCATTER unset/0 to also verify automatic switch to scatter_mm.
        os.environ["STRATA_MATMUL_SCATTER"] = "0"
        out_2048 = _run_piece(x_host, ids_u16, w_host)
        parts_512 = [
            _run_piece(x_host[s : s + piece], ids_u16[s : s + piece], w_host[s : s + piece])
            for s in range(0, T_total, piece)
        ]
        out_4x512 = np.concatenate(parts_512, axis=0)
    finally:
        if prev_scatter is None:
            os.environ.pop("STRATA_MATMUL_SCATTER", None)
        else:
            os.environ["STRATA_MATMUL_SCATTER"] = prev_scatter
        ttnn.deallocate(h128)
        for key in ("gu", "gu_meta", "dn", "dn_meta"):
            ttnn.deallocate(pack[key])

    assert out_2048.shape == out_4x512.shape == (T_total, H)
    assert not np.any(bf16_is_nonfinite(out_2048)), "2048-piece output contains non-finite values"
    assert not np.any(bf16_is_nonfinite(out_4x512)), "4x512-piece output contains non-finite values"

    ulp = np.abs(bf16_to_ordered_i32(out_2048) - bf16_to_ordered_i32(out_4x512))
    max_ulp = int(ulp.max())
    n_diff = int(np.count_nonzero(out_2048 != out_4x512))
    print(
        f"[PASS] MoE 1x2048 vs 4x512 (H={H}, I={I}, E={E}, k={k}): "
        f"max_ulp={max_ulp}, differing_elements={n_diff}/{out_2048.size}",
        flush=True,
    )
    assert max_ulp <= 1, f"1x2048 vs 4x512 differed by {max_ulp} ULPs (> 1 ULP)"
    return max_ulp


def run_host_self_check() -> None:
    """Host-only check of NumPy bucketer reference and scratch layout without ttnn."""
    is_local = (np.arange(288) % 4) == 0
    for seed, T, t_pad in [(201, 512, 512), (202, 1024, 1024), (203, 2048, 2048), (204, 1500, 2048)]:
        cap = mckp_bucket_capacity(72, 8, t_pad)
        lay = bkl.bucket_scratch_layout(t_pad, cap, 288)
        assert lay["alloc_bytes"] <= bkl.MAX_BUCKET_CB_BYTES
        ids_u16, w_u16 = make_random_routes(seed, T=T, t_pad=t_pad, E=288, k=8)
        hdr, desc, bw = numpy_bucket_reference(ids_u16, w_u16, is_local, T=T, k=8, max_buckets=cap)
        assert int(hdr[0]) == int(hdr[2]) <= cap
        assert int(hdr[1]) == T
        assert desc.shape == (int(hdr[0]), 64)
        assert bw.shape == (int(hdr[0]), 32)
    print("Host-only bucketer reference self-check passed.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-only", action="store_true", help="Run host-only reference check without ttnn.")
    args = parser.parse_args()

    if args.host_only:
        run_host_self_check()
        return 0

    import ttnn

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    dev.enable_program_cache()
    try:
        run_bucket_tests(dev)
        run_moe_piece_invariance_test(dev)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
