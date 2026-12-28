# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device parity, trace-replay, and fault-injection tests for STRATA_DN_EXPERT_SPLIT."""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Sequence

import numpy as np
import pytest
import torch

from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_S15,
    CODEC_S2K,
    CODEC_S3K,
    CODEC_S15_5TRIT,
    quantize_to_strata_codes,
)

# Max BF16 ULP tolerance for well-conditioned random inputs:
# expert split only changes FP32 addition order (and per-worker cb_one @ cb_ds
# reduction before final FP32 addition); normal elements differ by 0..2 ULP.
MAX_BF16_ULP = 4
MAX_REL_L2 = 2e-2


def bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Largest distance in BF16 units in the last place (ULP) between two tensors."""
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    assert torch.isfinite(af).all(), "Non-finite value in reference output"
    assert torch.isfinite(bf).all(), "Non-finite value in split output"
    au = af.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    bu = bf.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    ao = torch.where((au & 0x8000) != 0, 0x8000 - au, au)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - bu, bu)
    return int((ao - bo).abs().max().item())


def compare_outputs(
    ref: torch.Tensor,
    got: torch.Tensor,
    *,
    label: str,
    max_ulp: int = MAX_BF16_ULP,
    max_rel_l2: float = MAX_REL_L2,
) -> tuple[int, float, float]:
    """Compare BF16 outputs, report max ULP / max abs / rel L2, and assert parity."""
    rf = ref.float().reshape(-1)
    gf = got.float().reshape(-1)
    assert rf.shape == gf.shape, f"{label}: shape mismatch {rf.shape} vs {gf.shape}"
    ulp = bf16_ulp_diff(rf, gf)
    max_abs = float((rf - gf).abs().max().item())
    denom = float(rf.norm().item())
    rel_l2 = float((rf - gf).norm().item()) / max(denom, 1e-12)
    # Report ULP on non-tiny elements (>= 1% of RMS) as well, since near-zero
    # cancellation amplifies tiny FP32 rounding differences in relative ULP terms.
    rms = float(rf.pow(2).mean().sqrt().item())
    sig_mask = rf.abs() >= max(0.01 * rms, 1e-4)
    sig_ulp = bf16_ulp_diff(rf[sig_mask], gf[sig_mask]) if bool(sig_mask.any()) else ulp
    print(
        f"[dn_split] {label}: max_ulp={ulp} sig_ulp={sig_ulp} max_abs={max_abs:.6f} rel_l2={rel_l2:.6f}",
        flush=True,
    )
    assert sig_ulp <= max_ulp and rel_l2 <= max_rel_l2, (
        f"{label}: parity failed (max_ulp={ulp}, sig_ulp={sig_ulp} > {max_ulp}, "
        f"max_abs={max_abs:.6f}, rel_l2={rel_l2:.6f} > {max_rel_l2})"
    )
    return ulp, max_abs, rel_l2


def exact_down(experts: Sequence[dict], route: Sequence[int], h_host: torch.Tensor) -> torch.Tensor:
    """The routed sum in FP64, from the codes and scales the pack was made of."""
    h = h_host.reshape(-1, experts[0]["q"].shape[1]).double()
    out = 0
    for slot, e in enumerate(route):
        codec = experts[e]["codec"]
        q, scales = experts[e]["q"].double(), experts[e]["scales"].double()
        if codec != CODEC_S15:  # S1.5 stores -1, 0 and 1
            # These codecs store 0..levels and half the scale: value = (2 * code - levels) * scale.
            q = 2.0 * q - {CODEC_S2K: 3.0, CODEC_S3K: 7.0}[codec]
        out = out + (q * scales.repeat_interleave(q.shape[1] // scales.shape[1], 1)) @ h[slot]
    return out


def compare_with_exact(exact: torch.Tensor, ref: torch.Tensor, got: torch.Tensor, *, label: str) -> None:
    """The split may round at other places than the stock kernel, but not worse."""
    exact = exact.reshape(-1)
    old, new = (float((t.double().reshape(-1) - exact).norm() / exact.norm()) for t in (ref, got))
    print(f"[dn_split] {label}: error against FP64 old={old:.6f} new={new:.6f} ulp={bf16_ulp_diff(ref, got)}", flush=True)
    assert old < 0.02, f"{label}: the FP64 reference doesn't describe this pack ({old})"
    assert new <= 1.05 * old, f"{label}: split error {new} against {old}"


@contextmanager
def _env_vars(**updates: str | None):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_experts(
    E: int,
    H: int,
    I: int,
    codecs: Sequence[int],
    *,
    act_mode: str,
    seed: int,
) -> tuple[list[dict], list[dict], torch.Tensor]:
    assert len(codecs) == E
    gen = torch.Generator(device="cpu").manual_seed(seed)
    gu_rows = I if act_mode == "clamped_relu2" else 2 * I
    experts_gu: list[dict] = []
    experts_dn: list[dict] = []
    for e, codec in enumerate(codecs):
        # Keep weights moderate and well-conditioned so BF16 outputs stay in normal range.
        w_gu = torch.randn((gu_rows, H), generator=gen, dtype=torch.float32) * (1.0 / (H ** 0.5))
        w_dn = torch.randn((H, I), generator=gen, dtype=torch.float32) * (1.0 / (I ** 0.5))
        if codec == CODEC_BFP4_R:
            experts_gu.append({"codec": codec, "w": w_gu})
            experts_dn.append({"codec": codec, "w": w_dn})
        else:
            q_gu, s_gu = quantize_to_strata_codes(w_gu, codec)
            q_dn, s_dn = quantize_to_strata_codes(w_dn, codec)
            experts_gu.append({"codec": codec, "q": q_gu, "scales": s_gu})
            experts_dn.append({"codec": codec, "q": q_dn, "scales": s_dn})
    inv_sxd = torch.ones((E, I), dtype=torch.bfloat16)
    return experts_gu, experts_dn, inv_sxd


def _codec_list(kind: str, E: int) -> list[int]:
    if kind == "all_s2":
        return [CODEC_S2K] * E
    if kind == "all_s3":
        return [CODEC_S3K] * E
    if kind == "mixed":
        # The mix of the released packs, with different codecs in the first and the last bank entry.
        cycle = (CODEC_S2K, CODEC_S3K, CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S2K, CODEC_S3K)
        return [cycle[e % len(cycle)] for e in range(E)]
    raise ValueError(f"Unknown codec kind: {kind!r}")


def _ids_tensor_host(ids_list: Sequence[int]) -> torch.Tensor:
    arr = np.full((1, 1, 1, 32), 0xFFFF, dtype=np.uint16)
    for i, e in enumerate(ids_list):
        arr[0, 0, 0, i] = np.uint16(e)
    return torch.from_numpy(arr)


def _h_rot_host(k: int, I: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((1, 1, 1, k * I), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()


def _route_sets(E: int, k: int) -> list[list[int]]:
    """Build 4 expert-ID selections covering first (0) and last (E - 1) experts and changing mixes."""
    assert E >= k and E >= 16
    s0 = [0, E - 1, *range(1, k - 1)]
    s1 = [E - 1, 0, *((2 + 3 * i) % (E - 2) + 1 for i in range(k - 2))]
    s2 = [((E - 1) - i) % E for i in range(k)]
    s3 = [((i * 5 + 3) % E) for i in range(k)]
    # Ensure distinct expert slots in every set.
    out = []
    for raw in (s0, s1, s2, s3):
        seen = []
        for e in raw:
            if e not in seen:
                seen.append(e)
        nxt = 0
        while len(seen) < k:
            if nxt not in seen:
                seen.append(nxt)
            nxt += 1
        out.append(seen[:k])
    return out


# ---------------------------------------------------------------------------
# Host-only unit checks (no ttnn required)
# ---------------------------------------------------------------------------

def test_bf16_ulp_helper_and_fault_detection():
    x = torch.tensor([0.0, 1.0, -2.5, 0.125], dtype=torch.bfloat16)
    neg_zero = torch.tensor([-0.0, 1.0, -2.5, 0.125], dtype=torch.bfloat16)
    assert bf16_ulp_diff(x, neg_zero) == 0

    one_ulp = torch.tensor([0.0, 1.0 + 2.0 ** -7, -2.5, 0.125], dtype=torch.bfloat16)
    assert bf16_ulp_diff(x, one_ulp) == 1

    # Simulated double-added partial must fail compare_outputs.
    part0 = torch.tensor([1.25, -0.75, 0.5, -1.5], dtype=torch.bfloat16)
    part1 = torch.tensor([-0.25, 1.5, -0.125, 0.75], dtype=torch.bfloat16)
    expected = (part0.float() + part1.float()).to(torch.bfloat16)
    faulty = (part0.float() + part1.float() + part1.float()).to(torch.bfloat16)
    with pytest.raises(AssertionError, match="parity failed"):
        compare_outputs(expected, faulty, label="host_simulated_double_partial")


def test_trit_overlay_and_mckp_dispatch_anchors():
    """Host-only check that v2/trit_dn.cpp splice anchors and mckp_dispatch define insertion still match."""
    from tt_strata.kernels import mckp_dispatch
    from tt_strata.kernels.v2 import trit

    dn_overlay = trit._overlay("dn")
    assert "strata_trit::decode_column" in dn_overlay
    assert "#define STRATA_DN_SPLIT 1" not in dn_overlay

    sample = "#define STRATA_DN_COMPUTE 1\n#define STRATA_DN_SPLIT 1\nvoid kernel_main() {}\n"
    rewritten = mckp_dispatch.compute_source(sample, mckp_dispatch.FAST_PAIRED)
    assert rewritten.startswith(
        "#define STRATA_DN_COMPUTE 1\n#define STRATA_MCKP_FAST 1\n#define STRATA_DN_SPLIT 1\n"
    )


# ---------------------------------------------------------------------------
# Device tests (Blackhole, 1 chip)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bh_device():
    ttnn = pytest.importorskip("ttnn")
    try:
        dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    except Exception as exc:
        pytest.skip(f"Blackhole device unavailable: {exc}")
    dev.enable_program_cache()
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


SHAPES = (
    pytest.param("nemochonk", 1536, 1792, 16, 10, 6, "clamped_relu2", "nemochonk_flash", id="nemochonk"),
    pytest.param("glm", 4096, 512, 16, 8, 10, "swiglu", "glm53", id="glm"),
)


def _run_down_eager(ttnn, sm, P: dict, h_host: torch.Tensor, ids_host: torch.Tensor, k: int, dev) -> torch.Tensor:
    h_dev = ttnn.from_torch(
        h_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ids_dev = ttnn.from_torch(
        ids_host, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    try:
        y_dev = sm.down(h_dev, P, ids_dev, k, memory_config=ttnn.L1_MEMORY_CONFIG)
        try:
            ttnn.synchronize_device(dev, cq_id=0)
            return ttnn.to_torch(y_dev).reshape(-1)[: P["H"]].to(torch.bfloat16).clone()
        finally:
            ttnn.deallocate(y_dev)
    finally:
        ttnn.deallocate(h_dev)
        ttnn.deallocate(ids_dev)


def _run_down_trace(
    ttnn,
    sm,
    P: dict,
    h_steps: Sequence[torch.Tensor],
    ids_steps: Sequence[torch.Tensor],
    k: int,
    dev,
) -> list[torch.Tensor]:
    """Capture one trace of sm.down and replay it across changing expert IDs and inputs."""
    # L1 as in moe_layer: the kernels read 32-byte rows to shifted places, which DRAM's 64-byte alignment doesn't allow.
    h_dev = ttnn.from_torch(
        h_steps[0], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ids_dev = ttnn.from_torch(
        ids_steps[0], dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tid = None
    y_traced = None
    try:
        # Warm program cache before trace capture.
        y_warm = sm.down(h_dev, P, ids_dev, k, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev, cq_id=0)
        ttnn.deallocate(y_warm)

        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        try:
            y_traced = sm.down(h_dev, P, ids_dev, k, memory_config=ttnn.L1_MEMORY_CONFIG)
        finally:
            ttnn.end_trace_capture(dev, tid, cq_id=0)

        results: list[torch.Tensor] = []
        for h_host, ids_host in zip(h_steps, ids_steps):
            h_src = ttnn.from_torch(h_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ids_src = ttnn.from_torch(ids_host, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(h_src, h_dev, cq_id=0)
            ttnn.copy_host_to_device_tensor(ids_src, ids_dev, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev, cq_id=0)
            results.append(ttnn.to_torch(y_traced).reshape(-1)[: P["H"]].to(torch.bfloat16).clone())
        return results
    finally:
        if tid is not None:
            ttnn.synchronize_device(dev, cq_id=0)
            ttnn.release_trace(dev, tid)
        if y_traced is not None:
            ttnn.deallocate(y_traced)
        ttnn.deallocate(h_dev)
        ttnn.deallocate(ids_dev)


def _dealloc_pack(ttnn, P: dict) -> None:
    for key in ("gu", "gu_meta", "dn", "dn_meta", "inv_sxd"):
        t = P.get(key)
        if t is not None:
            ttnn.deallocate(t)


def test_stock_default_leaves_kernel_text_unchanged(bh_device):
    """STRATA_DN_EXPERT_SPLIT=0 must emit the stock kernel source with no split define."""
    from tt_strata.kernels import strata_moe as sm

    with _env_vars(STRATA_DN_EXPERT_SPLIT="0"):
        assert not sm._dn_expert_split_enabled()
        for role in ("STRATA_DN_READER", "STRATA_DN_WRITER", "STRATA_DN_COMPUTE"):
            src = sm._source("strata_moe_dn.cpp", role)
            assert "#define STRATA_DN_SPLIT 1" not in src
            assert sm._prepend_defines(src, ()) == src


def test_split_plans_for_nemochonk_and_glm(bh_device):
    """Verify worker counts, longest-worker tile counts, and L1 headroom on both shapes."""
    from tt_strata.kernels import strata_moe as sm

    g = bh_device.compute_with_storage_grid_size()
    grid_cores = int(g.x * g.y)
    assert grid_cores >= 104

    nc_plan = sm._plan_dn_expert_split(1536, 1792, 8, 6, 10, grid_cores, gt=2)
    assert nc_plan is not None
    assert nc_plan["total_workers"] == 96
    assert nc_plan["split_max_col_exp"] == 5
    assert nc_plan["max_splits"] == 2
    assert nc_plan["l1_bytes_mode3"] <= sm._BH_L1_BYTES - sm._DN_MIN_FREE_L1

    glm_plan = sm._plan_dn_expert_split(4096, 512, 8, 10, 8, grid_cores, gt=2)
    assert glm_plan is not None
    assert glm_plan["total_workers"] == 104
    assert glm_plan["split_max_col_exp"] == 10
    assert glm_plan["max_splits"] == 4
    assert glm_plan["l1_bytes_mode1"] <= sm._BH_L1_BYTES - sm._DN_MIN_FREE_L1

    # DST register cap: never emit split_cnt > _DN_MAX_SPLITS (8 FP32 full-sync DST tiles).
    small_plan = sm._plan_dn_expert_split(256, 512, 8, 1, 12, grid_cores, gt=2)
    assert small_plan is None or small_plan["max_splits"] <= sm._DN_MAX_SPLITS

    # Uneven banks (84 cols = 4*11 + 4*10): one column per worker is enough here, so there may be nothing to split.
    uneven_plan = sm._plan_dn_expert_split(2688, 512, 8, 10, 8, grid_cores, gt=2)
    if uneven_plan is not None:
        assert uneven_plan["split_max_col_exp"] < uneven_plan["stock_max_col_exp"]
        assert uneven_plan["max_splits"] <= sm._DN_MAX_SPLITS


@pytest.mark.parametrize("shape_name,H,I,E,k,dn_cpb,act_mode,runner", SHAPES)
@pytest.mark.parametrize("codec_kind", ("all_s2", "all_s3", "mixed"))
@pytest.mark.parametrize("fast_mckp", (False, True), ids=("mode0", "fast_mckp"))
def test_down_expert_split_parity_and_trace(
    bh_device, shape_name, H, I, E, k, dn_cpb, act_mode, runner, codec_kind, fast_mckp
):
    import ttnn
    from tt_strata.kernels import mckp_dispatch, strata_moe as sm

    codecs = _codec_list(codec_kind, E)
    experts_gu, experts_dn, inv_sxd = _make_experts(
        E, H, I, codecs, act_mode=act_mode, seed=100 + H + I + len(codec_kind)
    )
    with _env_vars(STRATA_DN_CPB=None):
        P = sm.pack_layer(
            bh_device, experts_gu, experts_dn, inv_sxd, H=H, I=I, dn_cpb=dn_cpb, act_mode=act_mode
        )
    P["routed_codecs"] = frozenset(codecs)
    if fast_mckp:
        with _env_vars(STRATA_FAST_MCKP_DEQUANT="1"):
            P["fast_mckp_selector"] = mckp_dispatch.ModeSelector(runner, "tp4_i", 4)

    routes = _route_sets(E, k)
    h_steps = [_h_rot_host(k, I, seed=500 + idx) for idx in range(len(routes))]
    ids_steps = [_ids_tensor_host(r) for r in routes]

    try:
        refs = []
        with _env_vars(STRATA_DN_EXPERT_SPLIT="0"):
            for h_host, ids_host in zip(h_steps, ids_steps):
                refs.append(_run_down_eager(ttnn, sm, P, h_host, ids_host, k, bh_device))

        with _env_vars(STRATA_DN_EXPERT_SPLIT="1"):
            # Eager check on step 0 (includes first expert 0 and last expert E - 1).
            got0 = _run_down_eager(ttnn, sm, P, h_steps[0], ids_steps[0], k, bh_device)
            label = f"{shape_name}_{codec_kind}_{'fast' if fast_mckp else 'm0'}"
            compare_with_exact(exact_down(experts_dn, routes[0], h_steps[0]), refs[0], got0, label=f"{label}_eager")
            # Trace replay across all 4 changing expert-ID sets.
            replayed = _run_down_trace(ttnn, sm, P, h_steps, ids_steps, k, bh_device)
            for i, (ref, got) in enumerate(zip(refs, replayed)):
                compare_with_exact(exact_down(experts_dn, routes[i], h_steps[i]), ref, got, label=f"{label}_trace{i}")
    finally:
        _dealloc_pack(ttnn, P)


@pytest.mark.parametrize("shape_name,H,I,E,k,dn_cpb,act_mode,runner", SHAPES)
def test_injected_double_partial_fault_caught(
    bh_device, monkeypatch, shape_name, H, I, E, k, dn_cpb, act_mode, runner
):
    """Inject a doubled peer partial and assert that parity verification rejects it."""
    import ttnn
    from tt_strata.kernels import strata_moe as sm

    codecs = _codec_list("mixed", E)
    experts_gu, experts_dn, inv_sxd = _make_experts(E, H, I, codecs, act_mode=act_mode, seed=777 + H)
    with _env_vars(STRATA_DN_CPB=None):
        P = sm.pack_layer(
            bh_device, experts_gu, experts_dn, inv_sxd, H=H, I=I, dn_cpb=dn_cpb, act_mode=act_mode
        )
    P["routed_codecs"] = frozenset(codecs)
    h_host = _h_rot_host(k, I, seed=901)
    ids_host = _ids_tensor_host(_route_sets(E, k)[0])

    try:
        with _env_vars(STRATA_DN_EXPERT_SPLIT="0"):
            ref = _run_down_eager(ttnn, sm, P, h_host, ids_host, k, bh_device)

        # Add the first partial twice, in the kernel text only.
        source, right = sm._source, "                add_binary_tile(0, 1u + p, 0);\n"

        def faulty_source(name, role):
            text = source(name, role)
            if role == "STRATA_DN_COMPUTE":
                assert text.count(right) == 1
                text = text.replace(right, right + "                if (p == 0u) { add_binary_tile(0, 1u + p, 0); }\n")
            return text

        with _env_vars(STRATA_DN_EXPERT_SPLIT="1"), monkeypatch.context() as m:
            m.setattr(sm, "_source", faulty_source)
            sm._PROGRAMS.clear()
            faulty = _run_down_eager(ttnn, sm, P, h_host, ids_host, k, bh_device)
        sm._PROGRAMS.clear()

        fault_ulp = bf16_ulp_diff(ref, faulty)
        print(f"[dn_split] {shape_name} injected double-partial fault: max_ulp={fault_ulp}", flush=True)
        with pytest.raises(AssertionError, match="split error"):
            compare_with_exact(exact_down(experts_dn, _route_sets(E, k)[0], h_host), ref, faulty, label=f"{shape_name}_fault_double_partial")
    finally:
        _dealloc_pack(ttnn, P)


@pytest.mark.parametrize("shape_name,H,I,E,k,dn_cpb,act_mode,runner", SHAPES)
def test_down_expert_split_sparse_skip_s15_and_bfp4_only(
    bh_device, shape_name, H, I, E, k, dn_cpb, act_mode, runner
):
    """Cover CODEC_SKIP empty worker shares, all-BFP4_R (has_bfp4 && !has_strata), and CODEC_S15 reslice."""
    import ttnn
    from tt_strata.kernels import strata_moe as sm

    for tag, codecs in (
        ("mckp", _codec_list("mixed", E)),
        ("all_bfp4", [CODEC_BFP4_R] * E),
        ("s15_mix", [CODEC_S15 if e % 2 == 0 else CODEC_S2K for e in range(E)]),
    ):
        experts_gu, experts_dn, inv_sxd = _make_experts(
            E, H, I, codecs, act_mode=act_mode, seed=1200 + H + len(tag)
        )
        with _env_vars(STRATA_DN_CPB=None):
            P = sm.pack_layer(
                bh_device, experts_gu, experts_dn, inv_sxd, H=H, I=I, dn_cpb=dn_cpb, act_mode=act_mode
            )
        P["routed_codecs"] = frozenset(codecs)
        sparse_routes = [
            [],  # all workers empty (n_active == 0 everywhere)
            [0],  # 1 active expert: reducer active, all peers empty
            [0, E - 1],  # 2 active experts: 2 peers empty on GLM (split_cnt == 4)
            _route_sets(E, k)[0],  # full k active experts
        ]
        h_host = _h_rot_host(k, I, seed=1300 + H)
        try:
            for r_idx, route in enumerate(sparse_routes):
                ids_host = _ids_tensor_host(route)
                with _env_vars(STRATA_DN_EXPERT_SPLIT="0"):
                    ref = _run_down_eager(ttnn, sm, P, h_host, ids_host, k, bh_device)
                with _env_vars(STRATA_DN_EXPERT_SPLIT="1"):
                    got = _run_down_eager(ttnn, sm, P, h_host, ids_host, k, bh_device)
                label = f"{shape_name}_{tag}_sparse{r_idx}"
                if route and "q" in experts_dn[0]:
                    compare_with_exact(exact_down(experts_dn, route, h_host), ref, got, label=label)
                else:
                    compare_outputs(ref, got, label=label)
        finally:
            _dealloc_pack(ttnn, P)
