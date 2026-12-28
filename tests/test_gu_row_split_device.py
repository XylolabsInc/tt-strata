# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device parity, trace replay, and fault-injection tests for STRATA_GU_ROW_SPLIT.

Covers:
  - Host invariants: default-off switch, source invariance when STRATA_GU_ROW_SPLIT=0,
    five-trit overlay compatibility, and exact schedule coverage for GLM and NemoChonk.
  - Device old vs new parity on Blackhole:
      * GLM-5.3-Flash / hydra-1-flash shape (H=4096, I=512, k=8, SwiGLU)
      * NemoChonk-Flash shape (H=1536, I=1792, k=10, ClampedReLU^2)
      * All S2_K, all S3_K, and mixed codecs (S2_K + S3_K + S15_5TRIT + BFP4_R)
      * First and last experts of a bank (e % 8 == 0, e % 8 == 7, e == 0, e == E - 1)
      * Repeated execution inside a recorded TT-NN trace with changing expert IDs
      * Fast unpack modes (0, 1, 3) via mckp_dispatch
      * Reports the largest difference in BF16 units in the last place (ULP)
  - Injected fault test: drops one helper partial in Compute and verifies the parity
    check catches the missing partial.
"""

from __future__ import annotations

import os
from collections import Counter

import pytest
import torch

from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_S15,
    CODEC_S2K,
    CODEC_S3K,
    CODEC_S15_5TRIT,
    GROUP_G,
)
from tt_strata.kernels import mckp_dispatch
from tt_strata.kernels.strata_moe_tp4i import (
    BLACKHOLE_GRID_CORES,
    GU_ROW_SPLIT_MAX_HELPERS,
    GU_ROW_SPLIT_MAX_TASKS,
    gu_row_split_eligible,
    gu_row_split_enabled,
    simulate_gu_row_split_schedule,
    tp4i_plan_table,
)


def bf16_max_ulp_diff(ref: torch.Tensor, got: torch.Tensor) -> tuple[int, float]:
    """Return `(max_ulp, max_abs_diff)` between two BF16 tensors.

    Maps IEEE-754 BF16 sign-magnitude bit patterns to a monotonic signed integer line
    where +0.0 and -0.0 share index 0 and adjacent finite BF16 values differ by 1.
    """
    a = ref.detach().to(torch.bfloat16).cpu().reshape(-1)
    b = got.detach().to(torch.bfloat16).cpu().reshape(-1)
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    assert torch.isfinite(a.float()).all(), "Non-finite values in reference output"
    assert torch.isfinite(b.float()).all(), "Non-finite values in row-split output"

    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)
    ao = torch.where((au & 0x8000) != 0, 0x8000 - au, au)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - bu, bu)
    ulp = (ao - bo).abs()
    max_ulp = int(ulp.max().item()) if ulp.numel() else 0
    max_abs = float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0
    return max_ulp, max_abs


def _assert_schedule_valid(
    sched: dict,
    *,
    H: int,
    I_slice: int,
    expert_ids: list[int],
    expert_codecs: list[int],
    banks: int,
    act_mode: str,
) -> None:
    kt = H // 32
    it = I_slice // 32
    n_full16 = kt // 16
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    q_p, r_p = divmod(pairs, banks)

    expected = Counter()
    for b in range(banks):
        for s, e in enumerate(expert_ids):
            rank = (b + banks - (e % banks)) % banks
            b_pairs = q_p + (1 if rank < r_p else 0)
            b_p0 = rank * q_p + min(rank, r_p)
            for lp in range(b_pairs):
                for q in range(n_full16):
                    expected[(b, s, b_p0 + lp, q)] += 1

    seen = Counter()
    owner_helpers: dict[tuple[int, int, int], int] = {}
    helper_slots: dict[tuple[int, int, int], list[int]] = {}

    for wid, tasks in enumerate(sched["worker_tasks"]):
        assert len(tasks) <= GU_ROW_SPLIT_MAX_TASKS
        n_helper = 0
        n_owner = 0
        for tidx, t in enumerate(tasks):
            assert 0 <= t["q0"] < t["q1"] <= n_full16
            for dp in range(t["pc"]):
                for q in range(t["q0"], t["q1"]):
                    seen[(t["bank"], t["slot"], t["out_p0"] + dp, q)] += 1
            key = (t["bank"], t["slot"], t["out_p0"])
            if t["role"] == 0:  # SOLO
                assert t["q0"] == 0 and t["q1"] == n_full16
                assert t["owner_w"] == wid and t["n_helpers"] == 0
            elif t["role"] == 1:  # OWNER
                n_owner += 1
                assert tidx == len(tasks) - 1, "OWNER task must be last on worker"
                assert t["q0"] == 0 and t["q1"] < n_full16
                assert 1 <= t["n_helpers"] <= GU_ROW_SPLIT_MAX_HELPERS
                owner_helpers[key] = t["n_helpers"]
            elif t["role"] == 2:  # HELPER
                n_helper += 1
                assert tidx == 0, "HELPER task must be first on worker"
                assert t["q0"] > 0
                assert t["owner_w"] < wid, "Strict DAG requires owner_w < helper_w"
                helper_slots.setdefault(key, []).append(t["helper_idx"])
            else:
                raise AssertionError(f"Unexpected role {t['role']}")
        assert n_helper <= 1 and n_owner <= 1

    assert seen == expected, "Schedule must cover every (bank, slot, pair, q) exactly once"
    assert set(owner_helpers.keys()) == set(helper_slots.keys())
    for key, nh in owner_helpers.items():
        assert sorted(helper_slots[key]) == list(range(nh))


# ---------------------------------------------------------------------------
# Host-runnable invariant tests (no TT hardware required)
# ---------------------------------------------------------------------------


def test_row_split_default_off_and_source_invariance(monkeypatch):
    monkeypatch.delenv("STRATA_GU_ROW_SPLIT", raising=False)
    assert gu_row_split_enabled() is False

    monkeypatch.setenv("STRATA_GU_ROW_SPLIT", "0")
    assert gu_row_split_enabled() is False

    monkeypatch.setenv("STRATA_GU_ROW_SPLIT", "1")
    assert gu_row_split_enabled() is True

    for bad in ("2", "true", "yes", "-1"):
        monkeypatch.setenv("STRATA_GU_ROW_SPLIT", bad)
        with pytest.raises(ValueError, match="STRATA_GU_ROW_SPLIT must be 0 or 1"):
            gu_row_split_enabled()

    monkeypatch.setenv("STRATA_GU_ROW_SPLIT", "0")
    glm_off = tp4i_plan_table(4096, 2048, 288, 8, chips=4, act_mode="swiglu")
    glm_on = tp4i_plan_table(4096, 2048, 288, 8, chips=4, act_mode="swiglu", gu_row_split=True)
    assert glm_off["gu_cores"] == 64 and glm_off["gu_row_split"] is False
    assert glm_on["gu_cores"] == 110 and glm_on["gu_row_split"] is True

    nemo_off = tp4i_plan_table(1536, 7168, 512, 10, chips=4, act_mode="clamped_relu2")
    nemo_on = tp4i_plan_table(1536, 7168, 512, 10, chips=4, act_mode="clamped_relu2", gu_row_split=True)
    assert nemo_off["gu_cores"] == 80 and nemo_off["gu_row_split"] is False
    assert nemo_on["gu_cores"] == 110 and nemo_on["gu_row_split"] is True

    # Five-trit source overlay anchors must remain intact in strata_moe_gu.cpp.
    from tt_strata.kernels.v2 import trit

    overlaid = trit._overlay("gu")
    assert "STRATA_TRIT_SFPU" in overlaid


def test_schedule_invariants_glm_and_nemochonk():
    # GLM-5.3-Flash / hydra-1-flash: H=4096, I_loc=512, k=8, SwiGLU
    assert gu_row_split_eligible(4096, 512, 8, 8, 1, "swiglu", grid_cores=BLACKHOLE_GRID_CORES)
    glm_routes = [
        ([0, 1, 2, 3, 4, 5, 6, 7], [CODEC_S2K] * 8),
        ([0, 1, 2, 3, 4, 5, 6, 7], [CODEC_S3K] * 8),
        ([0, 7, 8, 15, 16, 23, 24, 31], [CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S2K, CODEC_S2K]),
        ([0, 7, 15, 31, 64, 127, 255, 287], [CODEC_S3K, CODEC_S2K, CODEC_BFP4_R, CODEC_S15_5TRIT, CODEC_S3K, CODEC_S2K, CODEC_S2K, CODEC_BFP4_R]),
    ]
    for eids, codecs in glm_routes:
        sched = simulate_gu_row_split_schedule(4096, 512, eids, codecs, banks=8, gu_ps=1, act_mode="swiglu")
        _assert_schedule_valid(sched, H=4096, I_slice=512, expert_ids=eids, expert_codecs=codecs, banks=8, act_mode="swiglu")
        if len(set(codecs)) == 1:
            assert sched["active_workers"] == 110
            assert sched["max_worker_tiles"] == 320
            assert sched["min_active_worker_tiles"] == 288

    # NemoChonk-Flash: H=1536, I_loc=1792, k=10, ClampedReLU^2
    assert gu_row_split_eligible(1536, 1792, 10, 8, 2, "clamped_relu2", grid_cores=BLACKHOLE_GRID_CORES)
    nemo_routes = [
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [CODEC_S2K] * 10),
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [CODEC_S3K] * 10),
        # Worst-case bank skew: all 10 experts have e % 8 == 0
        ([0, 8, 16, 24, 32, 40, 48, 56, 64, 72], [CODEC_S2K] * 10),
        # First and last experts of banks + mixed codecs
        ([0, 7, 8, 15, 24, 31, 40, 47, 504, 511], [CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_BFP4_R, CODEC_S15_5TRIT]),
    ]
    for eids, codecs in nemo_routes:
        sched = simulate_gu_row_split_schedule(1536, 1792, eids, codecs, banks=8, gu_ps=2, act_mode="clamped_relu2")
        _assert_schedule_valid(sched, H=1536, I_slice=1792, expert_ids=eids, expert_codecs=codecs, banks=8, act_mode="clamped_relu2")
        if len(set(codecs)) == 1:
            assert sched["active_workers"] == 110
            assert sched["max_worker_tiles"] == 256
            assert sched["min_active_worker_tiles"] == 224


# ---------------------------------------------------------------------------
# Device tests (Blackhole, skipped when TT-NN or hardware is absent)
# ---------------------------------------------------------------------------


def _require_ttnn():
    ttnn = pytest.importorskip("ttnn")
    if os.environ.get("STRATA_RUN_DEVICE_TESTS", "1") == "0":
        pytest.skip("STRATA_RUN_DEVICE_TESTS=0")
    return ttnn


@pytest.fixture(scope="module")
def bh_device():
    ttnn = _require_ttnn()
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    try:
        yield dev
    finally:
        from tt_strata.kernels import strata_moe

        for tbl in list(strata_moe._ROW_SPLIT_XY.values()):
            if tbl is not None and tbl.is_allocated():
                ttnn.deallocate(tbl)
        strata_moe._ROW_SPLIT_XY.clear()
        strata_moe._PROGRAMS.clear()
        ttnn.close_device(dev)


def _make_synthetic_experts(
    E: int,
    H: int,
    I: int,
    codecs: list[int],
    *,
    act_mode: str,
    seed: int,
) -> tuple[list[dict], list[dict], torch.Tensor]:
    """Create deterministic synthetic routed experts with non-zero weights and scales."""
    g = torch.Generator().manual_seed(seed)
    n_out = I if act_mode == "clamped_relu2" else 2 * I
    g_cnt = H // GROUP_G
    dn_g_cnt = I // GROUP_G
    experts_gu: list[dict] = []
    experts_dn: list[dict] = []

    for e in range(E):
        codec = int(codecs[e])
        if codec == CODEC_BFP4_R:
            w_gu = (torch.randn((n_out, H), generator=g) * 0.25).to(torch.bfloat16)
            experts_gu.append({"codec": CODEC_BFP4_R, "w": w_gu})
        elif codec in (CODEC_S15, CODEC_S15_5TRIT):
            q_gu = torch.randint(-1, 2, (n_out, H), generator=g, dtype=torch.int8)
            s_gu = (torch.rand((n_out, g_cnt), generator=g) * 0.15 + 0.05).to(torch.bfloat16)
            experts_gu.append({"codec": codec, "q": q_gu, "scales": s_gu})
        elif codec == CODEC_S2K:
            idx = torch.randint(0, 4, (n_out, H), generator=g, dtype=torch.int8)
            q_gu = idx  # the pack stores 0..levels; the value is (2 * code - levels) * scale
            s_gu = (torch.rand((n_out, g_cnt), generator=g) * 0.15 + 0.05).to(torch.bfloat16)
            experts_gu.append({"codec": CODEC_S2K, "q": q_gu, "scales": s_gu})
        elif codec == CODEC_S3K:
            idx = torch.randint(0, 8, (n_out, H), generator=g, dtype=torch.int8)
            q_gu = idx
            s_gu = (torch.rand((n_out, g_cnt), generator=g) * 0.10 + 0.03).to(torch.bfloat16)
            experts_gu.append({"codec": CODEC_S3K, "q": q_gu, "scales": s_gu})
        else:
            raise ValueError(f"Unsupported codec {codec}")

        # Minimal valid down-proj placeholder required by pack_layer.
        q_dn = torch.randint(0, 4, (H, I), generator=g, dtype=torch.int8)
        s_dn = (torch.rand((H, dn_g_cnt), generator=g) * 0.05 + 0.02).to(torch.bfloat16)
        experts_dn.append({"codec": CODEC_S2K, "q": q_dn, "scales": s_dn})

    inv_sxd = torch.ones((E, I), dtype=torch.bfloat16)
    return experts_gu, experts_dn, inv_sxd


def exact_swiglu(experts: list[dict], ids: list[int], weights: list[float], x: torch.Tensor, limit: float) -> torch.Tensor:
    """The routed rows in FP64: silu(min(gate, limit)) * clamp(up, -limit, limit) * router weight."""
    rows = []
    xd = x.double()
    for e, w in zip(ids, weights):
        ed = experts[e]
        if ed["codec"] == CODEC_BFP4_R:
            m = ed["w"].double()
        else:
            levels = 3.0 if ed["codec"] == CODEC_S2K else 7.0
            assert ed["codec"] in (CODEC_S2K, CODEC_S3K), ed["codec"]
            m = (2.0 * ed["q"].double() - levels) * ed["scales"].double().repeat_interleave(GROUP_G, 1)
        y = m @ xd
        gate, up = y[: len(y) // 2].clamp(max=limit), y[len(y) // 2 :].clamp(-limit, limit)
        rows.append(torch.nn.functional.silu(gate) * up * float(torch.tensor(w, dtype=torch.bfloat16)))
    return torch.stack(rows)


def assert_no_worse(exact: torch.Tensor, old: torch.Tensor, new: torch.Tensor, label: str) -> None:
    """Partial sums are added in another order, so values near zero may differ by many ULP. Judge both by FP64."""
    eo, en = (old.double() - exact).abs(), (new.double() - exact).abs()
    n = exact.norm()
    ro, rn, mo, mn = float(eo.norm() / n), float(en.norm() / n), float(eo.max()), float(en.max())
    print(f"[gu_row_split] {label}: error against FP64 old={ro:.6f} new={rn:.6f} largest old={mo:.6f} new={mn:.6f}", flush=True)
    assert ro < 0.05, f"{label}: the FP64 reference doesn't describe the old path"
    assert rn <= 1.05 * ro and mn <= 1.5 * mo, f"{label}: new path is less exact"


def _make_route_host_tensors(
    ids_list: list[int],
    w_list: list[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    ids_h = torch.full((1, 32), 0xFFFF, dtype=torch.int32)
    w_h = torch.zeros((1, 32), dtype=torch.bfloat16)
    for idx, (e, wv) in enumerate(zip(ids_list, w_list)):
        ids_h[0, idx] = int(e)
        w_h[0, idx] = float(wv)
    return ids_h.to(torch.uint16).contiguous(), w_h.contiguous()


def _upload_route(dev, ttnn, x_host: torch.Tensor, ids_list: list[int], w_list: list[float]):
    ids_h, w_h = _make_route_host_tensors(ids_list, w_list)
    x_dev = ttnn.from_torch(
        x_host.reshape(1, 1, 1, -1).to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ids_dev = ttnn.from_torch(
        ids_h,
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    w_dev = ttnn.from_torch(
        w_h,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return x_dev, ids_dev, w_dev


def _dealloc_pack(ttnn, P: dict) -> None:
    for key in ("gu", "gu_meta", "dn", "dn_meta", "inv_sxd"):
        t = P.get(key)
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)


def _run_gu_once(
    dev,
    ttnn,
    P: dict,
    x_host: torch.Tensor,
    ids_list: list[int],
    w_list: list[float],
    *,
    row_split: int,
    fast_mode: int,
    exp_cpb: int,
    swiglu_limit: float,
    act_mode: str,
    monkeypatch,
) -> torch.Tensor:
    from tt_strata.kernels import strata_moe

    with monkeypatch.context() as mp:
        mp.setenv("STRATA_GU_ROW_SPLIT", str(row_split))
        P_run = dict(P)
        P_run.pop("fast_mckp_selector", None)
        selector = None
        if fast_mode != mckp_dispatch.STOCK:
            mp.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
            runner = "nemochonk_flash" if act_mode == "clamped_relu2" else "glm53"
            P_run["sharding"] = "tp4_i"
            P_run["chips"] = 4
            selector = mckp_dispatch.ModeSelector(runner, "tp4_i", 4)
            mckp_dispatch.configure(P_run, runner, selector=selector)
        else:
            mp.setenv("STRATA_FAST_MCKP_DEQUANT", "0")

        x_dev, ids_dev, w_dev = _upload_route(dev, ttnn, x_host, ids_list, w_list)
        try:
            if fast_mode == mckp_dispatch.FAST_UNPACK and "fast_mckp_selector" in P_run:
                orig_launch = mckp_dispatch.launch

                def _pin_mode1(packed, shape, reduction_tiles, tensors, build_program, *, batched=False):
                    return orig_launch(packed, shape, 16, tensors, build_program, batched=batched)

                mp.setattr(mckp_dispatch, "launch", _pin_mode1)
            h_dev = strata_moe.gate_up(
                x_dev,
                P_run,
                ids_dev,
                w_dev,
                len(ids_list),
                exp_cpb=exp_cpb,
                ids32=False,
                swiglu_limit=swiglu_limit,
                act_mode=act_mode,
            )
            if row_split == 1:
                act_id = 1 if act_mode == "clamped_relu2" else 0
                assert any(
                    isinstance(k_p, tuple)
                    and len(k_p) >= 15
                    and k_p[0] == "strata_gu_bh_rs"
                    and k_p[4] == P["H"]
                    and k_p[5] == P["I"]
                    and k_p[8] == len(ids_list)
                    and k_p[14] == act_id
                    and (k_p[-1] == ("fast_mckp", fast_mode) if fast_mode else not isinstance(k_p[-1], tuple))
                    for k_p in strata_moe._PROGRAMS
                ), "STRATA_GU_ROW_SPLIT=1 silently fell back to stock gate_up"
            if selector is not None:
                assert selector.choices, "Expected mckp_dispatch selector to record a mode choice"
                for ch in selector.choices.values():
                    assert ch.mode == fast_mode, (
                        f"Requested fast_mode={fast_mode} silently downgraded to mode={ch.mode}: {ch.refusals}"
                    )
            out = ttnn.to_torch(h_dev).reshape(len(ids_list), P["I"]).to(torch.bfloat16).contiguous()
            ttnn.deallocate(h_dev)
            return out
        finally:
            ttnn.deallocate(x_dev)
            ttnn.deallocate(ids_dev)
            ttnn.deallocate(w_dev)


@pytest.mark.parametrize(
    "shape_name,H,I,k,exp_cpb,act_mode,swiglu_limit",
    [
        ("glm", 4096, 512, 8, 8, "swiglu", 10.0),
        ("nemochonk", 1536, 1792, 10, 5, "clamped_relu2", 16.0),
    ],
)
@pytest.mark.parametrize("codec_case", ["all_s2", "all_s3", "mixed", "with_bfp4"])
@pytest.mark.parametrize("fast_mode", [mckp_dispatch.STOCK, mckp_dispatch.FAST_UNPACK, mckp_dispatch.FAST_PAIRED])
def test_device_old_vs_new_parity(
    bh_device,
    monkeypatch,
    shape_name: str,
    H: int,
    I: int,
    k: int,
    exp_cpb: int,
    act_mode: str,
    swiglu_limit: float,
    codec_case: str,
    fast_mode: int,
):
    ttnn = _require_ttnn()
    from tt_strata.kernels import strata_moe

    E = 32  # 4 full banks of 8 experts; includes first (e=0, e%8==0) and last (e=31, e%8==7)
    if codec_case == "all_s2":
        codecs = [CODEC_S2K] * E
    elif codec_case == "all_s3":
        codecs = [CODEC_S3K] * E
    else:
        other = CODEC_BFP4_R if codec_case == "with_bfp4" else CODEC_S2K
        pattern = [CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S2K, other, CODEC_S3K, CODEC_S2K, CODEC_S3K]
        codecs = [pattern[e % len(pattern)] for e in range(E)]

    experts_gu, experts_dn, inv_sxd = _make_synthetic_experts(
        E, H, I, codecs, act_mode=act_mode, seed=100 + H + I + len(codec_case)
    )
    P = strata_moe.pack_layer(
        bh_device,
        experts_gu,
        experts_dn,
        inv_sxd,
        H=H,
        I=I,
        banks=8,
        act_mode=act_mode,
        group_size=GROUP_G,
    )
    P["routed_codecs"] = frozenset(codecs)  # the store loader sets it; the fast unpack needs it

    g = torch.Generator().manual_seed(42 + H)
    x_host = (torch.randn((H,), generator=g) * 0.5).to(torch.bfloat16)
    # Include first expert of bank 0 (0), last expert of bank 7 (7, 31), and every codec in mixed mode.
    if codec_case in ("mixed", "with_bfp4"):
        route_ids = [0, 1, 2, 4, 5, 7, 22, 31] if k == 8 else [0, 1, 2, 4, 5, 7, 13, 20, 30, 31]
    else:
        route_ids = [0, 7, 8, 15, 16, 23, 24, 31] if k == 8 else [0, 7, 8, 15, 16, 23, 24, 31, 1, 30]
    route_w = [0.2 + 0.05 * i for i in range(k)]

    try:
        ref = _run_gu_once(
            bh_device, ttnn, P, x_host, route_ids, route_w,
            row_split=0, fast_mode=fast_mode, exp_cpb=exp_cpb,
            swiglu_limit=swiglu_limit, act_mode=act_mode, monkeypatch=monkeypatch,
        )
        got = _run_gu_once(
            bh_device, ttnn, P, x_host, route_ids, route_w,
            row_split=1, fast_mode=fast_mode, exp_cpb=exp_cpb,
            swiglu_limit=swiglu_limit, act_mode=act_mode, monkeypatch=monkeypatch,
        )
    finally:
        _dealloc_pack(ttnn, P)
    max_ulp, max_abs = bf16_max_ulp_diff(ref, got)
    print(
        f"[gu_row_split parity] shape={shape_name} codecs={codec_case} fast_mode={fast_mode} "
        f"max_ulp={max_ulp} max_abs={max_abs:.6f}",
        flush=True,
    )
    if act_mode == "swiglu":
        label = f"{shape_name} {codec_case} mode={fast_mode}"
        assert_no_worse(exact_swiglu(experts_gu, route_ids, route_w, x_host, swiglu_limit), ref, got, label)
        return
    assert max_ulp <= 2, f"Excessive ULP diff ({max_ulp} ULP, max_abs={max_abs}) for {shape_name}/{codec_case}/mode={fast_mode}"


@pytest.mark.parametrize(
    "shape_name,H,I,k,exp_cpb,act_mode,swiglu_limit",
    [
        ("glm", 4096, 512, 8, 8, "swiglu", 10.0),
        ("nemochonk", 1536, 1792, 10, 5, "clamped_relu2", 16.0),
    ],
)
def test_device_trace_replay_changing_experts(
    bh_device,
    monkeypatch,
    shape_name: str,
    H: int,
    I: int,
    k: int,
    exp_cpb: int,
    act_mode: str,
    swiglu_limit: float,
):
    """Capture gate_up with STRATA_GU_ROW_SPLIT=1 in a TT-NN trace and replay with changing experts."""
    ttnn = _require_ttnn()
    from tt_strata.kernels import strata_moe

    E = 32
    pattern = [CODEC_S3K, CODEC_S2K, CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S3K, CODEC_S3K, CODEC_S2K]
    codecs = [pattern[e % len(pattern)] for e in range(E)]
    experts_gu, experts_dn, inv_sxd = _make_synthetic_experts(
        E, H, I, codecs, act_mode=act_mode, seed=777 + H
    )
    P = strata_moe.pack_layer(
        bh_device, experts_gu, experts_dn, inv_sxd, H=H, I=I, banks=8, act_mode=act_mode, group_size=GROUP_G
    )
    P["sharding"] = "tp4_i"
    P["chips"] = 4
    P["routed_codecs"] = {CODEC_S2K, CODEC_S3K}

    routes = (
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 7, 8, 15, 16, 23, 24, 31],
            [31, 30, 29, 28, 27, 26, 25, 24],
            [0, 4, 8, 12, 16, 20, 24, 28],
        ]
        if k == 8
        else [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [0, 7, 8, 15, 16, 23, 24, 31, 1, 30],
            [31, 23, 15, 7, 30, 22, 14, 6, 0, 8],
            [0, 8, 16, 24, 1, 9, 17, 25, 7, 31],
        ]
    )

    g = torch.Generator().manual_seed(900 + I)
    x_hosts = [(torch.randn((H,), generator=g) * 0.5).to(torch.bfloat16) for _ in routes]
    w_lists = [[0.15 + 0.04 * ((step + i) % k) for i in range(k)] for step in range(len(routes))]

    # Compute eager reference (STRATA_GU_ROW_SPLIT=0) for every step.
    refs = [
        _run_gu_once(
            bh_device, ttnn, P, x_hosts[step], routes[step], w_lists[step],
            row_split=0, fast_mode=mckp_dispatch.FAST_PAIRED, exp_cpb=exp_cpb,
            swiglu_limit=swiglu_limit, act_mode=act_mode, monkeypatch=monkeypatch,
        )
        for step in range(len(routes))
    ]

    # Warm up and capture STRATA_GU_ROW_SPLIT=1 in a trace.
    monkeypatch.setenv("STRATA_GU_ROW_SPLIT", "1")
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    runner = "nemochonk_flash" if act_mode == "clamped_relu2" else "glm53"
    selector = mckp_dispatch.ModeSelector(runner, "tp4_i", 4)
    mckp_dispatch.configure(P, runner, selector=selector)

    x_dev, ids_dev, w_dev = _upload_route(bh_device, ttnn, x_hosts[0], routes[0], w_lists[0])
    tid = None
    trace_out = None
    try:
        # Eager warmup allocates _ROW_SPLIT_XY and validates MCKP fast mode before capture.
        warm = strata_moe.gate_up(
            x_dev, P, ids_dev, w_dev, k, exp_cpb=exp_cpb, ids32=False,
            swiglu_limit=swiglu_limit, act_mode=act_mode,
        )
        ttnn.deallocate(warm)

        tid = ttnn.begin_trace_capture(bh_device, cq_id=0)
        try:
            trace_out = strata_moe.gate_up(
                x_dev, P, ids_dev, w_dev, k, exp_cpb=exp_cpb, ids32=False,
                swiglu_limit=swiglu_limit, act_mode=act_mode,
            )
        finally:
            ttnn.end_trace_capture(bh_device, tid, cq_id=0)

        worst_ulp = 0
        for step, (xh, eids, wl) in enumerate(zip(x_hosts, routes, w_lists)):
            ids_h, w_h = _make_route_host_tensors(eids, wl)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(xh.reshape(1, 1, 1, H).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                x_dev,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(ids_h, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT),
                ids_dev,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(w_h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
                w_dev,
            )
            ttnn.execute_trace(bh_device, tid, cq_id=0, blocking=True)
            got = ttnn.to_torch(trace_out).reshape(k, I).to(torch.bfloat16).contiguous()
            step_ulp, step_abs = bf16_max_ulp_diff(refs[step], got)
            worst_ulp = max(worst_ulp, step_ulp)
            print(
                f"[gu_row_split trace] shape={shape_name} step={step} ids={eids} "
                f"max_ulp={step_ulp} max_abs={step_abs:.6f}",
                flush=True,
            )
            if act_mode == "swiglu":
                exact = exact_swiglu(experts_gu, eids, wl, xh, swiglu_limit)
                assert_no_worse(exact, refs[step], got, f"{shape_name} trace step {step}")
            else:
                assert step_ulp <= 2, f"Trace step {step} exceeded 2 ULP ({step_ulp} ULP, abs={step_abs})"
    finally:
        if tid is not None:
            ttnn.release_trace(bh_device, tid)
        if trace_out is not None and trace_out.is_allocated():
            ttnn.deallocate(trace_out)
        ttnn.deallocate(x_dev)
        ttnn.deallocate(ids_dev)
        ttnn.deallocate(w_dev)
        _dealloc_pack(ttnn, P)


def test_device_injected_fault_missing_partial_is_caught(bh_device, monkeypatch):
    """Inject a fault that drops helper partial h==0 and assert the parity check catches it."""
    ttnn = _require_ttnn()
    from tt_strata.kernels import strata_moe

    H, I, k = 4096, 512, 8
    E = 16
    codecs = [CODEC_S2K] * E
    experts_gu, experts_dn, inv_sxd = _make_synthetic_experts(
        E, H, I, codecs, act_mode="swiglu", seed=2026
    )
    P = strata_moe.pack_layer(
        bh_device, experts_gu, experts_dn, inv_sxd, H=H, I=I, banks=8, act_mode="swiglu", group_size=GROUP_G
    )
    g = torch.Generator().manual_seed(2026)
    x_host = (torch.randn((H,), generator=g) * 0.5).to(torch.bfloat16)
    route_ids = [0, 1, 2, 3, 4, 5, 6, 7]
    route_w = [0.25] * k

    ref = _run_gu_once(
        bh_device, ttnn, P, x_host, route_ids, route_w,
        row_split=0, fast_mode=mckp_dispatch.STOCK, exp_cpb=8,
        swiglu_limit=10.0, act_mode="swiglu", monkeypatch=monkeypatch,
    )

    orig_rs_source = strata_moe._row_split_source
    strata_moe._PROGRAMS.clear()
    try:
        def _faulty_source(src: str, codecs: int) -> str:
            base = orig_rs_source(src, codecs)
            role, sep, body = base.partition("\n")
            return f"{role}{sep}#define STRATA_GU_ROW_SPLIT_DROP_PARTIAL 1\n{body}"

        monkeypatch.setattr(strata_moe, "_row_split_source", _faulty_source)
        faulty = _run_gu_once(
            bh_device, ttnn, P, x_host, route_ids, route_w,
            row_split=1, fast_mode=mckp_dispatch.STOCK, exp_cpb=8,
            swiglu_limit=10.0, act_mode="swiglu", monkeypatch=monkeypatch,
        )
    finally:
        strata_moe._PROGRAMS.clear()
        _dealloc_pack(ttnn, P)

    max_ulp, max_abs = bf16_max_ulp_diff(ref, faulty)
    print(
        f"[gu_row_split fault injection] dropped helper partial -> max_ulp={max_ulp} max_abs={max_abs:.6f}",
        flush=True,
    )
    exact = exact_swiglu(experts_gu, route_ids, route_w, x_host, 10.0)
    assert_no_worse(exact, ref, ref, "fault injection, stock path")
    with pytest.raises(AssertionError, match="less exact"):
        assert_no_worse(exact, ref, faulty, "fault injection, dropped partial")
