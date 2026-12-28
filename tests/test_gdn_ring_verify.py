# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device test for Step 1: traced R-row GDN ring verify with rollback vs 1-row decode.

Run on ttsim or a Blackhole device:
  pytest tree/tests/test_gdn_ring_verify.py
  python tree/tests/test_gdn_ring_verify.py [--case qwen38-tp4|small] [--steps 8]

Checks:
1. Off-by-default switch guard: STRATA_GDN_RING_VERIFY=0 blocks ring-verify entry points.
2. Bit-for-bit parity of R = 2 and R = 3 gated_delta_ring_verify against chained 1-row
   gdn_verify.gated_delta_verify(fast=True) over >= 8 steps for every acceptance count:
     - R = 2: 0 drafts accepted (1 row), 1 draft accepted (2 rows), and mixed
     - R = 3: 0 drafts accepted (1 row), 1 draft accepted (2 rows), 2 drafts accepted (3 rows), and mixed
   Compares every output row, active recurrent state, and active conv state as raw integer words.
3. Non-destructive pre-step slot check: active_slot is untouched after verify (safe for 0 rows).
4. Injected fault test: corrupting rollback advancement (advancing by R instead of n_accepted on
   one step) MUST be caught by the bit-for-bit comparator.
5. Single-trace replay across mixed acceptance counts (skipped under TT_METAL_SLOW_DISPATCH_MODE).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pytest
import torch

_TREE_ROOT = Path(__file__).resolve().parents[1]
if str(_TREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_TREE_ROOT))

from tt_strata.runners import paths as _paths

CASES = {
    "qwen38-tp4": (4, 12, 128),  # Qwen3.8-Flash-Next per-chip TP4 GDN shape (H, HV, K=V)
    "small": (2, 4, 64),
}


def _import_tt():
    import ttnn

    _paths.ensure_kernels_on_path("gated_delta")
    import gdn_verify
    from tt_strata.kernels import gdn_ring_verify

    return ttnn, gdn_verify, gdn_ring_verify


def _to_dev(ttnn, t: torch.Tensor, dtype, device):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _words(ttnn, t) -> torch.Tensor:
    h = ttnn.to_torch(t).contiguous()
    return h.view(torch.int16) if h.dtype == torch.bfloat16 else h.float().view(torch.int32)


def _assert_bit_equal(what: str, ref_w: torch.Tensor, got_w: torch.Tensor) -> None:
    if ref_w.shape != got_w.shape:
        raise AssertionError(f"{what}: shape mismatch ref={tuple(ref_w.shape)} got={tuple(got_w.shape)}")
    diff = int((ref_w != got_w).sum().item())
    if diff != 0:
        first = int((ref_w != got_w).flatten().nonzero()[0].item())
        raise AssertionError(f"{what}: {diff} of {ref_w.numel()} words differ (first flat idx {first})")


def _make_layer_params(H: int, HV: int, K: int, seed: int, *, with_bias: bool = False):
    g = torch.Generator().manual_seed(seed)
    V = K
    C = 2 * H * K + HV * V
    a_neg = (-(torch.rand(HV, generator=g) * 2.0 - 1.5).exp()).tolist()
    dt_bias = (0.5 * torch.randn(HV, generator=g)).tolist()
    taps = [(torch.randn(C, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
    bias = (torch.randn(C, generator=g) * 0.1).to(torch.bfloat16) if with_bias else None
    norm_w = (1.0 + 0.1 * torch.randn(V, generator=g)).to(torch.bfloat16)
    s0 = (torch.randn(1, HV, K, V, generator=g) * 0.1).to(torch.float32)
    cs0 = (torch.randn(1, 3, C, generator=g) * 0.25).to(torch.bfloat16)
    return C, a_neg, dt_bias, taps, bias, norm_w, s0, cs0


def _make_step_inputs(H: int, HV: int, K: int, R: int, seed: int, *, precomputed_gates: bool = False):
    g = torch.Generator().manual_seed(seed)
    V = K
    C = 2 * H * K + HV * V
    x = torch.randn(1, R, C, generator=g).to(torch.bfloat16)
    if precomputed_gates:
        pad_v = -(-HV // 32) * 32
        gdec = torch.zeros(1, R, pad_v, dtype=torch.float32)
        beta = torch.zeros(1, R, pad_v, dtype=torch.float32)
        gdec[..., :HV] = -(torch.rand(1, R, HV, generator=g) * 0.5 + 0.05)
        beta[..., :HV] = torch.sigmoid(torch.randn(1, R, HV, generator=g))
        gate = (torch.randn(1, R, HV * V, generator=g) * 1.5).to(torch.bfloat16)
        return x, (gdec, beta), gate
    width = -(-(2 * HV + 32) // 32) * 32
    ab = torch.zeros(1, R, width, dtype=torch.bfloat16)
    ab[..., 32 : 32 + HV] = (torch.randn(1, R, HV, generator=g) * 0.8 - 1.0).to(torch.bfloat16)
    ab[..., 32 + HV : 32 + 2 * HV] = torch.randn(1, R, HV, generator=g).to(torch.bfloat16)
    gate = (torch.randn(1, R, HV * V, generator=g) * 1.5).to(torch.bfloat16)
    return x, ab, gate


def run_ring_vs_one_row(
    device,
    *,
    case_name: str,
    R: int,
    accept_schedule: list[int],
    seed: int = 100,
    inject_fault: str | None = None,
    gnorm: bool = True,
    with_bias: bool = False,
    precomputed_gates: bool = False,
    poison: int = 0,
) -> None:
    """Compare R-row gated_delta_ring_verify against 1-row gdn_verify bit for bit over len(accept_schedule) steps."""
    ttnn, gdn_verify, gdn_ring_verify = _import_tt()
    H, HV, K = CASES[case_name]
    V = K
    C, a_neg, dt_bias, taps_h, bias_h, norm_w_h, s0_h, cs0_h = _make_layer_params(
        H, HV, K, seed=seed, with_bias=with_bias
    )

    taps_d = [_to_dev(ttnn, t.reshape(1, 1, C), ttnn.bfloat16, device) for t in taps_h]
    bias_d = _to_dev(ttnn, bias_h.reshape(1, 1, C), ttnn.bfloat16, device) if bias_h is not None else None
    norm_d = _to_dev(ttnn, norm_w_h.reshape(1, 1, V), ttnn.bfloat16, device) if gnorm else None

    # Ring state (R + 1 slots) + ctrl device buffer.
    ring_s0 = _to_dev(ttnn, s0_h, ttnn.float32, device)
    ring_cs0 = _to_dev(ttnn, cs0_h, ttnn.bfloat16, device)
    ring = gdn_ring_verify.GDNStateRing(device, R, ring_s0, ring_cs0, chips=1)

    # Reference 1-row running state (committed only on accepted rows).
    ref_state = _to_dev(ttnn, s0_h, ttnn.float32, device)
    ref_conv = _to_dev(ttnn, cs0_h, ttnn.bfloat16, device)

    common_kw = dict(
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        cols=(0, H * K // 32, 2 * H * K // 32),
        a_col=0 if precomputed_gates else 32,
        b_col=0 if precomputed_gates else 32 + HV,
        raw_gates=None if precomputed_gates else (a_neg, dt_bias),
        norm_weight=norm_d,
        norm_eps=1e-6,
        out_dtype=ttnn.bfloat16,
        output_gate_type="sigmoid",
    )

    prev_poison = gdn_verify.FAST_POISON
    try:
        for step, acc in enumerate(accept_schedule):
            assert 0 <= acc <= R, f"invalid accepted row count {acc} for R={R}"
            x_h, ab_h, gate_h = _make_step_inputs(
                H, HV, K, R, seed=seed + 1000 + step * 17, precomputed_gates=precomputed_gates
            )

            # Snapshot pre-step active slot to verify it is never clobbered by the verify kernel.
            pre_slot = ring.active_slot
            pre_s_words = _words(ttnn, ring.states[pre_slot])
            pre_cs_words = _words(ttnn, ring.conv_states[pre_slot])

            # 1) Ring verify: all R rows in one launch, reading active_slot from device ctrl.
            x_d = _to_dev(ttnn, x_h, ttnn.bfloat16, device)
            if precomputed_gates:
                a_d = _to_dev(ttnn, ab_h[0], ttnn.float32, device)
                b_d = _to_dev(ttnn, ab_h[1], ttnn.float32, device)
            else:
                a_d = _to_dev(ttnn, ab_h, ttnn.bfloat16, device)
                b_d = a_d
            gate_d = _to_dev(ttnn, gate_h, ttnn.bfloat16, device) if gnorm else None
            gdn_verify.FAST_POISON = poison
            try:
                o_ring = gdn_ring_verify.gated_delta_ring_verify(
                    x_d, a_d, b_d, ring.states, ring.ctrl,
                    gate=gate_d,
                    conv_ring=(ring.conv_states, taps_d, bias_d),
                    state_prefetch=2,
                    **common_kw,
                )
            finally:
                gdn_verify.FAST_POISON = 0
            o_ring_full = _words(ttnn, o_ring)
            o_ring_w = o_ring_full[:, :R]
            if o_ring_full.shape[1] > R:
                _assert_bit_equal(
                    f"R={R} step {step} o padding rows zero",
                    torch.zeros_like(o_ring_full[:, R:]),
                    o_ring_full[:, R:],
                )
            ttnn.deallocate(x_d)
            ttnn.deallocate(a_d)
            if precomputed_gates:
                ttnn.deallocate(b_d)
            if gate_d is not None:
                ttnn.deallocate(gate_d)
            ttnn.deallocate(o_ring)

            # Verify pre-step slot remained bit-identical (safe even for 0-row rollback).
            _assert_bit_equal(f"step {step} pre-slot recurrent state untouched", pre_s_words, _words(ttnn, ring.states[pre_slot]))
            _assert_bit_equal(f"step {step} pre-slot conv state untouched", pre_cs_words, _words(ttnn, ring.conv_states[pre_slot]))

            # 2) Reference 1-row path: chain R single-row decode calls on a trial copy,
            #    saving the committed state after exactly `acc` rows.
            trial_state = ttnn.zeros_like(ref_state)
            ttnn.copy(ref_state, trial_state)
            trial_conv = ttnn.zeros_like(ref_conv)
            ttnn.copy(ref_conv, trial_conv)

            ref_rows_w = []
            for r in range(R):
                xr = _to_dev(ttnn, x_h[:, r : r + 1], ttnn.bfloat16, device)
                if precomputed_gates:
                    ar = _to_dev(ttnn, ab_h[0][:, r : r + 1], ttnn.float32, device)
                    br = _to_dev(ttnn, ab_h[1][:, r : r + 1], ttnn.float32, device)
                else:
                    ar = _to_dev(ttnn, ab_h[:, r : r + 1], ttnn.bfloat16, device)
                    br = ar
                gr = _to_dev(ttnn, gate_h[:, r : r + 1], ttnn.bfloat16, device) if gnorm else None
                o1 = gdn_verify.gated_delta_verify(
                    xr, ar, br, trial_state, [],
                    gate=gr,
                    conv=(trial_conv, taps_d, bias_d, None),
                    fast=True,
                    state_ring=2,
                    **common_kw,
                )
                ref_rows_w.append(_words(ttnn, o1)[:, :1])
                ttnn.deallocate(xr)
                ttnn.deallocate(ar)
                if precomputed_gates:
                    ttnn.deallocate(br)
                if gr is not None:
                    ttnn.deallocate(gr)
                ttnn.deallocate(o1)
                if r + 1 == acc:
                    ttnn.copy(trial_state, ref_state)
                    ttnn.copy(trial_conv, ref_conv)

            ttnn.deallocate(trial_state)
            ttnn.deallocate(trial_conv)
            o_ref_w = torch.cat(ref_rows_w, dim=1)

            # Bit-for-bit comparison of all R output rows on this step.
            _assert_bit_equal(f"R={R} step {step} (acc={acc}) output o", o_ref_w, o_ring_w)

            # 3) Advance ring ctrl by acc rows (or inject the rollback fault on step 3).
            if inject_fault == "skip_rollback" and step == 3 and acc < R:
                # Fault: advance by R instead of acc (fails to take back rejected drafts).
                ring.advance(R)
            else:
                ring.advance(acc)

            # Bit-for-bit comparison of active recurrent state and active conv state after rollback.
            _assert_bit_equal(
                f"R={R} step {step} (acc={acc}) active recurrent state",
                _words(ttnn, ref_state),
                _words(ttnn, ring.active_state()),
            )
            _assert_bit_equal(
                f"R={R} step {step} (acc={acc}) active conv state",
                _words(ttnn, ref_conv),
                _words(ttnn, ring.active_conv_state()),
            )
    finally:
        gdn_verify.FAST_POISON = prev_poison
        for t in ring.states:
            ttnn.deallocate(t)
        for t in ring.conv_states:
            ttnn.deallocate(t)
        ttnn.deallocate(ring.ctrl)
        ttnn.deallocate(ref_state)
        ttnn.deallocate(ref_conv)
        for t in taps_d:
            ttnn.deallocate(t)
        if bias_d is not None:
            ttnn.deallocate(bias_d)
        if norm_d is not None:
            ttnn.deallocate(norm_d)


def run_trace_replay_check(device, *, case_name: str, R: int, accept_schedule: list[int], seed: int = 300) -> None:
    """Capture ONE gated_delta_ring_verify trace and replay across mixed acceptance counts."""
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        return
    ttnn, gdn_verify, gdn_ring_verify = _import_tt()
    H, HV, K = CASES[case_name]
    V = K
    C, a_neg, dt_bias, taps_h, _bias_h, norm_w_h, s0_h, cs0_h = _make_layer_params(H, HV, K, seed=seed)

    taps_d = [_to_dev(ttnn, t.reshape(1, 1, C), ttnn.bfloat16, device) for t in taps_h]
    norm_d = _to_dev(ttnn, norm_w_h.reshape(1, 1, V), ttnn.bfloat16, device)
    common_kw = dict(
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        cols=(0, H * K // 32, 2 * H * K // 32),
        a_col=32,
        b_col=32 + HV,
        raw_gates=(a_neg, dt_bias),
        norm_weight=norm_d,
        norm_eps=1e-6,
        out_dtype=ttnn.bfloat16,
        output_gate_type="sigmoid",
    )

    # Precompute eager 1-row reference outputs and final states before capture.
    steps_host = [_make_step_inputs(H, HV, K, R, seed=seed + 2000 + s * 13) for s in range(len(accept_schedule))]
    ref_state = _to_dev(ttnn, s0_h, ttnn.float32, device)
    ref_conv = _to_dev(ttnn, cs0_h, ttnn.bfloat16, device)
    ref_outs = []
    for (x_h, ab_h, gate_h), acc in zip(steps_host, accept_schedule):
        trial_s = ttnn.zeros_like(ref_state)
        ttnn.copy(ref_state, trial_s)
        trial_c = ttnn.zeros_like(ref_conv)
        ttnn.copy(ref_conv, trial_c)
        rows_w = []
        for r in range(R):
            xr = _to_dev(ttnn, x_h[:, r : r + 1], ttnn.bfloat16, device)
            abr = _to_dev(ttnn, ab_h[:, r : r + 1], ttnn.bfloat16, device)
            gr = _to_dev(ttnn, gate_h[:, r : r + 1], ttnn.bfloat16, device)
            o1 = gdn_verify.gated_delta_verify(
                xr, abr, abr, trial_s, [],
                gate=gr,
                conv=(trial_c, taps_d, None, None),
                fast=True,
                state_ring=2,
                **common_kw,
            )
            rows_w.append(_words(ttnn, o1)[:, :1])
            ttnn.deallocate(xr)
            ttnn.deallocate(abr)
            ttnn.deallocate(gr)
            ttnn.deallocate(o1)
            if r + 1 == acc:
                ttnn.copy(trial_s, ref_state)
                ttnn.copy(trial_c, ref_conv)
        ttnn.deallocate(trial_s)
        ttnn.deallocate(trial_c)
        ref_outs.append(torch.cat(rows_w, dim=1))
    ref_final_s = _words(ttnn, ref_state)
    ref_final_c = _words(ttnn, ref_conv)[:, :3]
    ttnn.deallocate(ref_state)
    ttnn.deallocate(ref_conv)

    # Fixed trace buffers.
    ring_s0 = _to_dev(ttnn, s0_h, ttnn.float32, device)
    ring_cs0 = _to_dev(ttnn, cs0_h, ttnn.bfloat16, device)
    ring = gdn_ring_verify.GDNStateRing(device, R, ring_s0, ring_cs0, chips=1)
    x_buf = _to_dev(ttnn, steps_host[0][0], ttnn.bfloat16, device)
    ab_buf = _to_dev(ttnn, steps_host[0][1], ttnn.bfloat16, device)
    g_buf = _to_dev(ttnn, steps_host[0][2], ttnn.bfloat16, device)

    # Warm compile before trace capture, then reset slot 0.
    o_warm = gdn_ring_verify.gated_delta_ring_verify(
        x_buf, ab_buf, ab_buf, ring.states, ring.ctrl,
        gate=g_buf, conv_ring=(ring.conv_states, taps_d, None), state_prefetch=2, **common_kw,
    )
    ttnn.deallocate(o_warm)
    s0_tmp = _to_dev(ttnn, s0_h, ttnn.float32, device)
    cs0_tmp = _to_dev(ttnn, cs0_h, ttnn.bfloat16, device)
    ttnn.copy(s0_tmp, ring.states[0])
    ttnn.copy(cs0_tmp, ring.conv_states[0])
    ttnn.deallocate(s0_tmp)
    ttnn.deallocate(cs0_tmp)
    ring.set_active_slot(0)

    o_trace = None
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            o_trace = gdn_ring_verify.gated_delta_ring_verify(
                x_buf, ab_buf, ab_buf, ring.states, ring.ctrl,
                gate=g_buf, conv_ring=(ring.conv_states, taps_d, None), state_prefetch=2, **common_kw,
            )
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)

        for step, ((x_h, ab_h, gate_h), acc, ref_o) in enumerate(zip(steps_host, accept_schedule, ref_outs)):
            for src_h, dst_d in ((x_h, x_buf), (ab_h, ab_buf), (gate_h, g_buf)):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(src_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                    dst_d,
                )
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            _assert_bit_equal(f"trace R={R} step {step} o", ref_o, _words(ttnn, o_trace)[:, :R])
            ring.advance(acc)

        _assert_bit_equal(f"trace R={R} final state", ref_final_s, _words(ttnn, ring.active_state()))
        _assert_bit_equal(f"trace R={R} final conv", ref_final_c, _words(ttnn, ring.active_conv_state())[:, :3])
    finally:
        ttnn.release_trace(device, tid)
        if o_trace is not None:
            ttnn.deallocate(o_trace)
        for t in (*ring.states, *ring.conv_states, ring.ctrl, x_buf, ab_buf, g_buf, *taps_d, norm_d):
            ttnn.deallocate(t)


def test_switch_off_by_default(monkeypatch):
    """With STRATA_GDN_RING_VERIFY off (default), ring entry points refuse to run."""
    monkeypatch.delenv("STRATA_GDN_RING_VERIFY", raising=False)
    from tt_strata.runners.qwen38_runner import BlackholeQwen38GDN

    dummy = object.__new__(BlackholeQwen38GDN)
    with pytest.raises(RuntimeError, match="STRATA_GDN_RING_VERIFY"):
        dummy.init_state_ring(2)
    with pytest.raises(RuntimeError, match="STRATA_GDN_RING_VERIFY"):
        dummy._run_verify_ring(None, None, None, 2)
    with pytest.raises(RuntimeError, match="STRATA_GDN_RING_VERIFY"):
        dummy.decode_verify_ring(None, 2)


@pytest.fixture(scope="module")
def bh_device():
    ttnn = pytest.importorskip("ttnn")
    kw = {} if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") else {"trace_region_size": 16 * 1024 * 1024}
    dev = ttnn.open_device(device_id=0, **kw)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def _case_name() -> str:
    return os.environ.get("GDN_RING_TEST_CASE", "qwen38-tp4")


@pytest.mark.parametrize(
    "R,schedule",
    [
        (2, [1] * 8),                       # R=2, 0 drafts accepted (8 steps)
        (2, [2] * 8),                       # R=2, 1 draft accepted (8 steps)
        (2, [1, 2, 1, 2, 2, 1, 1, 2]),      # R=2, mixed acceptance (8 steps)
        (3, [1] * 8),                       # R=3, 0 drafts accepted (8 steps)
        (3, [2] * 8),                       # R=3, 1 draft accepted (8 steps)
        (3, [3] * 8),                       # R=3, 2 drafts accepted (8 steps)
        (3, [1, 3, 2, 1, 2, 3, 1, 3]),      # R=3, mixed acceptance (8 steps)
        (3, [0, 1, 3, 0, 2, 1, 3, 2]),      # R=3, includes acc=0 full rollback
    ],
)
def test_gdn_ring_verify_bit_exact(bh_device, R: int, schedule: list[int]):
    run_ring_vs_one_row(bh_device, case_name=_case_name(), R=R, accept_schedule=schedule, seed=100 + R * 10 + sum(schedule))


def test_gdn_ring_verify_variants(bh_device, monkeypatch):
    """Cover ungated path, precomputed FP32 gates, conv bias, FAST_POISON=1, and nh > 1 (non-split fold)."""
    sched = [1, 3, 2, 1, 2, 3, 0, 2]
    run_ring_vs_one_row(bh_device, case_name="small", R=3, accept_schedule=sched, seed=401, gnorm=False)
    run_ring_vs_one_row(bh_device, case_name="small", R=3, accept_schedule=sched, seed=402, precomputed_gates=True, with_bias=True)
    run_ring_vs_one_row(bh_device, case_name="small", R=3, accept_schedule=sched, seed=403, poison=1)
    monkeypatch.setenv("GDN_FOLD_SPLIT", "0")
    run_ring_vs_one_row(bh_device, case_name="small", R=3, accept_schedule=sched, seed=404)


def test_gdn_ring_verify_rejects_aliased_slots_and_bad_ctrl(bh_device):
    """Aliased state/conv slots or wrong ctrl page width must raise ValueError before launch."""
    ttnn, _, gdn_ring_verify = _import_tt()
    H, HV, K = CASES["small"]
    C, a_neg, dt_bias, taps_h, _, norm_w_h, s0_h, cs0_h = _make_layer_params(H, HV, K, seed=505)
    x_h, ab_h, gate_h = _make_step_inputs(H, HV, K, 2, seed=506)
    x_d = _to_dev(ttnn, x_h, ttnn.bfloat16, bh_device)
    ab_d = _to_dev(ttnn, ab_h, ttnn.bfloat16, bh_device)
    gate_d = _to_dev(ttnn, gate_h, ttnn.bfloat16, bh_device)
    taps_d = [_to_dev(ttnn, t.reshape(1, 1, C), ttnn.bfloat16, bh_device) for t in taps_h]
    norm_d = _to_dev(ttnn, norm_w_h.reshape(1, 1, K), ttnn.bfloat16, bh_device)
    s0 = _to_dev(ttnn, s0_h, ttnn.float32, bh_device)
    cs0 = _to_dev(ttnn, cs0_h, ttnn.bfloat16, bh_device)
    ring = gdn_ring_verify.GDNStateRing(bh_device, 2, s0, cs0, chips=1)
    bad_ctrl = ttnn.from_torch(
        torch.zeros((1, 1, 32), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=bh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    kw = dict(
        num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=K,
        cols=(0, H * K // 32, 2 * H * K // 32), a_col=32, b_col=32 + HV,
        raw_gates=(a_neg, dt_bias), gate=gate_d, norm_weight=norm_d,
        output_gate_type="sigmoid",
    )
    try:
        with pytest.raises(ValueError, match="distinct buffer addresses"):
            gdn_ring_verify.gated_delta_ring_verify(
                x_d, ab_d, ab_d, [ring.states[0], ring.states[0], ring.states[2]], ring.ctrl,
                conv_ring=(ring.conv_states, taps_d, None), **kw,
            )
        with pytest.raises(ValueError, match="distinct buffer addresses"):
            gdn_ring_verify.gated_delta_ring_verify(
                x_d, ab_d, ab_d, ring.states, ring.ctrl,
                conv_ring=([ring.conv_states[0], ring.conv_states[0], ring.conv_states[2]], taps_d, None), **kw,
            )
        with pytest.raises(ValueError, match="64B page"):
            gdn_ring_verify.gated_delta_ring_verify(
                x_d, ab_d, ab_d, ring.states, bad_ctrl,
                conv_ring=(ring.conv_states, taps_d, None), **kw,
            )
    finally:
        for t in (*ring.states, *ring.conv_states, ring.ctrl, bad_ctrl, x_d, ab_d, gate_d, *taps_d, norm_d):
            ttnn.deallocate(t)


def test_gdn_ring_verify_injected_fault_caught(bh_device):
    """Injected fault (skipping rollback on step 3) must be caught by the bit-exact check."""
    with pytest.raises(AssertionError, match="differ"):
        run_ring_vs_one_row(
            bh_device,
            case_name=_case_name(),
            R=3,
            accept_schedule=[1, 2, 3, 1, 2, 1, 3, 2],
            seed=777,
            inject_fault="skip_rollback",
        )


@pytest.mark.parametrize(
    "R,schedule",
    [
        (2, [1, 2, 1, 2, 2, 1, 1, 2]),
        (3, [1, 3, 2, 1, 2, 3, 1, 3]),
    ],
)
def test_gdn_ring_verify_single_trace(bh_device, R: int, schedule: list[int]):
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.skip("trace capture requires fast dispatch (skipped on ttsim)")
    run_trace_replay_check(
        bh_device,
        case_name=_case_name(),
        R=R,
        accept_schedule=schedule,
        seed=900 + R,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), default=_case_name())
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()
    assert args.steps >= 8, "require at least 8 steps"

    ttnn, _, _ = _import_tt()
    kw = {} if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") else {"trace_region_size": 16 * 1024 * 1024}
    dev = ttnn.open_device(device_id=0, **kw)
    try:
        schedules = [
            (2, [1] * args.steps),
            (2, [2] * args.steps),
            (2, ([1, 2, 1, 2, 2, 1, 1, 2] * 2)[: args.steps]),
            (3, [1] * args.steps),
            (3, [2] * args.steps),
            (3, [3] * args.steps),
            (3, ([1, 3, 2, 1, 2, 3, 1, 3] * 2)[: args.steps]),
        ]
        for R, sched in schedules:
            run_ring_vs_one_row(dev, case_name=args.case, R=R, accept_schedule=sched, seed=100 + R * 10 + sum(sched))
            print(f"[PASS] case={args.case} R={R} schedule={sched} bit-identical", flush=True)

        caught = False
        try:
            run_ring_vs_one_row(
                dev,
                case_name=args.case,
                R=3,
                accept_schedule=([1, 2, 3, 1, 2, 1, 3, 2] * 2)[: args.steps],
                seed=777,
                inject_fault="skip_rollback",
            )
        except AssertionError as exc:
            caught = True
            print(f"[PASS] injected fault caught: {exc}", flush=True)
        if not caught:
            raise RuntimeError("Injected rollback fault was NOT caught!")

        if not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
            run_trace_replay_check(
                dev,
                case_name=args.case,
                R=3,
                accept_schedule=([1, 3, 2, 1, 2, 3, 1, 3] * 2)[: args.steps],
                seed=901,
            )
            print(f"[PASS] single-trace replay case={args.case} R=3 bit-identical", flush=True)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
