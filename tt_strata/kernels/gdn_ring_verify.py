# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Traced R-row GDN verify with rollback via an (R + 1)-slot state and conv ring.

Reuses tensix-kernels/gated_delta/kernels/gdn_fast_reader.cpp and gdn_verify_compute.cpp
verbatim, paired with tree/tt_strata/kernels/cpp/bh_gdn_ring_writer.cpp.

The writer reads active_slot = ctrl[0] from a fixed 64-byte device uint32 buffer, loads
initial recurrent and conv state from slot active_slot, and writes post-row r (0 <= r < R)
states to slot (active_slot + 1 + r) % (R + 1). Because active_slot is never overwritten,
any acceptance count in 0..R rows can be committed by writing one uint32 to ctrl before
replaying the same trace.
"""

from __future__ import annotations

import math

import torch
import ttnn

from ..runners import paths as _paths
from ._source import load_cpp

RING_L1_MARGIN = 256 * 1024  # Leave at least 256 KiB of worker L1 free beside CBs.
CTRL_WORDS = 16  # 16 * 4 B = 64 B (DRAM 64-byte aligned page).


def _import_gdn():
    _paths.ensure_kernels_on_path("gated_delta")
    import gdn_scan
    import gdn_verify

    return gdn_scan, gdn_verify


def _device_chips(device, chips: int = 1) -> int:
    n = int(device.get_num_devices()) if callable(getattr(device, "get_num_devices", None)) else 1
    return max(int(chips), n)


def _check_uniform_mesh_address(device, tensor, name: str) -> None:
    if _device_chips(device) <= 1 or not callable(getattr(ttnn, "get_device_tensors", None)):
        return
    shards = list(ttnn.get_device_tensors(tensor))
    addrs = {int(s.buffer_address()) for s in shards}
    if len(addrs) > 1:
        raise ValueError(f"gdn_ring_verify: {name} has non-uniform buffer addresses across mesh chips: {sorted(addrs)}")


def make_ctrl_buffer(device, active_slot: int = 0, *, chips: int = 1):
    """Allocate a fixed 64-byte DRAM uint32 ROW_MAJOR control buffer initialized to active_slot."""
    if int(active_slot) < 0:
        raise ValueError(f"make_ctrl_buffer: active_slot must be non-negative, got {active_slot}")
    n_chips = _device_chips(device, chips)
    host = torch.zeros((1, 1, CTRL_WORDS), dtype=torch.int32)
    host[0, 0, 0] = int(active_slot)
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if n_chips > 1 else {}
    return ttnn.from_torch(
        host.contiguous(),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **kw,
    )


def write_ctrl_slot(ctrl_dev, active_slot: int, *, chips: int = 1, extra_words=None) -> None:
    """Update ctrl[0] = active_slot (and optional extra_words for ctrl[1..]) on device (trace-safe)."""
    if int(active_slot) < 0:
        raise ValueError(f"write_ctrl_slot: active_slot must be non-negative, got {active_slot}")
    n_chips = _device_chips(ctrl_dev.device(), chips)
    host_t = torch.zeros((1, 1, CTRL_WORDS), dtype=torch.int32)
    host_t[0, 0, 0] = int(active_slot)
    if extra_words is not None:
        ew = list(extra_words)
        if len(ew) > CTRL_WORDS - 1:
            raise ValueError(f"write_ctrl_slot: at most {CTRL_WORDS - 1} extra_words, got {len(ew)}")
        for idx, val in enumerate(ew, 1):
            host_t[0, 0, idx] = int(val)
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(ctrl_dev.device())} if n_chips > 1 else {}
    src = ttnn.from_torch(
        host_t.contiguous(),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        **kw,
    )
    ttnn.copy_host_to_device_tensor(src, ctrl_dev)


class GDNStateRing:
    """Device-side (R + 1)-slot ring holding GDN recurrent states, optional conv states, and ctrl."""

    def __init__(
        self,
        device,
        R: int,
        state_init,
        conv_init=None,
        *,
        chips: int = 1,
        ctrl=None,
        reset_ctrl: bool = False,
    ):
        if not (1 <= R <= 4):
            raise ValueError(f"GDNStateRing: R must be in 1..4, got {R}")
        self.device = device
        self.R = int(R)
        self.ring_slots = self.R + 1
        self.chips = _device_chips(device, chips)
        self.active_slot = 0

        self.states = [state_init] + [ttnn.zeros_like(state_init) for _ in range(self.R)]

        self.conv_states = None
        if conv_init is not None:
            self.conv_states = [conv_init] + [ttnn.zeros_like(conv_init) for _ in range(self.R)]

        self._owns_ctrl = ctrl is None
        self.ctrl = make_ctrl_buffer(device, 0, chips=self.chips) if ctrl is None else ctrl
        if ctrl is not None and reset_ctrl:
            write_ctrl_slot(self.ctrl, 0, chips=self.chips)

    def set_active_slot(self, slot: int) -> None:
        slot = int(slot) % self.ring_slots
        self.active_slot = slot
        write_ctrl_slot(self.ctrl, slot, chips=self.chips)

    def advance(self, n_accepted: int) -> int:
        """Advance ring by n_accepted in 0..R accepted rows and write new index to ctrl."""
        if not (0 <= n_accepted <= self.R):
            raise ValueError(f"GDNStateRing.advance: n_accepted={n_accepted} outside 0..{self.R}")
        self.set_active_slot((self.active_slot + n_accepted) % self.ring_slots)
        return self.active_slot

    def active_state(self):
        return self.states[self.active_slot]

    def active_conv_state(self):
        return None if self.conv_states is None else self.conv_states[self.active_slot]

    def post_row_slot(self, row: int) -> int:
        return (self.active_slot + 1 + row) % self.ring_slots

    def deallocate_extra(self) -> None:
        """Deallocate extra ring slots (1..R) while keeping slot 0 (owned by caller if shared)."""
        for t in self.states[1:]:
            ttnn.deallocate(t)
        if self.conv_states is not None:
            for t in self.conv_states[1:]:
                ttnn.deallocate(t)


def _ring_fast_layout(
    gdn_verify,
    plan,
    H,
    HV,
    kt,
    vt,
    R,
    a_col,
    b_col,
    a_pitch,
    b_pitch,
    fold,
    gnorm,
    ex,
    ea,
    eb,
    eg,
    ew,
    eo,
    align,
    gp_bytes=0,
):
    """Extend gdn_verify._fast_layout with 64B-aligned ctrl and cs_out staging slots."""
    off, total_with_align = gdn_verify._fast_layout(
        plan, H, HV, kt, vt, R, a_col, b_col, a_pitch, b_pitch,
        fold, False, gnorm, ex, ea, eb, eg, ew, eo, align, gp_bytes=gp_bytes,
    )
    at = total_with_align - align

    def up(n):
        return -(-n // align) * align

    G = HV // H
    nx = 0
    for _, h0, n in plan:
        heads = range(h0, h0 + n)
        nk = gdn_verify._runs([(bh // HV) * H + (bh % HV) // G for bh in heads])
        nx = max(nx, nk * 2 * kt + n * vt)

    off["ctrl"] = at
    at += up(64)
    off["cs_out"] = at
    at += up(nx * gdn_verify.SPAN * 2 if fold else 0)
    return off, at + align


def gated_delta_ring_verify(
    x,
    a,
    b,
    state_ring,
    ctrl,
    *,
    num_heads,
    num_v_heads,
    head_k_dim=128,
    head_v_dim=128,
    cols=(0, 0, 0),
    a_col=0,
    b_col=0,
    raw_gates=None,
    gate=None,
    gate_col=0,
    norm_weight=None,
    norm_eps=1e-6,
    scale=None,
    out_dtype=ttnn.bfloat16,
    memory_config=None,
    clip=None,
    conv_ring=None,
    state_prefetch=2,
    output_gate_type="sigmoid",
    cold_os=None,
    gate_tensor=None,
):
    """Run R GDN verify rows (R in 1..4) reading initial state from state_ring[ctrl[0]] and
    writing post-row r (0..R-1) states to state_ring[(ctrl[0] + 1 + r) % (R + 1)].

    conv_ring: optional (conv_states, taps, bias) where conv_states is a sequence of R + 1
    bf16 TILE [B, 3, C] tensors matching state_ring's slots.
    """
    gdn_scan, gdn_verify = _import_gdn()
    TILE = gdn_scan.TILE
    f32_bits = gdn_scan.f32_bits
    tile_bytes = gdn_scan.tile_bytes

    gate_sigmoid = gdn_scan._check_output_gate_type(output_gate_type)
    device = x.device()
    H, HV, K, V = int(num_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    kt, vt = K // TILE, V // TILE
    kv = kt * vt
    if kt != vt:
        raise ValueError(f"gdn_ring_verify: requires K == V, got K={K}, V={V}")
    if scale is None:
        scale = K**-0.5

    shape = list(x.shape)
    R = int(shape[-2])
    ring_slots = R + 1
    if not (1 <= R <= 4):
        raise ValueError(f"gdn_ring_verify: R must be in 1..4, got {R}")
    B = math.prod(shape[:-2])
    BH = B * HV

    if len(state_ring) != ring_slots:
        raise ValueError(f"gdn_ring_verify: R={R} needs {ring_slots} state ring tensors, got {len(state_ring)}")
    state0 = state_ring[0]
    if state0.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"gdn_ring_verify: state_ring must be TILE_LAYOUT, got {state0.layout}")
    if math.prod(state0.shape) != BH * K * V:
        raise ValueError(f"gdn_ring_verify: state shape {state0.shape} != {(B, HV, K, V)}")
    for idx, st in enumerate(state_ring[1:], 1):
        if (
            list(st.shape) != list(state0.shape)
            or st.dtype != state0.dtype
            or st.layout != state0.layout
            or st.memory_config() != state0.memory_config()
        ):
            raise ValueError(f"gdn_ring_verify: state_ring[{idx}] differs from state_ring[0]")
    if len({int(st.buffer_address()) for st in state_ring}) != ring_slots:
        raise ValueError("gdn_ring_verify: state_ring slots must have distinct buffer addresses")

    if (
        ctrl.dtype != ttnn.uint32
        or ctrl.layout != ttnn.ROW_MAJOR_LAYOUT
        or int(ctrl.shape[-1]) != CTRL_WORDS
        or math.prod(list(ctrl.shape)[:-1]) != 1
    ):
        raise ValueError(
            f"gdn_ring_verify: ctrl must be [..., 1, {CTRL_WORDS}] uint32 ROW_MAJOR (64B page), "
            f"got {ctrl.shape} {ctrl.dtype} {ctrl.layout}"
        )
    if int(ctrl.buffer_address()) in {int(st.buffer_address()) for st in state_ring}:
        raise ValueError("gdn_ring_verify: ctrl aliases a state_ring slot buffer")
    _check_uniform_mesh_address(device, ctrl, "ctrl")
    for idx, st in enumerate(state_ring):
        _check_uniform_mesh_address(device, st, f"state_ring[{idx}]")

    if not (isinstance(state_prefetch, int) and state_prefetch >= 2 and state_prefetch % 2 == 0):
        raise ValueError(f"gdn_ring_verify: state_prefetch must be even integer >= 2, got {state_prefetch}")

    fold = conv_ring is not None
    take, why = gdn_verify.fast_takes(device, B, R, H, HV, K, V, state0.dtype, "gdn", fold)
    if not take:
        raise ValueError(f"gdn_ring_verify: fast path cannot take this shape: {why}")

    for t in (a, b) + (() if gate is None else (gate,)):
        if int(list(t.shape)[-2]) != R:
            raise ValueError(f"gdn_ring_verify: expected {R} rows, got {t.shape}")

    use_gt = gate_tensor is not None
    raw = (raw_gates is not None) or use_gt
    gnorm = gate is not None
    if use_gt:
        if raw_gates is not None:
            raise ValueError("gdn_ring_verify: pass raw_gates or gate_tensor, not both")
        gp_cols = int(gate_tensor.shape[-1])
        if gp_cols % 3 != 0 or (gp_cols // 3) < HV:
            raise ValueError(f"gdn_ring_verify: invalid gate_tensor {gate_tensor.shape} for HV={HV}")
        gp_stride = gp_cols // 3
        gp_bytes = gp_cols * 4
        if gp_bytes % 64 != 0:
            raise ValueError(f"gdn_ring_verify: gate_tensor bytes {gp_bytes} must be 64-byte aligned")
    else:
        gp_stride = 0
        gp_bytes = 0
        if raw:
            a_neg, dt_bias = (list(map(float, v)) for v in raw_gates)
            if len(a_neg) != HV or len(dt_bias) != HV:
                raise ValueError(f"gdn_ring_verify: raw_gates lengths must equal HV={HV}")

    if gnorm:
        if norm_weight is None:
            raise ValueError("gdn_ring_verify: norm_weight is required when gate is supplied")
        wp = list(norm_weight.padded_shape)
        if wp[-1] != V or math.prod(wp[:-1]) != TILE:
            raise ValueError(f"gdn_ring_verify: invalid norm_weight {norm_weight.shape}")

    flat = (ttnn.bfloat16, ttnn.float32)
    if (
        x.dtype not in flat
        or a.dtype not in flat
        or b.dtype not in flat
        or out_dtype not in flat
        or (gnorm and (gate.dtype not in flat or norm_weight.dtype not in flat))
    ):
        raise ValueError("gdn_ring_verify: x, a, b, gate, norm_weight, and out_dtype must be bf16 or fp32")

    if clip is not None:
        if not (math.isfinite(clip) and clip > 0):
            raise ValueError(f"gdn_ring_verify: invalid clip {clip}")
        if out_dtype == ttnn.bfloat16 and (f32_bits(clip) & 0xFFFF) >= 0x8000:
            raise ValueError(f"gdn_ring_verify: clip {clip} rounds differently to bf16 by truncation and RNE")

    CB = gdn_verify.CB
    f32s = gdn_verify.F32S if state0.dtype == ttnn.float32 else 0
    if f32s == 2:
        raise ValueError("gdn_ring_verify: GDN_F32S=2 is not supported on the fast ring path")
    if f32s and gdn_verify.DST < 2:
        raise ValueError("gdn_ring_verify: F32S requires GDN_DEC_DST >= 2")

    split_fold = fold and gdn_verify._can_split_fold(device, BH, HV // H, kt, vt)
    plan = gdn_verify._plan(device, BH, HV // H, fold, split_fold=split_fold)
    nh_max = max(nh for _, _, nh in plan)
    if nh_max > TILE or nh_max * R > TILE:
        raise ValueError(f"gdn_ring_verify: {nh_max} heads x {R} rows > {TILE}")
    eff_ring = min(state_prefetch, nh_max)

    conv_states = None
    packed_taps = None
    conv_bias = None
    conv_ct = 0
    if fold:
        conv_states, taps, conv_bias = conv_ring
        if len(conv_states) != ring_slots:
            raise ValueError(f"gdn_ring_verify: R={R} needs {ring_slots} conv_states, got {len(conv_states)}")
        if x.dtype != ttnn.bfloat16:
            raise ValueError(f"gdn_ring_verify: conv fold requires bf16 x, got {x.dtype}")
        if len(taps) != 4:
            raise ValueError(f"gdn_ring_verify: conv fold requires 4 taps, got {len(taps)}")
        cs0 = conv_states[0]
        C = int(list(cs0.shape)[-1])
        if C % TILE != 0 or list(cs0.shape) != [B, 3, C]:
            raise ValueError(f"gdn_ring_verify: invalid conv state shape {cs0.shape}")
        for idx, cs in enumerate(conv_states):
            if (
                list(cs.shape) != list(cs0.shape)
                or cs.dtype != ttnn.bfloat16
                or cs.layout != ttnn.TILE_LAYOUT
                or cs.memory_config() != cs0.memory_config()
            ):
                raise ValueError(f"gdn_ring_verify: conv_states[{idx}] differs from conv_states[0] or not bf16 TILE")
        cs_addr_set = {int(cs.buffer_address()) for cs in conv_states}
        if len(cs_addr_set) != ring_slots:
            raise ValueError("gdn_ring_verify: conv_states slots must have distinct buffer addresses")
        if int(ctrl.buffer_address()) in cs_addr_set:
            raise ValueError("gdn_ring_verify: ctrl aliases a conv_states slot buffer")
        for idx, cs in enumerate(conv_states):
            _check_uniform_mesh_address(device, cs, f"conv_states[{idx}]")
        for t in (*taps, *( () if conv_bias is None else (conv_bias,) )):
            if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
                raise ValueError(f"gdn_ring_verify: conv taps/bias must be bf16 TILE")
        chans = gdn_verify._fold_chans(plan, H, HV, kt, vt, cols)
        if max(max(ch) for ch in chans) >= C // TILE:
            raise ValueError("gdn_ring_verify: q, k, v columns must lie inside conv channels")
        packed_taps = gdn_verify._fold_taps(device, taps, conv_bias, chans)
        conv_ct = C // TILE

    align = int(ttnn.get_dram_alignment())
    if (gdn_verify.SPAN * 2) % align != 0 or (align & (align - 1)) != 0:
        raise ValueError(f"gdn_ring_verify: unsupported DRAM alignment {align}")
    esz = {ttnn.bfloat16: 2, ttnn.float32: 4}

    ffmt = {n: ttnn.float32 for n in CB}
    ffmt.update(qg=x.dtype, kg=x.dtype, v=x.dtype, S0=state0.dtype, Sout=state0.dtype, Sc=state0.dtype)
    ffmt.update(out=out_dtype, stage=ttnn.bfloat16 if fold else out_dtype)
    ffmt["gg"] = gate.dtype if gnorm else ttnn.bfloat16

    ftiles = {n: 1 for n in CB}
    ftiles.update(qg=kt, kg=kt, v=vt, gab=2, oasm=vt, gg=vt if gnorm else 1, S0=eff_ring * kv, ones=2 + vt)
    ftiles.update(q=kt, k=kt, sd=kv, dec=2, bt=2, dl=vt, kt=kt, Sout=kv, out=2 * vt)
    ftiles.update(t4a=vt, t4b=vt, t4c=vt, t16=kv, qn=kt, kn=kt, stage=R if fold else 1, Sc=kv, orow=vt)
    if fold:
        ftiles["qg"] = max(kt, -(-(3 + R) // kt) * kt)
        ftiles["kg"] = max(kt, -(-5 // kt) * kt)

    fast_off, fast_rbuf = _ring_fast_layout(
        gdn_verify, plan, H, HV, kt, vt, R,
        a_col, b_col, gdn_verify._pitch(a), gdn_verify._pitch(b),
        fold, gnorm,
        esz[x.dtype], esz[a.dtype], esz[b.dtype], esz[ffmt["gg"]],
        esz[norm_weight.dtype] if gnorm else 2, esz[out_dtype],
        align, gp_bytes=gp_bytes,
    )
    ftiles["rbuf"] = -(-fast_rbuf // tile_bytes(ttnn.float32))

    need = sum(ftiles[n] * tile_bytes(ffmt[n]) for n in CB)
    free = gdn_verify._l1_free(device)
    if free is not None and need > free - RING_L1_MARGIN:
        raise ValueError(
            f"gdn_ring_verify: CBs need {need} B, exceeding free L1 {free} B minus {RING_L1_MARGIN} B margin"
        )

    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([B, R, HV * V]), out_dtype, ttnn.TILE_LAYOUT, device, mc)
    ones = gdn_verify._ones(device)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in plan])

    fcbs = [
        ttnn.CBDescriptor(
            total_size=ftiles[n] * tile_bytes(ffmt[n]),
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB[n], data_format=ffmt[n], page_size=tile_bytes(ffmt[n]))
            ],
        )
        for n in CB
    ]

    gate_t, w_t = (gate, norm_weight) if gnorm else (ones, ones)
    ew = esz[w_t.dtype] if gnorm else 4

    def acc(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rct = [kt, vt, R, int(gdn_verify.FAST_POISON), esz[x.dtype], esz[a.dtype], esz[b.dtype], esz[ffmt["gg"]], ew]
    for t in (x, a, b, gate_t, ones, w_t):
        rct += acc(t)
    if fold:
        rct += acc(packed_taps)
    if use_gt:
        rct += acc(gate_tensor)

    wct = [kt, vt, R, int(gdn_verify.FAST_POISON), esz[x.dtype], esz[out_dtype], eff_ring, ring_slots]
    wct += acc(o) + acc(state0) + acc(ctrl)
    if fold:
        wct += acc(conv_states[0])

    def per_head(h0, nh):
        if not (raw and not use_gt):
            return []
        out = []
        for bh in range(h0, h0 + nh):
            out += [f32_bits(dt_bias[bh % HV]), f32_bits(a_neg[bh % HV])]
        return out + [0] * 2 * (nh_max - nh)

    s_addrs = [st.buffer_address() for st in state_ring]
    cs_addrs = [cs.buffer_address() for cs in conv_states] if fold else []

    frd, fwr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for ci, (c, h0, nh) in enumerate(plan):
        frd[c.x][c.y] = [
            h0, nh, H, HV, gdn_verify._pitch(x), *cols,
            gdn_verify._pitch(a), a_col, gdn_verify._pitch(b), b_col, int(gnorm),
            gdn_verify._pitch(gate_t) if gnorm else 0, gate_col,
            x.buffer_address(), a.buffer_address(), b.buffer_address(),
            gate_t.buffer_address(), ones.buffer_address(), w_t.buffer_address(),
            int(raw), align,
            fast_off["a"], fast_off["b"], fast_off["x"], fast_off["g"], fast_off["w"], fast_off["vg"],
            *([conv_ct, packed_taps.buffer_address(), 5 * ci, fast_off["cs"]] if fold else []),
            *([gate_tensor.buffer_address(), fast_off["gp"]] if use_gt else per_head(h0, nh)),
        ]
        fwr[c.x][c.y] = [
            h0, nh, HV, o.buffer_address(), ctrl.buffer_address(), int(gnorm), align,
            fast_off["stage"], fast_off["ctrl"],
            *s_addrs,
            *(
                [H, *cols, 0, conv_ct, fast_off["cs"], fast_off["x"], fast_off["cs_out"], *cs_addrs]
                if fold
                else []
            ),
        ]
        cp[c.x][c.y] = [
            nh,
            f32_bits(scale),
            f32_bits(gdn_scan.EPS),
            f32_bits(norm_eps),
            f32_bits(1.0 / V),
        ]

    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    utd = list(gdn_verify.UNPACK_TO_DEST)
    if f32s:
        if f32s == 1:
            utd[CB["t16"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if gdn_verify.DST >= 4:
            utd[CB["t1a"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if state0.dtype == ttnn.float32:
            utd[CB["S0"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
            utd[CB["Sc"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = utd

    compute_ct = [
        kt,
        vt,
        int(raw),
        R,
        kv,
        int(gnorm),
        gdn_verify.DST,
        nh_max,
        f32_bits(clip) if clip else 0,
        gdn_verify.item_iter(min(TILE // R, nh_max) * R) if gdn_verify.NARROW else 0,
        0,  # ssm = 0
        0,  # ssm_floor = 0
        f32s,
    ]
    use_cold_os = gdn_verify.cold_os_enabled(R, nh_max) if cold_os is None else bool(cold_os)
    rdef = "#define TK_ENABLE_CB_STORE_READBACK 1\n"
    wdef = ""
    cdef = f"#define GATE_SIGMOID {int(gate_sigmoid)}\n"
    if use_cold_os:
        cdef += "#define GDN_VF_COLD_OS 1\n"
    if fold:
        rdef += f"#define GDN_FOLD 1\n#define GDN_FOLD_WP {ftiles['qg']}\n#define GDN_FOLD_WT {ftiles['kg']}\n"
        wdef += "#define GDN_FOLD 1\n"
        cdef += (
            f"#define GDN_FOLD 1\n#define GDN_FOLD_WP {ftiles['qg']}\n#define GDN_FOLD_WT {ftiles['kg']}\n"
            f"#define GDN_FOLD_BIAS {int(conv_bias is not None)}\n"
        )
    if use_gt:
        rdef += f"#define GDN_GATE_TENSOR 1\n#define GDN_GP_STRIDE {gp_stride}\n#define GDN_GP_BYTES {gp_bytes}\n"
    if f32s and gdn_verify.DN_INP32:
        cdef += gdn_verify.SSM_DEFINES
    if f32s:
        cdef += gdn_verify.F32S_DEFINES

    program = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=rdef + gdn_verify.source("gdn_fast_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=rct,
                runtime_args=frd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=wdef + load_cpp("bh_gdn_ring_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=wct,
                runtime_args=fwr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=cdef + gdn_verify.source("gdn_verify_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=compute_ct,
                runtime_args=cp,
                config=ccfg,
            ),
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=k, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0)
            for k in (0, 1)
        ],
        cbs=fcbs,
    )

    io = [x, a, b, ones] + ([gate, norm_weight] if gnorm else [])
    if fold:
        io += [packed_taps, *conv_states]
    if use_gt:
        io.append(gate_tensor)
    io += [*state_ring, ctrl, o]
    seen = set()
    io = [t for t in io if not (id(t) in seen or seen.add(id(t)))]
    ttnn.generic_op(io, program)
    return o
