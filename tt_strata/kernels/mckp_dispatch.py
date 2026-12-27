# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Choose an MCKP workload for each program shape in a loaded runner."""

from dataclasses import dataclass, field
import os

STOCK = 0
FAST_UNPACK = 1
COALESCE = 2
FAST_PAIRED = FAST_UNPACK | COALESCE

OPT_IN_RUNNERS = {
    ("glm53", "ep", 4), ("glm53", "tp4_i", 4),
    ("intellect4", "ep", 4), ("intellect4", "tp4_i", 4),
    ("nemochonk_flash", "tp4_i", 4),
}
DEFAULT_FAST_MCKP_DEQUANT = "0"  # Flip after the four-chip qualification.
_NEXT_MODE = {FAST_PAIRED: FAST_UNPACK, FAST_UNPACK: STOCK}
_MODE_NAME = {STOCK: "stock", FAST_UNPACK: "16 pages", FAST_PAIRED: "32 pages"}


class RetryMckpTrace(RuntimeError):
    """Release this recording and warm the new program before recapturing."""


@dataclass(slots=True)
class _Choice:
    mode: int
    checked: bool = False
    refusals: list[str] = field(default_factory=list)


class ModeSelector:
    def __init__(self, runner, sharding, chips):
        self.runner = runner
        self.sharding = sharding
        self.listed = (runner, sharding, chips) in OPT_IN_RUNNERS
        switch = os.environ.get("STRATA_FAST_MCKP_DEQUANT", DEFAULT_FAST_MCKP_DEQUANT)
        if self.listed and switch not in ("0", "1"):
            raise ValueError(f"STRATA_FAST_MCKP_DEQUANT must be 0 or 1, got {switch!r}")
        self.enabled = self.listed and switch == "1"
        self.choices = {}
        self.reported_stock = set()

    def attach(self, packed):
        if not self.listed:
            return
        packed["fast_mckp_runner"] = self.runner
        reason = "switch=0" if not self.enabled else "BFP4-only pack" if packed.get("is_bfp4_only") else None
        if reason is None:
            packed["fast_mckp_selector"] = self
        elif reason not in self.reported_stock:
            print(f"[strata mckp {self.runner}] mode=0 (stock), {reason}", flush=True)
            self.reported_stock.add(reason)


def configure(packed, runner, *, selector=None):
    if selector is None:
        selector = ModeSelector(runner, packed.get("sharding", "ep"), packed.get("chips", 1))
    selector.attach(packed)


def compute_source(source, mode):
    if mode == STOCK:
        return source
    role, sep, body = source.partition("\n")
    return f"{role}{sep}#define STRATA_MCKP_FAST 1\n{body}"


def compute_args(args, mode):
    return args if mode == STOCK else [*args, mode]


def _capacity_failure(error):
    # The v0.83.0 validator reports separate budgets in compile_and_allocate
    # and finalize_offsets. Propagate errors from compilation and execution.
    for line in str(error).splitlines():
        if "too large for kernel config buffer" in line:
            return f"linked program configuration: {line.strip()}"
        if ("clash with L1 buffers" in line or "clash with ServiceCoreManager-allocated" in line
                or "beyond max L1 size" in line):
            return f"contiguous worker L1: {line.strip()}"
    return None


def _prepare(tensors, program):
    import ttnn

    output = tensors[-1]
    topology = output.tensor_topology()
    # In Metal 0.83 slow dispatch, the queue launches a physical device first.
    # Reusing a workload prepared for the mesh there raises unordered_map::at.
    # Give this probe a distinct cache entry by repeating an input handle. The
    # program, its current buffers, and the output slot are the same.
    probe_tensors = [tensors[0], *tensors] if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1" else tensors
    try:
        ttnn.experimental.prepare_generic_op(probe_tensors, program)
    finally:
        output.update_tensor_topology(topology)


def launch(packed, shape, reduction_tiles, tensors, build_program, *, batched=False):
    import ttnn

    selector = packed.get("fast_mckp_selector")
    # TP4_I qualifies the row kernels. The batched kernels have different
    # bucket counts and live workspaces when every rank owns every expert.
    if selector is None or (batched and selector.sharding == "tp4_i"):
        ttnn.generic_op(tensors, build_program(STOCK))
        return

    choice = selector.choices.get(shape)
    if choice is None:
        choice = selector.choices[shape] = _Choice(FAST_PAIRED if reduction_tiles >= 32 else FAST_UNPACK)
    device = tensors[-1].device()
    operation = shape[0]
    while True:
        if not choice.checked and ttnn.is_trace_capture_active(device):
            raise RetryMckpTrace(f"{operation} mode {choice.mode} needs an eager launch before capture")
        program = build_program(choice.mode)
        try:
            if not choice.checked and choice.mode != STOCK:
                # The first opt-in launch checks live CB regions across the mesh
                # and the separate linked configuration after allocating the IO.
                _prepare(tensors, program)
            # Metal still checks the live allocation at enqueue. Capture only
            # uses warmed programs and replays keep the dispatch mode recorded.
            ttnn.generic_op(tensors, program)
        except RuntimeError as error:
            reason = _capacity_failure(error)
            if reason is None:
                raise
            choice.refusals.append(f"mode {choice.mode}: {reason}")
            if choice.mode == STOCK:
                detail = " | ".join(choice.refusals)
                raise RuntimeError(f"Strata {operation} cannot fit on the mesh before launch. {detail}") from error
            choice.mode = _NEXT_MODE[choice.mode]
            choice.checked = False
        else:
            if not choice.checked:
                choice.checked = True
                reason = " | ".join(choice.refusals) or (
                    "reduction under 32 tiles" if reduction_tiles < 32 else "both budgets fit"
                )
                print(f"[strata mckp {selector.runner}] {operation} input={tuple(tensors[0].shape)} "
                      f"mode={choice.mode} ({_MODE_NAME[choice.mode]}), {reason}", flush=True)
            return
