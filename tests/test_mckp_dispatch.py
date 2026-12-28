# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os
import sys
from types import SimpleNamespace

import pytest

from tt_strata.kernels import mckp_dispatch as dispatch


EP4 = dict(sharding="ep", chips=4, routed_codecs={2, 3})
SHAPE = ("decode", 128)
L1_ERROR = "Statically allocated circular buffers clash with L1 buffers"
CONFIG_ERROR = "Program size (70689) too large for kernel config buffer (70688)"


class DeviceTensor:
    shape = (1, 1, 1, 4096)
    placement = "original"

    def device(self):
        return self

    def tensor_topology(self):
        return self.placement

    def update_tensor_topology(self, placement):
        self.placement = placement


def build(mode):
    return SimpleNamespace(mode=mode)


def configure(packed, runner):
    selector = dispatch.ModeSelector(runner, packed["sharding"], packed["chips"])
    dispatch.configure(packed, runner, selector=selector)
    return selector


@pytest.fixture
def calls(monkeypatch):
    state = SimpleNamespace(capture=False, prepares=[], prepare_inputs=[], launches=[], pre_fail={}, launch_fail={})

    def prepare(tensors, program):
        state.prepares.append(program.mode)
        state.prepare_inputs.append(tensors)
        tensors[-1].placement = "merged"
        if program.mode in state.pre_fail:
            raise RuntimeError(state.pre_fail[program.mode])

    def enqueue(tensors, program):
        assert tensors[-1].placement == "original"
        if program.mode in state.launch_fail:
            tensors[-1].placement = "mutated by enqueue"
            raise RuntimeError(state.launch_fail[program.mode])
        state.launches.append(program.mode)

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(
        experimental=SimpleNamespace(prepare_generic_op=prepare), generic_op=enqueue,
        is_trace_capture_active=lambda _: state.capture,
    ))
    return state


def test_normal_stock_paths_never_prepare(monkeypatch, calls, capsys):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    for sharding in ("ep", "tp4_i"):
        packed = dict(EP4, sharding=sharding)
        selector = dispatch.ModeSelector("glm53", sharding, 4, default=True)
        dispatch.configure(packed, "glm53", selector=selector)
        dispatch.launch(packed, SHAPE, 128, [DeviceTensor(), DeviceTensor()], build)
    assert capsys.readouterr().out.count("mode=0") == 2
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    packed = dict(EP4)
    configure(packed, "deepseek_v41")
    dispatch.launch(packed, SHAPE, 128, [DeviceTensor(), DeviceTensor()], build)
    assert capsys.readouterr().out == ""
    for runner, fields in (("intellect4", dict(EP4, is_bfp4_only=True)),
                           ("nemochonk_flash", dict(EP4)), ("intellect4", dict(EP4, chips=2))):
        configure(fields, runner)
        dispatch.launch(fields, SHAPE, 128, [DeviceTensor(), DeviceTensor()], build)
    assert calls.prepares == []
    assert calls.launches == [0] * 6


@pytest.mark.parametrize("runner,tiles,mode", [("glm53", 16, 1), ("intellect4", 16, 1), ("nemochonk_flash", 56, 3)])
def test_tp4i_qualifies_row_kernels_without_preparing_batched(monkeypatch, calls, runner, tiles, mode):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    monkeypatch.delenv("STRATA_SPLIT_PROMPT_FAST", raising=False)
    packed = dict(EP4, sharding="tp4_i")
    configure(packed, runner)
    tensors = [DeviceTensor(), DeviceTensor()]
    dispatch.launch(packed, SHAPE, tiles, tensors, build, batched=True)
    assert calls.launches == [0] and calls.prepares == []
    dispatch.launch(packed, SHAPE, tiles, tensors, build)
    dispatch.launch(packed, SHAPE, tiles, tensors, build)
    assert calls.launches == [0, mode, mode] and calls.prepares == [mode]


@pytest.mark.parametrize("runner,tiles,mode", [("glm53", 16, 1), ("glm53", 128, 3), ("nemochonk_flash", 56, 3)])
def test_split_prompt_fast_enables_batched_tp4i_and_validates_switch(monkeypatch, calls, runner, tiles, mode):
    for unset in (None, ""):
        if unset is None:
            monkeypatch.delenv("STRATA_SPLIT_PROMPT_FAST", raising=False)
        else:
            monkeypatch.setenv("STRATA_SPLIT_PROMPT_FAST", unset)
        assert not dispatch.split_prompt_fast()
    for invalid in ("true", "2", "1 ", "-1"):
        monkeypatch.setenv("STRATA_SPLIT_PROMPT_FAST", invalid)
        with pytest.raises(ValueError, match="STRATA_SPLIT_PROMPT_FAST must be 0 or 1"):
            dispatch.split_prompt_fast()

    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    monkeypatch.setenv("STRATA_SPLIT_PROMPT_FAST", "1")
    packed = dict(EP4, sharding="tp4_i")
    configure(packed, runner)
    tensors = [DeviceTensor(), DeviceTensor()]
    dispatch.launch(packed, SHAPE, tiles, tensors, build, batched=True)
    dispatch.launch(packed, SHAPE, tiles, tensors, build, batched=True)
    assert calls.prepares == [mode] and calls.launches == [mode, mode]


def test_reads_switch_on_load_and_checks_each_shape_once(monkeypatch, calls, capsys):
    for invalid in ("true", "3", "1 ", "-1"):
        monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", invalid)
        with pytest.raises(ValueError, match="must be 0 or 1"):
            configure(dict(EP4), "intellect4")
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    selector = dispatch.ModeSelector("intellect4", "ep", 4)
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    tensors = [DeviceTensor(), DeviceTensor()]
    for _ in range(2):
        packed = dict(EP4)
        dispatch.configure(packed, "intellect4", selector=selector)
        dispatch.launch(packed, SHAPE, 32, tensors, build)
        dispatch.launch(packed, ("other shape",), 31, tensors, build)
    assert calls.prepares == [3, 1]
    assert calls.launches == [3, 1, 3, 1]
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_linked_configuration_fallback_and_unrelated_error(monkeypatch, calls):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    packed = dict(EP4)
    configure(packed, "glm53")
    tensors = [DeviceTensor(), DeviceTensor()]
    calls.pre_fail = {3: CONFIG_ERROR, 1: CONFIG_ERROR}
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    assert calls.prepares == [3, 1]
    assert calls.launches == [0, 0]
    calls.pre_fail[3] = "compiler emitted an unrelated diagnostic"
    with pytest.raises(RuntimeError, match="unrelated diagnostic"):
        dispatch.launch(packed, ("other shape",), 128, tensors, build)
    assert calls.launches == [0, 0]


@pytest.mark.parametrize("stock_error", [L1_ERROR, "stock enqueue failed"], ids=["capacity", "runtime"])
def test_failed_eager_stock_enqueue_discards_choice(monkeypatch, calls, capsys, stock_error):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    packed = dict(EP4)
    selector = configure(packed, "glm53")
    calls.pre_fail = {3: CONFIG_ERROR, 1: L1_ERROR}
    calls.launch_fail[0] = stock_error

    with pytest.raises(RuntimeError, match=stock_error) as exc:
        dispatch.launch(packed, SHAPE, 128, [DeviceTensor(), DeviceTensor()], build)
    if stock_error == L1_ERROR:
        assert "mode 0: contiguous worker L1" in str(exc.value)
    assert SHAPE not in selector.choices
    assert capsys.readouterr().out == ""

    calls.launch_fail.clear()
    tensors = [DeviceTensor(), DeviceTensor()]
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    assert calls.prepares == [3, 1, 3, 1] and calls.launches == [0, 0]
    choice = selector.choices[SHAPE]
    assert choice.mode == 0 and choice.checked
    assert len(choice.refusals) == 2
    log = capsys.readouterr().out
    assert log.count("mode=0 (stock)") == 1 and "mode 0:" not in log


def test_capture_defers_downgrade_until_eager(monkeypatch, calls, capsys):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    packed = dict(EP4)
    configure(packed, "intellect4")
    tensors = [DeviceTensor(), DeviceTensor()]
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    calls.capture = True
    calls.launch_fail = {3: L1_ERROR}
    with pytest.raises(dispatch.RetryMckpTrace):
        dispatch.launch(packed, SHAPE, 128, tensors, build)
    assert calls.prepares == [3]
    assert tensors[-1].placement == "original"
    calls.capture = False
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    calls.capture = True
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    assert calls.prepares == [3, 1]
    assert calls.launches == [3, 1, 1]
    assert "contiguous worker L1" in capsys.readouterr().out


@pytest.mark.parametrize("switch", [None, ""])
def test_unset_switch_uses_the_hosts_default(monkeypatch, switch):
    if switch is None:
        monkeypatch.delenv("STRATA_FAST_MCKP_DEQUANT", raising=False)
    else:
        monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", switch)
    assert dispatch.ModeSelector("glm53", "ep", 4, default=True).enabled
    assert not dispatch.ModeSelector("intellect4", "ep", 4).enabled


@pytest.mark.parametrize("codecs", [None, {0}, {1}, {4}, {0, 4}])
def test_packs_without_fast_codecs_use_stock(monkeypatch, calls, codecs):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    packed = dict(EP4)
    if codecs is None:
        del packed["routed_codecs"]
    else:
        packed["routed_codecs"] = codecs
    configure(packed, "glm53")
    dispatch.launch(packed, SHAPE, 128, [DeviceTensor(), DeviceTensor()], build)
    assert calls.prepares == [] and calls.launches == [0]


def test_eager_retry_restores_topology_after_enqueue_failure(monkeypatch, calls):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    packed = dict(EP4)
    configure(packed, "glm53")
    tensors = [DeviceTensor(), DeviceTensor()]
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    calls.launch_fail[3] = L1_ERROR
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    assert tensors[-1].placement == "original"
    assert calls.prepares == [3, 1] and calls.launches == [3, 1]


def test_slow_dispatch_probe_keeps_enqueue_arguments_and_topology(monkeypatch, calls):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    monkeypatch.setenv("TT_METAL_SLOW_DISPATCH_MODE", "1")
    packed = dict(EP4)
    configure(packed, "glm53")
    tensors = [DeviceTensor(), DeviceTensor()]
    dispatch.launch(packed, SHAPE, 128, tensors, build)
    assert calls.prepare_inputs == [[tensors[0], *tensors]]
    assert tensors[-1].placement == "original" and calls.launches == [3]


def test_compressed_decode_retries_after_a_mode_change(monkeypatch):
    from tt_strata.runners.compressed_decode import CompressedDecode

    released = []
    fake_ttnn = SimpleNamespace(is_trace_capture_active=lambda _: False,
                               synchronize_device=lambda *a, **kw: None,
                               release_trace=lambda dev, trace_id: released.append(trace_id))
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    host = SimpleNamespace(dev=object(), TRACE_NAME="test")
    trace = CompressedDecode(host, window=128, width=32, rates={})
    trace.inputs[()] = object()
    trace.run = lambda tok, pos: tok + 1
    trace.replay = lambda tok, pos: tok + 1

    def record(caps):
        trace.traces[caps] = len(released)
        if not released:
            raise dispatch.RetryMckpTrace("warm the smaller program")

    trace._record = record
    assert trace.step(1, 512, None) == 2
    assert released == [0] and not trace.traces and not trace._trace_failed
    assert trace.step(2, 513, None) == 3
    assert trace.traces == {(): 1}
    assert trace.step(3, 514, None) == 4
    assert not trace._trace_failed


def test_live_l1_edges_on_blackhole_simulator(monkeypatch):
    target = os.environ.get("TT_METAL_SIMULATOR", "").rsplit("/", 1)[-1]
    chips = {"libttsim_bh.so": 1, "libttsim_bh_x4.so": 4}.get(target)
    if chips is None:
        pytest.skip("requires Blackhole ttsim")
    import ttnn

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, chips), l1_small_size=24576, trace_region_size=0)
    mesh.enable_program_cache()
    footprints = {3: 1_316_864, 1: 1_299_456, 0: 1_299_456}
    seen = []
    enqueue = ttnn.generic_op

    def observed(tensors, program):
        enqueue(tensors, program)
        seen.append(program.cbs[0].total_size)

    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    monkeypatch.setattr(ttnn, "generic_op", observed)
    try:
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        alignment = max(ttnn.device.get_l1_alignment(), ttnn.device.get_dram_alignment())
        core = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        dram = [ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, 32, 32)), ttnn.bfloat16,
                ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]

        def build(mode):
            args = ttnn.RuntimeArgs()
            args[0][0] = []
            return ttnn.ProgramDescriptor(kernels=[ttnn.KernelDescriptor(
                kernel_source=f"// mode {mode}\nvoid kernel_main() {{}}", core_ranges=cores,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, compile_time_args=[],
                runtime_args=args, config=ttnn.ReaderConfigDescriptor(),
            )], semaphores=[], cbs=[ttnn.CBDescriptor(total_size=footprints[mode], core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)])])

        for mode, offset, expected in ((3, alignment, 3), (3, 0, 3), (3, -alignment, 1),
                                        (1, alignment, 1), (1, 0, 1), (1, -alignment, None)):
            gap = footprints[mode] + offset
            used = view.total_bytes_per_bank - gap
            noise = ttnn.allocate_tensor_on_device(ttnn.Shape((1, 1, view.num_banks, used // 2)),
                                                   ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
            try:
                packed = dict(EP4)
                selector = dispatch.ModeSelector("glm53", "ep", 4)
                dispatch.configure(packed, "glm53", selector=selector)
                state = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
                assert min(int(b["address"]) for b in state.block_table if b["allocated"] == "yes") == gap
                if expected is None:
                    before = len(seen)
                    with pytest.raises(RuntimeError, match="contiguous worker L1"):
                        dispatch.launch(packed, ("Muse-sized gate/up",), 32, dram, build)
                    assert len(seen) == before
                else:
                    dispatch.launch(packed, ("Muse-sized gate/up",), 32, dram, build)
                    assert seen[-1] == footprints[expected]
            finally:
                ttnn.deallocate(noise)
    finally:
        ttnn.close_mesh_device(mesh)
