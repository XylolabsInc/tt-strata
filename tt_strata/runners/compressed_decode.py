# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Fixed inputs and trace lifecycle for paged, compressed attention."""

from contextlib import contextmanager
import math
import os
from types import SimpleNamespace

import torch

from tt_strata.kernels.mckp_dispatch import RetryMckpTrace

from . import server_stop, server_warmup
from .prompt_pieces import TILE, groups_capacity, groups_mask, pages_from, prompt_lengths, window_mask, window_span
from .trace_stats import out_of_dram, trace_stats


_MCKP_CAPTURE_ATTEMPTS = 5  # Gate/up and down can each downgrade twice before a capture succeeds.
_MCKP_PARITY_ROUNDS = 3  # Each round has two decode steps, leaving a round for replay after four downgrades.


def window_pages(max_seq, window, trace):
    _, span, lead = window_span(0, 1, window)
    pages = math.ceil(max_seq / TILE) + lead // TILE + 1
    step = span // TILE if trace else 1
    return math.ceil(pages / step) * step


def prepare_tables(attn, rate=0, *, piece: int | None = None):
    """The page tables of every prompt piece, before a trace is recorded: a later allocation could be overwritten by a replay."""
    if piece is None:
        piece = prompt_lengths()[-1]
    _, _, lead = window_span(0, 1, attn.window)
    for start in range(0, attn.max_seq, piece):
        pages_from(attn, "window", attn.n_kv_pages, start + lead, attn.dev, attn.chips)
        if 0 < rate <= TILE // 2:
            pages_from(attn, "groups", attn.n_comp_pages, start // rate, attn.dev, attn.chips)


def write_row(pages, table, shard, row, index):
    import ttnn

    sharded = ttnn.interleaved_to_sharded(row, shard)
    ttnn.experimental.paged_update_cache(pages, sharded, update_idxs_tensor=index, page_table=table)
    ttnn.deallocate(sharded)


def rope_rows(cos, sin, pos):
    import ttnn

    return tuple(ttnn.unsqueeze_to_4D(ttnn.embedding(pos, table, layout=ttnn.TILE_LAYOUT)) for table in (cos, sin))


def read_window(attn, decode):
    import ttnn

    rows = attn.n_kv_pages * TILE
    kv = ttnn.reshape(attn.kv_pages, (1, 1, rows, attn.D))
    return ttnn.slice(kv, decode.first, decode.end, slice_dim=2, num_devices=rows // decode.span)


def pool_group(kv, gates):
    import ttnn

    gt = ttnn.transpose(gates, 2, 3); ttnn.deallocate(gates)
    probs = ttnn.softmax(gt, dim=3); ttnn.deallocate(gt)
    w = ttnn.transpose(probs, 2, 3); ttnn.deallocate(probs)
    prod = ttnn.multiply(kv, w); ttnn.deallocate(kv); ttnn.deallocate(w)
    out = ttnn.sum(prod, dim=2, keepdim=True); ttnn.deallocate(prod)
    return out


class CompressedTail:
    """One group of projected rows, or an alternating pair for overlap."""

    def __init__(self, attn, rate, width, *, overlap=False):
        import ttnn
        from tensix_runner import ops
        from .bh_tp4_ops import rep_kw

        self.dev, self.chips = attn.dev, attn.chips
        self.rate, self.width, self.overlap = rate, width, overlap
        self.rows = math.ceil(rate * (2 if overlap else 1) / TILE) * TILE
        kw = dict(device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **rep_kw(self.dev, self.chips))
        self.pages = tuple(
            ttnn.from_torch(torch.zeros(self.rows // TILE, 1, TILE, width, dtype=torch.bfloat16),
                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, **kw)
            for _ in range(2)
        )
        self.table = ttnn.from_torch(torch.arange(self.rows // TILE, dtype=torch.int32)[None, :],
                                     dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, **kw)
        self.shard = ttnn.create_sharded_memory_config(
            shape=(TILE, width), core_grid=ops.user_grid(self.dev, 1),
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def seed(self, keys, gates, stop):
        import ttnn
        from .bh_tp4_ops import rep_kw

        period = self.rate * (2 if self.overlap else 1)
        for pos, k, g in zip(range(stop - len(keys), stop), keys, gates):
            index = ttnn.from_torch(torch.tensor([pos % period], dtype=torch.int32),
                                   dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
                                   **rep_kw(self.dev, self.chips))
            for page, row in zip(self.pages, (k, g)):
                tile = ttnn.to_layout(row, ttnn.TILE_LAYOUT)
                write_row(page, self.table, self.shard, tile, index)
                ttnn.deallocate(tile)
            ttnn.deallocate(index)

    def update_pool(self, key, gate, group, ape=None, *, row_io=False):
        import ttnn
        from ..kernels.bh_compressed import update_pool

        pooled = update_pool(self, key, gate, group, ape, **({"row_io": True} if row_io else {}))
        ttnn.deallocate(key)
        ttnn.deallocate(gate)
        return pooled

    def update(self, key, gate, group):
        import ttnn

        for page, row in zip(self.pages, (key, gate)):
            write_row(page, self.table, self.shard, row, group.tail_row)
            ttnn.deallocate(row)
        return tuple(ttnn.reshape(page, (1, 1, self.rows, self.width)) for page in self.pages)

    def release(self):
        import ttnn

        for t in (*self.pages, self.table):
            ttnn.deallocate(t)


class DecodeInputs:
    def __init__(self, dev, chips, window, width, caps, overlap):
        self.dev, self.chips = dev, chips
        self.window, self.width, self.caps, self.overlap = window, width, caps, overlap
        self.buffers = {}

    def put(self, name, data, *, tiled=False, sharded=False):
        import ttnn
        from .bh_tp4_ops import rep_kw

        dtype = {torch.int32: ttnn.int32, torch.uint32: ttnn.uint32, torch.bfloat16: ttnn.bfloat16}[data.dtype]
        layout = ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT
        mapper = {"mesh_mapper": ttnn.ShardTensorToMesh(self.dev, dim=0)} if sharded else rep_kw(self.dev, self.chips)
        if name not in self.buffers:
            self.buffers[name] = ttnn.from_torch(
                data, dtype=dtype, layout=layout, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **mapper,
            )
        else:
            src = ttnn.from_torch(data, dtype=dtype, layout=layout, **mapper)
            ttnn.copy_host_to_device_tensor(src, self.buffers[name], cq_id=0)
        return self.buffers[name]

    def write(self, pos, *, position_only=False):
        def word(name, value, *, unsigned=False):
            if unsigned:
                return self.put(name, torch.tensor([[value]], dtype=torch.uint32))
            return self.put(name, torch.tensor([value], dtype=torch.int32))

        self.pos = word("rope", pos, unsigned=True)
        if position_only and hasattr(self, "groups"):
            return
        first, self.span, lead = window_span(pos, 1, self.window)
        self.kv_row = word("window write", pos + lead)
        # The v0.83.0 slice reader transfers one BF16 tile's worth of index bytes.
        for name, indices in (("first", [0, 0, first, 0]), ("end", [1, 1, first + self.span, self.width])):
            data = torch.zeros(512, dtype=torch.uint32)
            data[:4] = torch.tensor(indices, dtype=torch.uint32)
            setattr(self, name, self.put(name, data))
        self.window_mask = self.put("window mask", window_mask(pos, 1, 1, self.window), tiled=True)
        self.groups = {}
        for rate, capacity, most in self.caps:
            group, offset = divmod(pos, rate)
            write = group if offset == rate - 1 else most
            inputs = SimpleNamespace(
                capacity=capacity,
                row=word((rate, "group write"), write),
                rope=self.pos if rate == 1 else word((rate, "group rope"), group * rate, unsigned=True),
                mask=self.put((rate, "group mask"), groups_mask(pos, 1, 1, rate, (pos + 1) // rate, capacity), tiled=True),
            )
            if rate > 1:
                base = group % 2 * rate if rate == self.overlap else 0
                inputs.tail_row = word((rate, "tail write"), base + offset)
                if rate == self.overlap:
                    order = list(range(rate - base, 2 * rate - base)) + list(range(base, base + rate))
                    inputs.order = self.put("overlap order", torch.tensor([order], dtype=torch.uint32))
                    inputs.previous = self.put(
                        "previous group", torch.full((1, 1, 1, 1), float(group > 0), dtype=torch.bfloat16), tiled=True,
                    )
            self.groups[rate] = inputs

    def release(self):
        import ttnn

        for tensor in self.buffers.values():
            ttnn.deallocate(tensor)
        self.buffers.clear()


def head_output(host, hidden):
    import ttnn
    from . import bh_tp4_ops as tp4

    if getattr(host, "_read_decode_logits", None) is not None:
        logits = tp4.lm_head_linear(hidden, host.lm_head, host.chips, fidelity="hifi4")
        ttnn.deallocate(hidden)
        return None, logits
    if os.environ.get("STRATA_FAST_HEAD", "1") == "1":
        picked, _ = tp4.lm_head_fast_top1(hidden, host.lm_head, host.chips, fidelity="hifi4")
        if picked is not None:
            if host._decode_trace.warming_head:
                ttnn.deallocate(full_argmax(host, hidden))
            return hidden, picked
    argmax = full_argmax(host, hidden)
    ttnn.deallocate(hidden)
    return None, argmax


def full_argmax(host, hidden):
    import ttnn
    from . import bh_tp4_ops as tp4

    logits = tp4.lm_head_linear(hidden, host.lm_head, host.chips, fidelity="hifi4")
    if int(logits.shape[3]) > host.vocab:
        sliced = ttnn.slice(logits, [0, 0, 0, 0], [1, 1, 1, host.vocab])
        ttnn.deallocate(logits)
        logits = sliced
    token = ttnn.argmax(logits, dim=3)
    ttnn.deallocate(logits)
    return token


def read_head(host, hidden, out):
    import ttnn
    from . import bh_tp4_ops as tp4

    if read_logits := getattr(host, "_read_decode_logits", None):
        return read_logits(out)
    if hidden is not None:
        token = tp4.read_picked_token(out, host.chips)
        if 0 <= token < host.vocab:
            return token
        fallback = full_argmax(host, hidden)
        try:
            return read_head(host, None, fallback)
        finally:
            ttnn.deallocate(fallback)
    token = ttnn.get_device_tensors(out)[0] if host.chips > 1 else out
    return int(ttnn.to_torch(token).reshape(-1)[0].item())


def free_head(output):
    import ttnn

    for tensor in output:
        if tensor is not None:
            ttnn.deallocate(tensor)


class DecodeTraceError(RuntimeError):
    pass


def _log_fallback(name, exc):
    message = str(exc).split("\n", 1)[0] or type(exc).__name__
    print(f"[{name}] TRACE FALLBACK -> EAGER: {message}", flush=True)


class CompressedDecode:
    def __init__(self, host, *, window, width, rates, overlap=0):
        self.host = host
        self.window, self.width, self.rates, self.overlap = window, width, sorted(rates.items()), overlap
        self.inputs, self.outputs, self.traces = {}, {}, {}
        self._trace_failed = False
        self._on_fixed_step = False
        self._trace_replays = 0
        self._mckp_trace_retries = 0
        self.warming_head = False

    def warm_eager(self, steps):
        what, step = next(steps)

        def first():
            self.warming_head = True
            try:
                step()
            finally:
                self.warming_head = False

        yield what, first
        yield from steps

    def key(self, pos):
        return tuple((r, groups_capacity(pos + 1, r, most), most) for r, most in self.rates)

    def _write(self, tok, pos, inputs):
        if getattr(self.host, "fast_decode", False):
            inputs.write(pos, position_only=True)
        else:
            inputs.write(pos)
        self.host._write_decode_token(inputs, tok, pos)

    def begin_prompt(self):
        """Drop the traces before a prompt allocates anything: a replay writes to addresses that are free again by now."""
        self.forget()
        self._on_fixed_step = False
        if self._trace_failed and self.inputs:
            self.release()

    def step(self, tok, pos, eager):
        """One decode step. Records a trace at the first step of an answer and at each larger cache, and replays it after."""
        if not self.inputs:
            return eager(tok, pos)
        if self.key(pos) in self.traces:
            return self.replay(tok, pos)
        if self._trace_failed and not self._on_fixed_step:
            return eager(tok, pos)
        # From here to the end of the answer the fixed buffers hold the open groups, so `eager` can't take over any more.
        self._on_fixed_step = True
        self.forget()
        token = self.run(tok, pos)
        if not self._trace_failed:
            try:
                self._record_or_retry(self.key(pos))
            except Exception as exc:
                self._trace_failed = True
                _log_fallback(self.host.TRACE_NAME, exc)
                import ttnn

                if ttnn.is_trace_capture_active(self.host.dev):
                    raise DecodeTraceError from exc
                self.forget()
        return token

    def _record_or_retry(self, caps):
        try:
            self._record(caps)
        except RetryMckpTrace as exc:
            import ttnn

            if ttnn.is_trace_capture_active(self.host.dev):
                raise DecodeTraceError("failed to close the MCKP recording") from exc
            self.forget()
            self._mckp_trace_retries += 1
            # The eager step already produced the token. The next step runs
            # eagerly to warm the pending mode before recording it.
            return False
        return True

    def _record(self, caps):
        """Record the step whose kernels a run has just built. Recording computes nothing."""
        import ttnn

        dev = self.host.dev
        ttnn.synchronize_device(dev, cq_id=0)
        dev.set_program_cache_misses_allowed(False)
        try:
            with server_stop.finish_capture_on_sigterm():
                tid = self.traces[caps] = ttnn.begin_trace_capture(dev, cq_id=0)
                try:
                    self.outputs[caps] = self.host._decode_body(self.inputs[caps])
                finally:
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
        finally:
            dev.set_program_cache_misses_allowed(True)

    def forget(self):
        """Release the traces and their outputs. Inputs and tails keep their buffers."""
        import ttnn

        try:
            if self.traces:
                ttnn.synchronize_device(self.host.dev, cq_id=0)
            for tid in self.traces.values():
                ttnn.release_trace(self.host.dev, tid)
        except Exception as exc:
            raise DecodeTraceError("failed to release the decode trace") from exc
        self.traces.clear()
        for out in self.outputs.values():
            free_head(out)
        self.outputs.clear()

    def replay(self, tok, pos):
        import ttnn

        caps = self.key(pos)
        try:
            self._write(tok, pos, self.inputs[caps])
            ttnn.execute_trace(self.host.dev, self.traces[caps], cq_id=0, blocking=False)
            token = read_head(self.host, *self.outputs[caps])
        except Exception as exc:
            raise DecodeTraceError("failed to replay the decode trace") from exc
        self._trace_replays += 1
        return token

    def run(self, tok, pos):
        """Run the same device body directly for slow dispatch."""
        inputs = self.inputs[self.key(pos)]
        self._write(tok, pos, inputs)
        output = self.host._decode_body(inputs)
        try:
            return read_head(self.host, *output)
        finally:
            free_head(output)

    def warm(self, *, prefill, reset, eager, record=True):
        import ttnn

        host, dev = self.host, self.host.dev
        if host.max_seq <= 2:
            return
        try:
            host._prepare_decode()
            # Each width occurs in a contiguous interval. Its first position suffices for a dry run.
            reps = {self.key(pos): pos for pos in range(host.max_seq - 1, -1, -1)}
            for caps, pos in reps.items():
                inputs = self.inputs[caps] = DecodeInputs(dev, host.chips, self.window, self.width, caps, self.overlap)
                self._write(1, pos, inputs)
            for caps, pos in reps.items():
                inputs = self.inputs[caps]
                # Again, right before the eager step: a host table such as DeepSeek's Engram looks at the tokens before
                # `pos`, and another width's position just before it may have been written since.
                self._write(1, pos, inputs)
                for _ in range(_MCKP_CAPTURE_ATTEMPTS):
                    out = host._decode_body(inputs)
                    try:
                        if out[0] is not None:
                            ttnn.deallocate(full_argmax(host, out[0]))
                        if record:
                            expected_token = read_head(host, *out)
                    finally:
                        free_head(out)
                    if not record:
                        ttnn.synchronize_device(dev, cq_id=0)
                        break
                    if self._record_or_retry(caps):
                        before = self._trace_replays
                        # Replay the same token and position. The fixed step
                        # overwrites the same cache rows with the same values.
                        replayed_token = self.replay(1, pos)
                        if self._trace_replays != before + 1:
                            raise RuntimeError(f"decode did not replay its trace at warm-up for {caps}")
                        if replayed_token != expected_token:
                            raise RuntimeError(f"replay disagrees with eager decode at warm-up for {caps}")
                        self.forget()
                        break
                else:
                    raise RuntimeError("could not record a fitting decode trace at warm-up")
            if record:
                prompt = [1] * min(3, host.max_seq - 2)
                reset()
                first = eager(prefill(prompt), len(prompt))
                expected = first, eager(first, len(prompt) + 1)
                before = self._trace_replays
                for _ in range(_MCKP_PARITY_ROUNDS):
                    # Recreate both the prefill and its cache after a capture downgrade.
                    self.begin_prompt()
                    reset()
                    retries = self._mckp_trace_retries
                    first = self.step(prefill(prompt), len(prompt), eager)
                    if (first, self.step(first, len(prompt) + 1, eager)) != expected:
                        raise RuntimeError("replay disagrees with eager decode at warm-up")
                    if self._trace_replays > before or self._mckp_trace_retries == retries:
                        break
                if self._trace_replays == before:
                    raise RuntimeError("decode did not replay its trace at warm-up")
        except DecodeTraceError:
            raise
        except Exception as exc:
            if not record:
                raise
            self._trace_failed = True
            _log_fallback(host.TRACE_NAME, exc)
            if ttnn.is_trace_capture_active(dev):
                raise DecodeTraceError from exc
            try:
                self.release()
            except Exception as cleanup_error:
                raise DecodeTraceError from cleanup_error
        finally:
            if record:
                self._trace_replays = 0
        self.begin_prompt()
        reset()

    def release(self):
        self.forget()
        for inputs in self.inputs.values():
            inputs.release()
        self.inputs.clear()
        self.host._release_decode()

    def stats(self, before):
        stats = trace_stats(self, self.host.use_trace)
        stats["trace_replays"] -= before
        stats["trace"] = stats["trace_replays"] > 0
        return stats


@contextmanager
def warmed_model(load, open_device, *, chips, trace_region, requested, warm):
    import ttnn
    from .bh_tp4_ops import close_device

    for record in (True, False) if requested else (False,):
        dev = host = None

        def release():
            if host is not None and record and not ttnn.is_trace_capture_active(dev):
                host._decode_trace.release()

        try:
            try:
                dev = open_device(trace_region if record else 0)
                if record:
                    dev.enable_program_cache()
                host = load(dev, record)
                host.use_trace = requested
                host._decode_trace._trace_failed = requested and not record
                if warm or record:
                    server_warmup.warm_up(host.warm_up_steps())
            except RuntimeError as exc:
                if not record or not (isinstance(exc, DecodeTraceError) or out_of_dram(exc)):
                    raise
                if dev is not None:
                    failed_device, dev = dev, None
                    if not close_device(failed_device, chips):
                        raise
                if not isinstance(exc, DecodeTraceError):
                    _log_fallback("trace", exc)
                continue
            try:
                yield host
            except DecodeTraceError:
                host = None  # Close the queue without submitting work to it.
                raise
            return
        finally:
            if dev is not None:
                close_device(dev, chips, release)
