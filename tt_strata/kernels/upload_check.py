# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check the weights in device memory while a model is loaded.

A bit that flips on the way to a chip changes every answer until the next start, without an error. Here every upload is
summed by the chips themselves, all at once, so only a few bytes per tensor come back over PCIe. Raw bytes must match the
host's tensor. TT-NN converts the other types while it sends them, so these are sent twice and both must be equal.
The upload itself stays the same call as without the check. STRATA_CHECK_UPLOADS=0 turns the check off.

The line at the end names one hash over all sums. Two starts with the same store and settings must show the same one, so
it also tells when a file was read or repacked wrongly before the upload.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import wraps
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import weight_sums
from ._source import load_cpp, path_in_use

SMALL = 1 << 20        # bytes per chip; below this, reading the tensor back is quicker than a program
CHUNK = 16384          # bytes per half of a reading buffer
RESULT = 64
ATTEMPTS = 4
_WORDS = 4096


def word_sums(data, start: int, stop: int) -> tuple[int, int]:
    """The kernel's two sums over bytes [start, stop): sum(w[i]) and sum((n - i) * w[i]), modulo 2^32."""
    w = np.frombuffer(data, dtype="<u4", count=(stop - start) // 4, offset=start)
    a = b = 0
    for at in range(0, len(w), _WORDS * 256):  # small enough for the processor's cache
        part = w[at:at + _WORDS * 256]
        n, rows = len(part), len(part) // _WORDS
        pa = pb = 0
        if rows:
            block = part[:rows * _WORDS].reshape(rows, _WORDS)
            lines, columns = block.sum(1, dtype=np.uint32), block.sum(0, dtype=np.uint32)
            pa = int(lines.sum(dtype=np.uint32))
            pb = int((lines.astype(np.uint64) * (n - np.arange(1, rows + 1, dtype=np.uint64) * _WORDS)).sum())
            pb += int((columns.astype(np.uint64) * np.arange(_WORDS, 0, -1, dtype=np.uint64)).sum())
        tail = part[rows * _WORDS:]
        if len(tail):
            pa += int(tail.sum(dtype=np.uint64))
            pb += int((tail.astype(np.uint64) * np.arange(len(tail), 0, -1, dtype=np.uint64)).sum())
        b = (b + a * n + pb) & 0xFFFFFFFF
        a = (a + pa) & 0xFFFFFFFF
    return a, b


def split(pages: int, parts: int) -> list[tuple[int, int]]:
    """Consecutive (first page, number of pages) for every processor."""
    each, more = divmod(pages, parts)
    return [(i * each + min(i, more), each + (i < more)) for i in range(parts)]


def flips(got, want, limit: int = 4) -> str:
    """Where two byte strings differ, by 64-bit word."""
    if got.size != want.size:
        return f"{got.size} bytes instead of {want.size}"
    size = got.size // 8 * 8
    a, b = np.frombuffer(got, "<u8", size // 8), np.frombuffer(want, "<u8", size // 8)
    at = np.nonzero(a != b)[0]
    return f"{len(at)} words differ" + "".join(
        f", byte {8 * int(i)}: {int(a[i]):016x} instead of {int(b[i]):016x}" for i in at[:limit])


class UploadCheck:
    def __init__(self, device):
        self.device, self.chips, self.programs = device, device.get_num_devices(), {}
        grid = device.compute_with_storage_grid_size()
        self.cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]
        self.pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))
        self.tensors = self.bytes = self.repaired = 0
        self.seconds, self.digest = 0.0, hashlib.sha256()

    # What the host has -------------------------------------------------------------------------------------------

    def raw_parts(self, source, tensor):
        """The bytes for every chip if the upload is a plain copy of the source, else None."""
        import ttnn

        if source.dtype != torch.uint8 or tensor.dtype != ttnn.uint8 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            return None
        data = source.detach().contiguous()
        if list(tensor.shape) == list(data.shape):
            return [data.reshape(-1).numpy()] * self.chips
        if data.shape[0] == self.chips and list(tensor.shape) == [1, *data.shape[1:]]:
            return [part.reshape(-1).numpy() for part in data]
        if data.shape[0] == self.chips * tensor.shape[0] and list(tensor.shape)[1:] == list(data.shape)[1:]:
            return [part.reshape(-1).numpy() for part in data.chunk(self.chips)]
        return None

    def host_sums(self, parts, tensor):
        ranges, page = self._ranges(tensor), int(tensor.buffer_page_size())
        if ranges is None or parts[0].size != page * int(tensor.buffer_num_pages()):
            return None
        one = all(p is parts[0] for p in parts)
        jobs = [[self.pool.submit(word_sums, p, f * page, (f + n) * page) for f, n in ranges] for p in (parts[:1] if one else parts)]
        rows = [tuple(j.result() for j in row) for row in jobs]
        return tuple(rows * self.chips if one else rows)

    # What the chips have -----------------------------------------------------------------------------------------

    def _ranges(self, tensor):
        page, pages = int(tensor.buffer_page_size()), int(tensor.buffer_num_pages())
        return None if page * pages < SMALL or page % 32 or page > 65536 else split(pages, 2 * len(self.cores))

    def _program(self, tensor, page: int, out):
        import ttnn

        key = (page, str(tensor.memory_config()), str(tensor.padded_shape))
        if key not in self.programs:
            stride = -(-page // 64) * 64
            per = max(1, CHUNK // stride)
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.cores])
            accessors = [v for t in (tensor, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            size, kernels, cbs = 2 * per * stride + RESULT, [], []
            for cb, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
                cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.uint32, page_size=size)]))
                kernels.append(ttnn.KernelDescriptor(
                    kernel_source=load_cpp("bh_memory_sum.cpp"), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=[cb, page, per, stride, *accessors],
                    runtime_args=ttnn.RuntimeArgs(), config=config))
            self.programs[key] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return self.programs[key]

    def read(self, tensor) -> list[np.ndarray]:
        """Every chip's bytes, over PCIe."""
        import ttnn

        buffer = ttnn.from_device(tensor).host_buffer()
        rows, columns = buffer.shape()
        return [np.from_dlpack(buffer.get_shard(ttnn.MeshCoordinate(r, c))).reshape(-1).view(np.uint8).copy()
                for r in range(rows) for c in range(columns)]

    def chip_sums(self, tensor):
        """The sums over every page of every chip, or None for a small tensor."""
        import ttnn

        ranges = self._ranges(tensor)
        if ranges is None:
            return None
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, len(ranges), RESULT // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG)
        try:
            program = self._program(tensor, int(tensor.buffer_page_size()), out)
            for i, (first, count) in enumerate(ranges):
                x, y = self.cores[i // 2]
                program.kernels[i % 2].runtime_args[x][y] = [tensor.buffer_address(), out.buffer_address(), first, count, i]
            ttnn.generic_op([tensor, out], program)
            return tuple(tuple(map(tuple, r.view("<u4").reshape(len(ranges), -1)[:, :2].tolist())) for r in self.read(out))
        finally:
            ttnn.deallocate(out)

    # Upload ------------------------------------------------------------------------------------------------------

    def _equal(self, tensor, parts, seen):
        found = self.chip_sums(tensor)
        if parts is not None:
            for _ in range(2):  # the host's memory can be wrong for one reading, too
                if found is not None and (want := self.host_sums(parts, tensor)) is not None:
                    if found == want:
                        return found
                    found = self.chip_sums(tensor)
                    continue
                got = self.read(tensor)
                if all(np.array_equal(g, p) for g, p in zip(got, parts, strict=True)):
                    return self._hashes(got)
            return None
        found = found or self._hashes(self.read(tensor))
        if found in seen:
            return found
        seen.append(found)
        return None

    @staticmethod
    def _hashes(data):
        return tuple(hashlib.sha256(d).hexdigest() for d in data)

    def upload(self, send, source):
        """Call `send` until its tensor is right."""
        import ttnn

        def as_bytes(t):
            return t.detach().reshape(-1).view(torch.uint8).numpy()

        def fresh(record):
            data = weight_sums.recover(record)
            self.repaired += 1
            return torch.from_numpy(data.reshape(-1).view(np.uint8)).view(source.dtype).reshape(source.shape)

        record = weight_sums.source_record(as_bytes(source)) if source.is_contiguous() else None
        needs_check = record is not None
        if needs_check and not record[2]:
            sums, _, _, _ = record
            if weight_sums.array_sums(as_bytes(source), len(sums)) != list(sums):
                source = fresh(record)
            needs_check = False

        seen = []
        for attempt in range(1, ATTEMPTS + 1):
            tensor = send(source)
            start = time.monotonic()
            parts = self.raw_parts(source, tensor)
            if needs_check:
                # Preserve the first pin of untouched file-backed mappings.
                # Check the host bytes before accepting or retrying the upload.
                sums, _, _, _ = record
                needs_check = False
                if weight_sums.array_sums(as_bytes(source), len(sums)) != list(sums):
                    ttnn.deallocate(tensor)
                    source = fresh(record)
                    tensor = send(source)
                    parts = self.raw_parts(source, tensor)
            right = self._equal(tensor, parts, seen)
            self.seconds += time.monotonic() - start
            if right:
                self.digest.update(repr(right).encode())
                self.tensors += 1
                self.bytes += int(tensor.buffer_page_size()) * int(tensor.buffer_num_pages()) * self.chips
                return tensor
            what = f"{list(source.shape)} at {tensor.buffer_address():#x}"
            if parts is not None:
                for chip, (got, want) in enumerate(zip(self.read(tensor), parts, strict=True)):
                    if not np.array_equal(got, want):
                        print(f"[upload check] {what}, chip {chip}: {flips(got, want)}", flush=True)
            if parts is not None or attempt > 1:
                self.repaired += 1
                print(f"[upload check] {what} differs from {'the host' if parts is not None else 'the upload before'}, "
                      "sending it again", flush=True)
            ttnn.deallocate(tensor)
        raise weight_sums.WrongWeights(f"no right upload in {ATTEMPTS} attempts: {what}")


def check_files(root: Path, sums: Path, threads: int = 8) -> int:
    """Compare the weights files under `root` with a list from sha256sum. Returns the number of bytes read."""
    rows = [line.split(maxsplit=1) for line in sums.read_text().splitlines() if line.strip()]
    wanted = {name.strip().lstrip("*").removeprefix("./"): digest for digest, name in rows}
    wanted = {name: digest for name, digest in wanted.items() if name.endswith((".bin", ".safetensors"))}
    if not wanted:
        raise ValueError(f"{sums} names no weights file")

    def right(name):
        for _ in range(2):  # a wrong reading of right data is possible, too
            with open(root / name, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == wanted[name]:
                    return True
        return False

    start = time.monotonic()
    with ThreadPoolExecutor(threads) as pool:
        bad = [name for name, ok in zip(wanted, pool.map(right, wanted), strict=True) if not ok]
    if bad:
        raise RuntimeError(f"weights files differ from {sums}: {', '.join(bad)}")
    size = sum((root / name).stat().st_size for name in wanted)
    print(f"[file check] {len(wanted)} files, {size / 2**30:.1f} GiB equal {sums.name}, {time.monotonic() - start:.0f} s", flush=True)
    return size


@contextmanager
def checked_uploads(device):
    """Check every torch tensor that goes to a device through ttnn.from_torch or ttnn.as_tensor inside this block."""
    import ttnn

    if os.environ.get("STRATA_CHECK_UPLOADS", "1") == "0" or hasattr(ttnn.from_torch, "checks_uploads"):
        yield None
        return
    path_in_use("STRATA_CHECK_UPLOADS")
    weight_sums.report()
    check, plain, busy = UploadCheck(device), {n: getattr(ttnn, n) for n in ("from_torch", "as_tensor")}, []

    def checked(make):
        def run(tensor, *args, **kwargs):
            if busy or kwargs.get("device") is None or not isinstance(tensor, torch.Tensor) or kwargs.get("cache_file_name"):
                return make(tensor, *args, **kwargs)
            busy.append(True)  # as_tensor calls from_torch
            try:
                return check.upload(lambda source: make(source, *args, **kwargs), tensor)
            finally:
                busy.pop()
        run.checks_uploads = True
        return run

    for name, make in plain.items():
        setattr(ttnn, name, checked(make))
    try:
        yield check
        print(f"[upload check] {check.tensors} tensors, {check.bytes / 2**30:.1f} GiB on the chips are right, "
              f"{check.repaired} sent again, {check.seconds:.0f} s, weights {check.digest.hexdigest()[:16]}", flush=True)
        print(f"[host check] {weight_sums.report()}", flush=True)
    finally:
        for name, make in plain.items():
            setattr(ttnn, name, make)
        check.pool.shutdown()


def checks_uploads(init):
    """For a model's `__init__(self, store, device, ...)`: check what it uploads. STRATA_CHECK_FILES=1 first compares the
    store with its own SHA256SUMS, any other value names the list to use."""
    @wraps(init)
    def run(self, store, device, *args, **kwargs):
        files = os.environ.get("STRATA_CHECK_FILES", "0")
        if files not in ("", "0"):
            check_files(Path(store.root), Path(store.root, "SHA256SUMS") if files == "1" else Path(files))
        with checked_uploads(device):
            return init(self, store, device, *args, **kwargs)
    return run
