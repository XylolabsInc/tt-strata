# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare the weights in host memory with the sums that the pack carries, before they are used.

The check after an upload compares a chip with the host. A bit that flipped in the host's memory passes it. So a pack
carries `weight_sums.json` with one 32-bit sum of words per tensor and chip. A tensor whose sum differs is read from the
file again, past the page cache. Every single flipped bit changes the sum, and the order of the words doesn't matter, so the
same sum also holds for the pages that go to a chip. Images that the loader derives from the file have their own sums.

`python -m tt_strata.packers.weight_sums STORE` writes the file. Packs without it load as before, with a note.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from functools import cache
import json
import mmap
import os
from pathlib import Path
from threading import Lock
import time
import weakref

import numpy as np

NAME = "weight_sums.json"
ATTEMPTS = 3
_BLOCK = 1 << 20  # stays in a processor's own cache
_SPAN = 64 << 20  # work for one thread

class WrongWeights(RuntimeError):
    """The weights differ from the pack's list, and reading them again didn't help."""


stats = dict.fromkeys(("tensors", "bytes", "missing", "again", "seconds"), 0)
_expected: dict[int, tuple] = {}
_threads = Lock()


@cache
def _pool():
    return ThreadPoolExecutor(min(8, os.cpu_count() or 1), thread_name_prefix="weight-sums")


def on() -> bool:
    return os.environ.get("STRATA_CHECK_UPLOADS", "1") != "0"


# Sums ------------------------------------------------------------------------------------------------------------


def _words(data) -> int:
    whole = len(data) // 4 * 4
    total = int(np.frombuffer(data, "<u4", whole // 4).sum(dtype=np.uint32))
    return total + int.from_bytes(bytes(data[whole:]), "little")


def _spans(start, stop):
    return [(at, min(at + _SPAN, stop)) for at in range(start, stop, _SPAN)]


def array_sums(array, parts: int = 1) -> list[int]:
    """The sum of 32-bit words, modulo 2^32, for each of `parts` equal pieces along the first axis."""
    data = memoryview(np.ascontiguousarray(array)).cast("B")
    each = data.nbytes // parts
    jobs = [[_pool().submit(lambda a=a, b=b: sum(_words(data[i:min(i + _BLOCK, b)]) for i in range(a, b, _BLOCK)))
             for a, b in _spans(p * each, (p + 1) * each)] for p in range(parts)]
    return [sum(j.result() for j in row) & 0xFFFFFFFF for row in jobs]


def _read_into(fd, buffer, offset):
    if hasattr(os, "preadv"):
        return os.preadv(fd, [buffer], offset)
    data = os.pread(fd, len(buffer), offset)
    buffer[:len(data)] = data
    return len(data)


def file_sums(path, offset: int, size: int, parts: int = 1) -> list[int]:
    """The same for a range of a file. It never touches a mapping that TT-NN pins later."""
    fd = os.open(path, os.O_RDONLY)

    def span(a, b):
        buffer, total = memoryview(bytearray(_BLOCK)), 0
        while a < b:
            got = _read_into(fd, buffer[:min(_BLOCK, b - a)], a)
            if got <= 0 or got % 4 and a + got < b:
                raise OSError(f"{path}: short read at byte {a}")
            total += _words(buffer[:got])
            a += got
        return total

    try:
        each = size // parts
        jobs = [[_pool().submit(span, a, b) for a, b in _spans(offset + p * each, offset + (p + 1) * each)] for p in range(parts)]
        return [sum(j.result() for j in row) & 0xFFFFFFFF for row in jobs]
    finally:
        os.close(fd)


def read_direct(path, offset: int, size: int) -> np.ndarray:
    """The bytes from the disk itself where the file system allows it, else from the page cache."""
    start, stop = offset // 4096 * 4096, offset + size
    buffer = mmap.mmap(-1, -(-(stop - start) // 4096) * 4096)
    view = memoryview(buffer)
    for flag in (getattr(os, "O_DIRECT", 0), 0):
        try:
            fd = os.open(path, os.O_RDONLY | flag)
        except OSError:
            continue
        try:
            at = 0
            while at < stop - start:
                got = _read_into(fd, view[at:at + (16 << 20)], start + at)
                if got <= 0:
                    raise OSError(f"{path}: short read at byte {start + at}")
                at += got
            return np.frombuffer(buffer, np.uint8, size, offset - start)
        except OSError:
            if not flag:
                raise
        finally:
            os.close(fd)
    raise OSError(f"{path}: cannot be read")


# The pack's list --------------------------------------------------------------------------------------------------


@cache
def _list(root: Path) -> dict:
    return json.loads((root / NAME).read_text())["files"]


def recorded(path, name: str):
    """The sums of a tensor of a file, or None if the pack has none."""
    path = Path(path)
    for root in list(path.absolute().parents)[:2]:
        if (root / NAME).is_file():
            return _list(root).get(str(path.absolute().relative_to(root)), {}).get(name)
    return None


@contextmanager
def _alone(root: Path):
    """One thread of one process at a time changes the list of a pack."""
    with _threads:
        fd = os.open(root, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except OSError:  # some network file systems can't lock a folder
                pass
            yield
        finally:
            os.close(fd)


def forget(path):
    """Drop the sums of a file that is about to be replaced."""
    path = Path(path).absolute()
    for root in list(path.parents)[:2]:
        if (root / NAME).is_file():
            with _alone(root):
                files = json.loads((root / NAME).read_text())["files"]
                if files.pop(str(path.relative_to(root)), None):
                    _write(root, files)


def save(root: Path, files: dict, *, add: bool = False):
    """Write the list, or with `add` put these files into the list that is there now."""
    with _alone(root):
        if add and (root / NAME).is_file():
            files = json.loads((root / NAME).read_text())["files"] | files
        _write(root, files)


def _write(root: Path, files: dict):
    temp = (root / NAME).with_suffix(".tmp")
    temp.write_text(json.dumps({"format": 1, "files": files}, separators=(",", ":")) + "\n")
    temp.replace(root / NAME)
    _list.cache_clear()


def unlisted():
    """Count weights that are used without a sum."""
    stats["missing"] += on()


def _checked(what, want, tries):
    """The first result of `tries` whose sums are right. Each of them returns (sums, a function for the result)."""
    for i, attempt in enumerate(tries):
        sums, result = attempt()
        if sums == want:
            stats["tensors"] += 1
            return result()
        stats["again"] += 1
        print(f"[host check] {what} differs from {NAME} (sums {sums} instead of {want})"
              + (", reading it again" if i + 1 < len(tries) else ""), flush=True)
    raise WrongWeights(f"{what} differs from {NAME} after {len(tries)} attempts. The file, the list or the memory is wrong.")


def expect(array: np.ndarray, sums, owner=None, *, reload=None, mapped=False, label=None) -> np.ndarray:
    """Keep the pack sums and a way to recreate these bytes for as long as their owner lives."""
    address = array.ctypes.data

    def forget_ref(ref):
        entry = _expected.get(address)
        if entry is not None and entry[0] is ref:
            _expected.pop(address, None)

    ref = weakref.ref(array if owner is None else owner, forget_ref)
    _expected[address] = (ref, array.nbytes, tuple(sums), reload, mapped, label)
    return array


def source_record(array: np.ndarray):
    entry = _expected.get(array.ctypes.data)
    if entry is not None and entry[0]() is not None and entry[1] == array.nbytes:
        return entry[2:]
    return None


def expected(array: np.ndarray):
    """The right sums of this array, if they are known."""
    record = source_record(array)
    return record[0] if record is not None else None


def recover(record):
    sums, reload, _, label = record
    if reload is None:
        raise WrongWeights(f"{label or 'host tensor'} differs from its recorded checksum and has no saved source")
    print(f"[host check] {label} changed in host memory, reading its source again", flush=True)
    want = list(sums)

    def again():
        data = reload()
        return array_sums(data, len(want)), lambda: data

    try:
        return _checked(label, want, [again] * ATTEMPTS)
    except WrongWeights as exc:
        raise WrongWeights(f"{label}: re-read from disk still differs from {NAME}") from exc


def carry(new: np.ndarray, old: np.ndarray, *, transform=None) -> np.ndarray:
    """`new` has the same words as `old` for every chip, in another order."""
    if new is not old and (record := source_record(old)) is not None:
        sums, reload, _, label = record
        rebuilt = (lambda: transform(reload())) if reload is not None and transform is not None else None
        expect(new, sums, reload=rebuilt, label=label)
    return new


def part(path, spec: dict, name: str, *, copy: bool = False) -> np.ndarray:
    """A tensor of an expert image. Without `copy` it is a private mapping, whose pages the host hasn't touched."""
    offset, size, shape = int(spec["off"]), int(spec["nbytes"]), tuple(spec["shape"])

    def read():
        return np.fromfile(path, np.uint8, size, offset=offset).reshape(shape)

    def mapping():
        return np.memmap(path, dtype=np.uint8, mode="c", offset=offset, shape=shape)

    want = recorded(path, name) if on() else None
    if want is None:
        unlisted()
        return read() if copy else mapping()
    start = time.monotonic()

    def usual():
        if copy:
            data = read()
            return array_sums(data, len(want)), lambda: data
        return file_sums(path, offset, size, len(want)), mapping

    def reload():
        return read_direct(path, offset, size).reshape(shape)

    def again():
        data = reload()
        return array_sums(data, len(want)), lambda: data

    label = f"{Path(path).name} {name}"
    data = _checked(label, want, [usual, usual] + [again] * ATTEMPTS)
    stats["bytes"] += size
    stats["seconds"] += time.monotonic() - start
    return expect(data, want, reload=reload, mapped=isinstance(data, np.memmap), label=label)


PARTS = ("gu", "gu_meta", "dn", "dn_meta")


def whole(path, meta: dict) -> np.ndarray:
    """All bytes of an expert image for a conversion on the host, once every tensor in it is right."""
    parts = [part(path, meta["tensors"][name], name) for name in PARTS]
    if all(isinstance(p, np.memmap) for p in parts):
        return np.memmap(path, dtype=np.uint8, mode="r")
    data = read_direct(path, 0, os.path.getsize(path))
    for name, p in zip(PARTS, parts, strict=True):
        at = meta["tensors"][name]["off"]
        data[at:at + p.nbytes] = p.reshape(-1)
    return data


def joined(old: np.ndarray, more: np.ndarray, chips: int) -> np.ndarray:
    """Two parts along the rows of every chip. The sums of the first one still count for the result."""
    both = np.concatenate((old, more), axis=1)
    if (record := source_record(old)) is not None:
        sums, reload, _, label = record
        # The appended shared expert is built in memory. Retain its bytes
        # separately from the combined tensor so a re-read can rebuild it.
        extra = more.copy() if reload is not None else None
        rebuilt = (lambda: np.concatenate((reload(), extra), axis=1)) if extra is not None else None
        expect(both, [(a + b) % 2**32 for a, b in zip(sums, array_sums(more, chips), strict=True)],
               reload=rebuilt, label=label)
    return both


def derived(path, layout: str, make):
    """`make()` returns the four arrays of an image in another layout, and anything else. It runs again if a sum is wrong."""
    want = [recorded(path, f"{name}@{layout}") for name in PARTS] if on() else [None]
    if None in want:
        arrays, *more = make()
        if any(expected(a) is None for a in arrays):  # else `make` left everything as it was
            unlisted()
        return arrays, *more
    result = []

    def attempt():
        result[:] = [make()]
        begun = time.monotonic()
        # A part that `make` returns as it was may be a mapping that nobody may read before its upload.
        sums = [list(expected(a) or array_sums(a, len(w))) for a, w in zip(result[0][0], want, strict=True)]
        stats["seconds"] += time.monotonic() - begun
        return sums, lambda: result[0]

    arrays, *more = _checked(f"{Path(path).name} {layout}", want, [attempt] * ATTEMPTS)
    for i, (a, w) in enumerate(zip(arrays, want, strict=True)):
        record = source_record(a)
        reload = record[1] if record is not None else lambda i=i: make()[0][i]
        expect(a, w, reload=reload, mapped=isinstance(a, np.memmap), label=f"{Path(path).name} {PARTS[i]}@{layout}")
        stats["bytes"] += a.nbytes
    return arrays, *more


def agreed(make):
    """For a small host conversion whose result has no sum in the pack: two runs must give the same tensor. Its sum then
    counts for the upload."""
    def run(*args):
        result = make(*args)
        if not on():
            return result
        start, seen = time.monotonic(), [array_sums(result.numpy())]
        for _ in range(ATTEMPTS):
            result = make(*args)
            sums = array_sums(result.numpy())
            if sums in seen:
                stats["seconds"] += time.monotonic() - start
                expect(result.numpy(), sums, result, label=f"converted {tuple(args[0].shape)} tensor")
                return result
            seen.append(sums)
            stats["again"] += 1
            print(f"[host check] two conversions of a {tuple(args[0].shape)} tensor differ, converting it again", flush=True)
        raise WrongWeights(f"{len(seen)} conversions of a {tuple(args[0].shape)} tensor all differ")
    return run


def stacked(parts):
    """One tensor with the part of every chip, and the sums of the parts if they are known."""
    import torch

    records = [source_record(p.numpy()) for p in parts]
    both = torch.cat(parts, dim=0)
    if None not in records:
        reloaders = [record[1] for record in records]
        rebuild = (lambda: np.concatenate([reload() for reload in reloaders], axis=0)) if all(reloaders) else None
        expect(both.numpy(), [s for record in records for s in record[0]], both,
               reload=rebuild, label="stacked weight shards")
    return both


def tensor(path, name: str, read):
    """`read()` returns a tensor of a safetensors file in memory of its own."""
    import torch

    def data(t):
        return t.contiguous().reshape(-1).view(torch.uint8).numpy() if t.numel() else np.empty(0, np.uint8)

    want = recorded(path, name) if on() else None
    if want is None:
        unlisted()
        return read()
    start = time.monotonic()

    def usual():
        t = read()
        return array_sums(data(t)), lambda: t

    def reload():
        with open(path, "rb") as f:
            header = int.from_bytes(f.read(8), "little")
            low, high = json.loads(f.read(header))[name]["data_offsets"]
        return read_direct(path, 8 + header + low, high - low)

    def again():
        t = read()
        data(t)[:] = reload()
        return array_sums(data(t)), lambda: t

    t = _checked(f"{Path(path).name} {name}", want, [usual, usual] + [again] * ATTEMPTS)
    stats["bytes"] += t.numel() * t.element_size()
    stats["seconds"] += time.monotonic() - start
    expect(data(t), want, t, reload=reload, label=f"{Path(path).name} {name}")
    return t


def report() -> str:
    """What was checked since the last call, for the line at the end of a load."""
    s = dict(stats)
    stats.update(dict.fromkeys(stats, 0))
    if not s["tensors"]:
        return f"the pack has no {NAME}, so a bit that flips in host memory before an upload stays unseen"
    note = f", {s['missing']} have no sum" if s["missing"] else ""
    return (f"{s['tensors']} tensors, {s['bytes'] / 2**30:.1f} GiB in host memory agree with {NAME}{note}, "
            f"{s['again']} read again, {s['seconds']:.0f} s")
