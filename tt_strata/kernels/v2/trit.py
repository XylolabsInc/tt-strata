# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Opt-in G128 five-trit layout and expert programs for Blackhole."""

from __future__ import annotations

import ctypes
from types import FunctionType
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from inspect import unwrap
from pathlib import Path
from time import perf_counter

import numpy as np

from tt_strata.format.tensix_format import (
    CODEC_NAME,
    CODEC_S2K,
    CODEC_S3K,
    CODEC_S15_5TRIT,
)
from tt_strata.kernels import weight_sums
from tt_strata.kernels._source import _cb_overrides, cpp_path
from tt_strata.kernels.strata_moe_tp4i import align64, bank_blob_lengths
from tt_strata.runners import paths

DEFAULT_TRIT_SFPU = "1"
CODEC_S15_5TRIT_T = 5
S15_5TRIT_T_LAYOUT = "s15-5trit-k20-page-v1"
PAGE_BYTES = 4096
_BANK_LIMIT = 1 << 32
SKIP = 255
TILE_BYTES = 208
_LOG = logging.getLogger(__name__)
SCHEMAS = {
    (4096, 1280, 512, 2, 8): "ling32_flash_v1_mixed_s2k_s15",
    (5120, 2304, 384, 3, 10): "v2_mckp_ldlq",
}
_POWERS = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
_DIGITS = (np.arange(243, dtype=np.uint16)[:, None] // _POWERS % 3).astype(np.uint8)
_DIGIT_WORDS = _DIGITS.astype(np.uint64) @ (np.uint64(1) << np.arange(0, 40, 8, dtype=np.uint64))
_LUT = np.zeros((5, 256), dtype=np.uint64)
_LUT[:, :243] = _POWERS[:, None] * _DIGIT_WORDS


def requested() -> bool:
    """The vector kernels are on unless STRATA_TRIT_SFPU=0. Packs without five-trit experts never use them."""
    return os.environ.get("STRATA_TRIT_SFPU", DEFAULT_TRIT_SFPU) == "1"


def explicit() -> bool:
    """True if the user set the switch. Only then does a pack without five-trit experts get a notice."""
    return os.environ.get("STRATA_TRIT_SFPU") == "1"


def stock_notice(prefix, reason):
    print(f"[strata trit] {Path(prefix).name}: stock layout ({reason})", flush=True)
    return {"trit_fallback": reason}



def report_model(name, packs):
    if not requested():
        return
    converted = Counter()
    stock = Counter()
    for pack in packs:
        parts = tuple(pack.get("trit_parts", ()))
        if parts:
            converted[parts] += 1
        else:
            stock[pack.get("trit_fallback") or "no qualified expert image"] += 1
    n = sum(converted.values())
    groups = ", ".join(f"{count} {'+'.join(parts).upper()}" for parts, count in sorted(converted.items()))
    reasons = ", ".join(f"{reason} ({count})" for reason, count in sorted(stock.items()))
    print(f"[strata trit] {name}: converted {n}/{n + sum(stock.values())} routed layers"
          + (f" ({groups})" if groups else "")
          + (f". Stock: {reasons}." if reasons else "."), flush=True)


def requested_dn_cpb(default):
    value = os.environ.get("STRATA_DN_CPB", str(default))
    try:
        cpb = int(value)
        if cpb > 0:
            return cpb
    except ValueError:
        pass
    raise ValueError(f"invalid STRATA_DN_CPB={value!r}; using the loader default")


def check_device_pages(tensor, pages, banks):
    shard = tensor.memory_config().shard_spec
    if tuple(shard.shape) != (pages, PAGE_BYTES) or tensor.shape[-1] != banks * PAGE_BYTES:
        raise ValueError("device bank image does not have the planned five-trit page geometry")
    if tensor.buffer_address() + pages * PAGE_BYTES > _BANK_LIMIT:
        raise OverflowError("five-trit bank address exceeds uint32")


def page_count(kt, cols):
    groups, tail = divmod(kt, 20)
    if kt <= 0 or cols <= 0 or tail not in (0, 8, 12):
        raise ValueError(f"unsupported five-trit geometry K={kt}, columns={cols}")
    return groups * cols + ((cols + 1) // 2 if tail else 0) + ((cols + 3) // 4 if tail == 12 else 0)


def _sections(kt, cols, col):
    groups, tail = divmod(kt, 20)
    for group in range(groups):
        yield group * cols + col, 0, group * 20, 20
    if tail:
        yield groups * cols + col // 2, col % 2 * 2, groups * 20, min(tail, 10)
    if tail == 12:
        yield groups * cols + (cols + 1) // 2 + col // 4, col % 4, groups * 20 + 10, 2


class InvalidBankCode(ValueError):
    """A released bank contains an invalid codec or five-trit payload."""


def _check_tiles(tiles):
    if (np.any(tiles[..., :205] >= 243)
            or np.any((tiles[..., 204] < 81) | (tiles[..., 204] >= 162))
            or np.any(tiles[..., 205:])):
        raise InvalidBankCode("invalid five-trit bytes or padding (expected consecutive 205-byte tiles)")


def _unpack_numpy(pages, kt, cols, first_col, width):
    out = np.zeros((kt, width, TILE_BYTES), dtype=np.uint8)
    for c in range(width):
        for page, slot, start, count in _sections(kt, cols, first_col + c):
            for offset in range(0, count, 5):
                live = min(count - offset, 5)
                encoded = pages[page, :, slot + offset // 5]
                if np.any(encoded >= 3 ** live):
                    raise ValueError("invalid transposed five-trit bytes or tail digits")
                digits = _DIGITS[encoded, :live].T
                padded = np.pad(digits, ((0, 0), (0, 1)), constant_values=1)
                out[start + offset:start + offset + live, c, :205] = padded.reshape(live, 205, 5) @ _POWERS
    return out


def inverse(kt, cols, blob):
    if blob.dtype != np.uint8 or blob.size != page_count(kt, cols) * PAGE_BYTES:
        raise ValueError("invalid transposed five-trit page image")
    return _unpack_numpy(blob.reshape(-1, 1024, 4), kt, cols, 0, cols)


@cache
def _native(path):
    try:
        if not path:
            return None
        library = ctypes.CDLL(path)
        convert = library.transpose_strata_5trit_checked
    except (AttributeError, OSError):
        return None
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    convert.argtypes = [pointer, size, pointer, size, pointer, size, size, size, size, size]
    convert.restype = ctypes.c_int
    return convert


@cache
def _warn_numpy():
    _LOG.warning("Five-trit native converter unavailable. Using the slower NumPy converter.")


@cache
def _build():
    """Compile the converter into the cache folder once per source and compiler. Returns its path, or "" if that fails."""
    source = Path(__file__).parents[1] / "cpp/v2/trit_gu.cpp"
    try:
        command = [*shlex.split(os.environ.get("CC", "cc")), "-O3", "-std=c11", "-shared", "-fPIC", "-DSTRATA_TRIT_HOST"]
        key = hashlib.sha256("\0".join([*command, *os.uname()[::4]]).encode() + source.read_bytes()).hexdigest()[:16]
        folder = Path(paths.default_cache_dir("host"))
        library = folder / f"libstrata_trit-{key}.so"
        if _native(str(library)) is None:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".trit-", dir=folder) as work:
                built = Path(work) / library.name
                subprocess.run([*command, "-x", "c", str(source), "-o", str(built)],
                               check=True, timeout=120, capture_output=True, text=True)
                os.replace(built, library)
            _native.cache_clear()
            if _native(str(library)) is None:
                raise OSError(f"{library} was compiled but can't be loaded")
        return str(library)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        _LOG.warning("Could not compile the five-trit converter: %s", (getattr(exc, "stderr", None) or str(exc)).strip())
        return ""


def _converter():
    """The library named by STRATA_TRIT_HOST_LIB, else the one in the wheel, else one compiled on first use."""
    named = os.environ.get("STRATA_TRIT_HOST_LIB")
    packaged = Path(__file__).with_name("libstrata_trit.so")
    if named is not None:
        native = _native(named)
    else:
        native = (packaged.exists() and _native(str(packaged))) or _native(_build())
    if native is None:
        _warn_numpy()
    return native


def _transpose_slice(tiles, pages, cols, col0, native):
    kt, width, _ = tiles.shape
    if col0 < 0 or width <= 0 or col0 + width > cols:
        raise ValueError("invalid five-trit column slice")
    if native is not None:
        if not tiles.flags.c_contiguous or not pages.flags.c_contiguous:
            raise ValueError("five-trit native buffers must be contiguous")
        if native(tiles.ctypes.data, tiles.nbytes, pages.ctypes.data, pages.nbytes,
                  _LUT.ctypes.data, _LUT.nbytes, kt, cols, col0, width):
            # Older native libraries share a failure code. Inspect only failed inputs.
            _check_tiles(tiles)
            raise ValueError("invalid five-trit buffer or inverse transpose")
        return
    _check_tiles(tiles)
    for c in range(width):
        for page, slot, start, count in _sections(kt, cols, col0 + c):
            for offset in range(0, count, 5):
                live = min(count - offset, 5)
                digits = _DIGITS[tiles[start + offset:start + offset + live, c, :205]].reshape(live, 1025)
                pages[page, :, slot + offset // 5] = _POWERS[:live] @ digits[:, :1024]
    if not np.array_equal(_unpack_numpy(pages, kt, cols, col0, width), tiles):
        raise ValueError("five-trit inverse transpose differs from the source")


def transpose(tiles):
    """Convert uint8 face-order [K, columns, 208] tiles and verify their inverse."""
    if tiles.ndim != 3 or tiles.dtype != np.uint8 or tiles.shape[-1] != TILE_BYTES:
        raise ValueError("expected uint8 [K, columns, 208] tiles")
    kt, cols, _ = tiles.shape
    pages = np.zeros((page_count(kt, cols), 1024, 4), dtype=np.uint8)
    _transpose_slice(np.ascontiguousarray(tiles), pages, cols, 0, _converter())
    return pages.reshape(-1)


@dataclass(frozen=True)
class Record:
    slices: tuple[int, ...]
    source: tuple[tuple[int, int], ...]
    target: tuple[tuple[int, int], ...]
    trits: bool


@dataclass
class Matrix:
    source: np.ndarray
    meta: np.ndarray
    name: str
    kt: int
    rows: int
    width: int
    banks: int
    records: dict[tuple[int, int], list[Record]]
    pages: int
    enabled: bool

    def convert(self, pool, native):
        if not self.enabled:
            return self.source, self.meta
        image = np.empty((self.source.shape[0], self.pages, self.banks, PAGE_BYTES), dtype=np.uint8)
        raw = self.source.reshape(self.source.shape[0], self.rows, self.banks, self.width)
        def bank(item):
            (rank, b), entries = item
            old = np.ascontiguousarray(raw[rank, :, b]).reshape(-1)
            dest = np.zeros(self.pages * PAGE_BYTES, dtype=np.uint8)
            for entry in entries:
                if entry.trits:
                    start, _ = entry.source[0]
                    at, size = entry.target[0]
                    pages = dest[at:at + size].reshape(-1, 1024, 4)
                    cols = sum(entry.slices)
                    col = 0
                    for width in entry.slices:
                        length = self.kt * width * TILE_BYTES
                        tiles = old[start:start + length].reshape(self.kt, width, TILE_BYTES)
                        try:
                            _transpose_slice(tiles, pages, cols, col, native)
                        except InvalidBankCode as exc:
                            raise InvalidBankCode(f"{self.name} rank {rank} bank {b}: {exc}") from exc
                        start += length
                        col += width
                for idx in range(int(entry.trits), len(entry.source)):
                    start, length = entry.source[idx]
                    at, _ = entry.target[idx]
                    dest[at:at + length] = old[start:start + length]
                    if not np.array_equal(dest[at:at + length], old[start:start + length]):
                        raise ValueError("expert blob differs after copying")
            image[rank, :, b] = dest.reshape(self.pages, PAGE_BYTES)

        # Drain the iterator so a failed bank is reported before either projection is uploaded.
        for _ in pool.map(bank, self.records.items()):
            pass
        return image.reshape(self.source.shape[0], self.pages, -1), self.meta


def _plan(name, data, metadata, ep, core_slices):
    kt = ep["H" if name == "gu" else "I"] // 32
    chips, experts, banks = int(ep.get("chips", data.shape[0])), ep["E"], ep["banks"]
    rows, width = ep[f"{name}_r"], ep[f"{name}_wrow"]
    if data.shape != (chips, rows, banks * width) or metadata.shape != (chips, experts * banks, 64):
        raise ValueError(f"{name} shape differs from its bank geometry")
    table = metadata.reshape(chips, experts, banks, 64).view("<u4")
    if np.any((table[..., 0] != SKIP) != (np.arange(experts)[None, :, None] % chips == np.arange(chips)[:, None, None])):
        raise ValueError(f"{name} does not have whole experts assigned by e % 4")
    if np.any(table[table[..., 0] == SKIP, 1:4]):
        raise ValueError(f"{name} skipped expert has payload offsets")
    if not np.isin(table[..., 0], (SKIP, CODEC_S2K, CODEC_S3K, CODEC_S15_5TRIT)).all():
        raise ValueError(f"{name} has a codec outside the G128 mixed layout")
    enabled = np.any(table[..., 0] == CODEC_S15_5TRIT)
    rebuilt = metadata.copy() if enabled else metadata
    out = rebuilt.reshape(chips, experts, banks, 64).view("<u4")
    plan = {}
    max_size = 0
    for rank in range(chips):
        for bank in range(banks):
            records, occupied = [], []
            dest = 0
            for e in range(rank, experts, chips):
                codec, woff, soff, hoff = map(int, table[rank, e, bank, :4])
                if name == "gu":
                    q, r = divmod(ep["I"] // 32, banks)
                    pairs = q + int((bank - e) % banks < r)
                    q, r = divmod(pairs, ep["gu_ps"])
                    slices = tuple(2 * (q + int(split < r)) for split in range(ep["gu_ps"]) if q or split < r)
                else:
                    slices = tuple(n for b, _, n, _ in core_slices if b == bank and n)
                cols = sum(slices)
                lengths = bank_blob_lengths(kt, cols, codec, 4)
                source = tuple((off, n) for off, n in zip((woff, soff, hoff), lengths) if n)
                for off, n in source:
                    if off % 64 or off + n > rows * width:
                        raise ValueError(f"{name} rank {rank} bank {bank} expert {e}: blob outside bank")
                    occupied.append((off, off + n))
                if not lengths[2] and hoff:
                    raise ValueError(f"{name} expert {e}: high blob offset without a high blob")
                trits = codec == CODEC_S15_5TRIT
                target = []
                for i, (_, n) in enumerate(source):
                    if i == 0 and trits:
                        n = page_count(kt, cols) * PAGE_BYTES
                    target.append((dest, n))
                    dest += align64(n)
                if enabled:
                    if dest > _BANK_LIMIT:
                        raise OverflowError(f"{name} converted bank end exceeds uint32")
                    out[rank, e, bank, :1 + len(target)] = [
                        CODEC_S15_5TRIT_T if trits else codec, *(off for off, _ in target),
                    ]
                records.append(Record(slices, source, tuple(target), trits))
            occupied.sort()
            if any(end > start for (_, end), (start, _) in zip(occupied, occupied[1:])):
                raise ValueError(f"{name} rank {rank} bank {bank}: overlapping expert blobs")
            max_size = max(max_size, dest)
            plan[rank, bank] = records
    return Matrix(data, rebuilt, name, kt, rows, width, banks, plan, (max_size + PAGE_BYTES - 1) // PAGE_BYTES, enabled)


def _check_geometry(manifest, ep, arrays, dn_cpb, appended):
    geometry = (ep["H"], ep["I"], ep["E"], ep["gu_ps"], dn_cpb)
    revision = SCHEMAS.get(geometry)
    if (not revision or manifest.get("pack_version") != revision or ep.get("pack_version") != revision
            or ep.get("act_mode", "swiglu") != "swiglu" or int(ep.get("chips", arrays[0].shape[0])) != 4
            or ep.get("banks") != 8 or ep.get("group_size") != 128 or manifest.get("group_size") != 128
            or ep.get("dn_cpb") != dn_cpb or appended or ep.get("sharding", "ep") != "ep"):
        raise ValueError("outside the validated G128 Ling/DeepSeek EP4 layouts")


def prepare(prefix, manifest, ep, arrays, core_slices, *, dn_cpb, appended, codec_issue=None):
    """Validate and build a single EP4 layer before uploading either projection."""
    if not requested():
        return arrays, {}
    start = perf_counter()
    try:
        if codec_issue:
            raise ValueError(f"unverified expert metadata: {codec_issue}")
        _check_geometry(manifest, ep, arrays, dn_cpb, appended)
        if not any(np.any(meta.view("<u4")[..., 0] == CODEC_S15_5TRIT) for meta in arrays[1::2]):
            raise ValueError("no five-trit experts")
        gu = _plan("gu", *arrays[:2], ep, core_slices)
        dn = _plan("dn", *arrays[2:], ep, core_slices)
        parts = (gu, dn)
        old_bytes = sum(p.rows * p.width for p in parts)
        new_bytes = sum(PAGE_BYTES * p.pages if p.enabled else p.rows * p.width for p in parts)
        if new_bytes > old_bytes:
            raise ValueError(f"bank images would grow by {new_bytes - old_bytes} bytes per bank")
        native = _converter()
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=min(16, cores)) as pool:
            converted = tuple(p.convert(pool, native) for p in parts)
    except InvalidBankCode as exc:
        raise InvalidBankCode(f"{prefix}.bh_ep4.bin: {exc}") from exc
    except (IndexError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        return arrays, {"trit_fallback": str(exc)}
    schema = {
        "trit_parts": tuple(p.name for p in parts if p.enabled),
        "trit_layout": S15_5TRIT_T_LAYOUT,
        "trit_native": native is not None,
    }
    print(f"[strata trit] {Path(prefix).name}: {S15_5TRIT_T_LAYOUT} in {perf_counter() - start:.3f}s "
          f"({8 * old_bytes:,} -> {8 * new_bytes:,} weight bytes/chip)", flush=True)
    return (*converted[0], *converted[1]), schema


_CPP = Path(__file__).resolve().parents[1] / "cpp"
_OVERLAYS = {
    "gu": "trit_gu.cpp",
    "dn": "trit_dn.cpp",
    "gu_mckp_batch": "trit_batch.cpp",
    "dn_mckp_batch": "trit_batch.cpp",
}
_OPERATIONS = (
    ("gu", "STRATA_GU"),
    ("dn", "STRATA_DN"),
    ("gu_mckp_batch", "STRATA_BMGU"),
    ("dn_mckp_batch", "STRATA_BMDN"),
)
_FRAGMENT = re.compile(r"^// @trit (\{[^\n]+\})\n(.*?)^// @end-trit\n", re.M | re.S)


@cache
def _overlay(family):
    """Apply the five-trit fragments to the released kernel sources."""
    source = cpp_path(f"strata_moe_{family}.cpp").read_text()
    fragments = (_CPP / "v2" / _OVERLAYS[family]).read_text()
    shared = (_CPP / "v2/trit_gu.cpp").read_text().split("// @begin-support\n", 1)[1].split("// @end-support\n", 1)[0]
    edits = []
    for meta, payload in _FRAGMENT.findall(fragments):
        edit = json.loads(meta)
        if edit["kernel"] != family:
            continue
        length = edit["size"]
        sites = []
        for match in re.finditer(re.escape(edit["left"]), source):
            start = match.end()
            end = start + length
            if source.startswith(edit["right"], end) and (
                not length or hashlib.sha256(source[start:end].encode()).hexdigest() == edit["sha256"]
            ):
                sites.append((start, end))
        if len(sites) != 1:
            raise ValueError(f"{family} five-trit context changed at {edit['name']}")
        start, end = sites[0]
        edits.append((start, end, payload.replace("// @trit-support\n", shared)))
    if not edits:
        raise ValueError(f"no five-trit fragments for {family}")
    pos = len(source)
    for start, end, text in sorted(edits, reverse=True):
        if end > pos:
            raise ValueError(f"overlapping five-trit source edits in {family}")
        source = source[:start] + text + source[end:]
        pos = start
    overrides = _cb_overrides(source)
    for header in ("strata_compat.h", "strata_gu_tail.h", "strata_store_done.h", "strata_cb_order.h"):
        include = f'#include "{header}"'
        if include in source:
            source = source.replace(include, (_CPP / header).read_text())
    return "#define STRATA_TRIT_SFPU 1\n" + overrides + source


@cache
def kernel_source(filename, role, *, experimental=False):
    if experimental:
        raise ValueError("five-trit overlays require the released kernel source")
    family = filename.removeprefix("strata_moe_").removesuffix(".cpp")
    return f"#define {role} 1\n" + _overlay(family)


class _DecodeDescriptors:
    """Use stock addresses and launch arguments, adding only the trit CB."""
    def __init__(self, api, cb, part):
        self.api = api
        self.cb = cb
        self.part = part

    def __getattr__(self, name):
        return getattr(self.api, name)

    def ProgramDescriptor(self, *, kernels, cbs, **kwargs):
        cores = kernels[2].core_ranges
        if self.part == "gu":
            cbs = [cb for cb in cbs if cb.format_descriptors[0].buffer_index not in (2, 3, 13, 14)]
            capacity = 128
        else:
            capacity = kernels[2].compile_time_args[1]
        cbs = [*cbs, self.cb(cores, 17, self.api.bfloat8_b, 1088, capacity)]
        return self.api.ProgramDescriptor(kernels=kernels, cbs=cbs, **kwargs)


def _bind(function, **bindings):
    # Give the reused stock builder a private source provider and program cache.
    # Its module, stock cache and caller's tensor bindings are untouched.
    local = dict(function.__globals__, **bindings)
    bound = FunctionType(function.__code__, local, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


@cache
def _projection(function, namespace, part, *, decode):
    # Dispatch already selected this layout. Use the stock builder with
    # the v2 source and its own cache instead of entering the public router again.
    bindings = dict(_source=kernel_source, _PROGRAMS={}, _uses_trits=lambda pack, part: False)
    if decode:
        bindings["ttnn"] = _DecodeDescriptors(namespace.ttnn, namespace._cb, part)
    return _bind(function, **bindings)


def _select(namespace, name, part, pack, *, decode=False, act_mode=None):
    # A profiler may wrap the stock function. Its wrapper must not be bound: it would come back here and never end.
    original = unwrap(getattr(namespace, name))
    if part not in pack.get("trit_parts", ()):
        return original
    if pack.get("trit_layout") != S15_5TRIT_T_LAYOUT:
        raise ValueError("five-trit program requires a supported reader descriptor")
    if act_mode not in (None, "swiglu"):
        raise ValueError("five-trit gate/up requires SwiGLU")
    return _projection(original, namespace, part, decode=decode)


def gate_up(x_rot, pack, ids, weights, k, **kwargs):
    from tt_strata.kernels import strata_moe as moe

    project = _select(moe, "gate_up", "gu", pack, decode=True, act_mode=kwargs.get("act_mode"))
    return project(x_rot, pack, ids, weights, k, **kwargs)


def down(h_rot, pack, ids, k, **kwargs):
    from tt_strata.kernels import strata_moe as moe

    return _select(moe, "down", "dn", pack, decode=True)(h_rot, pack, ids, k, **kwargs)


def gate_up_batch(x_rot, pack, hdr, desc, **kwargs):
    from tt_strata.kernels import strata_moe_prefill as pre

    project = _select(pre, "_gate_up_mckp_batch", "gu", pack, act_mode=kwargs.get("act_mode"))
    return project(x_rot, pack, hdr, desc, **kwargs)


def down_batch(h_rot, pack, hdr, desc, **kwargs):
    from tt_strata.kernels import strata_moe_prefill as pre

    return _select(pre, "_down_mckp_batch", "dn", pack)(h_rot, pack, hdr, desc, **kwargs)


@dataclass(frozen=True)
class LayerImage:
    prefix: Path
    manifest: dict
    sidecar: dict
    arrays: tuple[np.ndarray, ...]

    @property
    def geometry(self):
        return {name: self.sidecar[name] for name in ("H", "I", "E", "gu_ps", "dn_cpb")}


def read_image(prefix):
    from tt_strata.kernels.strata_moe_tp4i import check_sidecar_size

    prefix = Path(str(prefix).removesuffix(".bin"))
    manifest = Path(f"{prefix}.json")
    manifest = json.loads(manifest.read_text()) if manifest.is_file() else {}
    meta = json.loads(Path(f"{prefix}.bh_ep4.json").read_text())
    required_hash = manifest.get("codes_sha256")
    if required_hash is not None and meta.get("mckp_sha256") != required_hash:
        raise ValueError("packed image does not match the released source digest")
    path = Path(f"{prefix}.bh_ep4.bin")
    check_sidecar_size(path, meta)
    arrays = tuple(weight_sums.part(path, meta["tensors"][name], name) for name in weight_sums.PARTS)
    return LayerImage(prefix, manifest, meta, arrays)


def _assert_declared(codes, declaration, part):
    if declaration is None:
        raise ValueError(f"missing {part} codec declaration")
    if isinstance(declaration, dict):
        canonical = {str(codec): codec for codec in CODEC_NAME}
        expected = {}
        for key, count in declaration.items():
            codec = canonical.get(str(key)) if type(key) in (int, str) else None
            if codec is None or codec in expected or type(count) is not int or count < 0:
                raise ValueError(f"invalid {part} codec histogram")
            expected[codec] = count
        actual = Counter(map(int, codes[codes != SKIP]))
        if actual == Counter(expected):
            return
    else:
        values = np.asarray(declaration)
        if (values.shape == (codes.shape[1],) and values.dtype.kind in "iu"
                and np.all((codes == SKIP) | (codes == values))):
            return
    raise ValueError(f"{part} codec declaration disagrees with the packed banks")


def _validate_declarations(image):
    meta, manifest = image.sidecar, image.manifest
    experts, banks = meta["E"], meta["banks"]
    common = meta.get("codecs")
    if isinstance(common, dict) and ("gu" in common or "dn" in common):
        gu, dn = common.get("gu"), common.get("dn")
    else:
        gu = dn = common
    dn = meta.get("codecs_dn", dn)
    records = manifest.get("records")
    if records and (gu is None or dn is None):
        by_id = {int(record["e"]): record["codec"] for record in records}
        if len(records) != experts or by_id.keys() != set(range(experts)):
            raise ValueError("invalid released expert record list")
        raw = [by_id[e] for e in range(experts)]
        gu = raw if gu is None else gu
        dn = raw if dn is None else dn
    for part, table, declared in zip(("gu", "dn"), image.arrays[1::2], (gu, dn), strict=True):
        codes = table.reshape(4, experts, banks, 64).view("<u4")[..., 0]
        invalid = codes[~np.isin(codes, (*CODEC_NAME, SKIP))]
        if invalid.size:
            raise InvalidBankCode(f"{image.prefix}.bh_ep4.bin: invalid {part} codec {int(invalid[0])}")
        if not np.all(codes == codes[..., :1]):
            raise ValueError(f"{part} expert codec differs across its banks")
        _assert_declared(codes[..., 0], declared, part)


def try_upload_image(device, image, **options):
    """Try the converted EP4 upload. The stock loader retains the same mapping."""
    try:
        return upload_image(device, image, require_conversion=True, **options), {}
    except (InvalidBankCode, weight_sums.WrongWeights):
        raise
    except Exception as exc:
        return None, stock_notice(image.prefix, str(exc))


def upload_image(device, image, *, rank=None, alloc_inv_sxd=False, max_banks=None, dn_cpb=None,
                 require_conversion=False):
    """Upload a prepared EP4 image, optionally selecting one rank for a device test."""
    import torch
    import ttnn

    from tt_strata.kernels import strata_moe as moe

    meta = image.sidecar
    dims = image.geometry
    banks = meta["banks"]
    if banks != moe._dram_banks(device, max_banks) or (rank is not None and not 0 <= rank < 4):
        raise ValueError("device or rank differs from the eight-bank expert image")
    chips = 4 if rank is None else 1
    if chips == 4 and device.get_num_devices() != 4:
        raise ValueError("a whole-expert image requires a four-rank mesh")
    dn_cpb = meta["dn_cpb"] if dn_cpb is None else dn_cpb
    bank_cols = moe._dn_bank_cols(meta["H"], banks)
    slices = moe._dn_core_slices(bank_cols, dn_cpb)
    arrays, schema = image.arrays, {}
    if requested():
        try:
            if device.arch() != ttnn.Arch.BLACKHOLE:
                raise ValueError("requires Blackhole")
            _check_geometry(image.manifest, meta, arrays, dn_cpb, appended=False)
            _validate_declarations(image)
            for family, _ in _OPERATIONS:
                _overlay(family)
        except InvalidBankCode:
            raise
        except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
            schema = {"trit_fallback": str(exc)}
        else:
            arrays, schema = weight_sums.derived(
                f"{image.prefix}.bh_ep4.bin", S15_5TRIT_T_LAYOUT,
                lambda: prepare(image.prefix, image.manifest, meta, image.arrays, slices, dn_cpb=dn_cpb, appended=False))
    reason = schema.get("trit_fallback")
    if require_conversion and not schema.get("trit_parts"):
        raise ValueError(reason or "five-trit conversion is disabled")
    if reason:
        stock_notice(image.prefix, reason)
    dims["dn_cpb"] = dn_cpb
    pack = dict(dims, **schema, banks=banks, chips=chips, E_loc=meta["E"] // 4,
                group_size=meta.get("group_size", 64), gt=meta.get("group_size", 64) // 32,
                core_slices=slices, bank_cols=bank_cols, act_mode=meta.get("act_mode", "swiglu"),
                inv_sxd_unit=True)
    mapper = {"mesh_mapper": ttnn.ShardTensorToMesh(device, dim=0)} if chips == 4 else {}
    weight_bytes = 0
    uploaded = []
    try:
        for part, data, table in (("gu", *arrays[:2]), ("dn", *arrays[2:])):
            if chips == 1:
                data, table = data[rank], table[rank]
            page_exact = part in schema.get("trit_parts", ())
            if page_exact:
                rows, width = data.shape[-2], PAGE_BYTES
                spec = ttnn.ShardSpec(moe._bank_grid(banks), (rows, width), ttnn.ShardOrientation.ROW_MAJOR)
                memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
                host = torch.from_numpy(data)
            else:
                rows, width = meta[f"{part}_r"], meta[f"{part}_wrow"]
                host, memory = moe._bank_pages(data, rows, width, banks)
            weight_bytes += rows * width * banks
            for name, src, cfg in ((part, host, memory), (f"{part}_meta", torch.from_numpy(table), ttnn.DRAM_MEMORY_CONFIG)):
                pack[name] = ttnn.from_torch(src, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                                             device=device, memory_config=cfg, **mapper)
                uploaded.append(pack[name])
            if page_exact:
                check_device_pages(pack[part], rows, banks)
            ttnn.synchronize_device(device)
        pack["inv_sxd"] = None
        if alloc_inv_sxd:
            replica = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if chips == 4 else {}
            h = torch.ones((meta["E"], meta["I"]), dtype=torch.bfloat16)
            pack["inv_sxd"] = ttnn.from_torch(h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                             device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **replica)
            uploaded.append(pack["inv_sxd"])
            weight_bytes += h.numel() * h.element_size()
        ttnn.synchronize_device(device)
    except Exception:
        if uploaded:
            try:
                ttnn.synchronize_device(device)
            finally:
                for tensor in uploaded:
                    ttnn.deallocate(tensor)
        raise
    return dict(pack, per_chip_bytes=weight_bytes, total_bytes=weight_bytes * chips)


def runner_bindings():
    """Compatibility for audit scripts from before the release loader gained v2 dispatch."""
    return ()
