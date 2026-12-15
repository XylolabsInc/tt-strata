# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Write final Strata DRAM banks directly, one expert projection at a time.

The four tensors have the loader's [chip, row, bank * width] layout. Compact
codes use Fix A G64 scales and the same shared tail words as tensix_format.py.
"""

from __future__ import annotations

import ast
import json
import os
import threading
from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np

from tt_strata.generic.codecs import (
    _faces,
    _pack_strata,
    _pack_tile,
    bf16_bits,
    fwht128,
)

CHIPS, BANKS, TILE = 4, 8, 32
CODECS = {"bfp4_r": 0, "s2_k": 2, "s3_k": 3}
REQUIRED = {
    "banks",
    "H",
    "I",
    "E",
    "chips",
    "dn_cpb",
    "gu_ps",
    "gu_r",
    "dn_r",
    "gu_wrow",
    "dn_wrow",
    "tensors",
}


def align64(n):
    return (n + 63) & ~63


def gu_parallelism(i, banks=BANKS):
    bp = -(-(i // TILE) // banks)
    return 1 if bp <= 3 else 4 if bp == 8 else -(-bp // 3)


def bank_columns(h, banks=BANKS):
    q, r = divmod(h // TILE, banks)
    return [(b * q + min(b, r), q + (b < r)) for b in range(banks)]


def core_slices(h, cpb=10, banks=BANKS):
    result = []
    for b, (start, count) in enumerate(bank_columns(h, banks)):
        q, r = divmod(count, cpb)
        for j in range(cpb):
            n = q + (j < r)
            off = j * q + min(j, r)
            if n:
                result.append((b, start + off, n))
    return result


def gu_columns(i, e, bank, banks=BANKS):
    rank = (bank - e) % banks
    q, r = divmod(i // TILE, banks)
    return rank * q + min(rank, r), q + (rank < r)


def code_bytes(k, n, bits):
    kt, nt = k // TILE, n // TILE
    full, rem = divmod(kt, 16)
    if kt % 4 or rem not in (0, 4, 8):
        raise ValueError(f"Unsupported compact tail KT={kt}")
    low = (full * nt + (-(-nt // (16 // rem)) if rem else 0)) * 4096
    high = 0
    if bits == 3:
        high = (
            (kt // 32) * nt
            + (-(-nt // 2) if full % 2 else 0)
            + (-(-nt // (32 // rem)) if rem else 0)
        ) * 4096
    return low, n * (k // 64) * 2, high


def pack_codes(q_kn, bits):
    """NumPy equivalent of pack_strata_bank_codes, including KT=40 tails."""
    k, n = q_kn.shape
    kt, nt = k // TILE, n // TILE
    code_bytes(k, n, bits)
    f = _faces(q_kn).reshape(kt, nt, 1024).astype(np.uint32)

    def words(block, shifts):
        return (
            np.bitwise_or.reduce(block << np.asarray(shifts, dtype=np.uint32), axis=-1)
            .astype("<u4")
            .tobytes()
        )

    full, rem = divmod(kt, 16)
    chunks = []
    if full:
        block = (f[: full * 16] & 3).reshape(full, 16, nt, 1024).transpose(0, 2, 3, 1)
        chunks.append(words(block, np.arange(16) * 2))
    if rem:
        block = np.zeros((-(-nt // (16 // rem)), 1024, 16), dtype=np.uint32)
        for c in range(nt):
            j = (c % (16 // rem)) * rem
            block[c // (16 // rem), :, j : j + rem] = (f[full * 16 :, c] & 3).T
        chunks.append(words(block, np.arange(16) * 2))
    low = b"".join(chunks)
    if bits == 2:
        return low, b""
    hi, chunks = f >> 2, []
    full32 = kt // 32
    if full32:
        block = hi[: full32 * 32].reshape(full32, 32, nt, 1024).transpose(0, 2, 3, 1)
        chunks.append(words(block, np.arange(32)))
    if full % 2:
        block = np.zeros((-(-nt // 2), 1024, 32), dtype=np.uint32)
        for c in range(nt):
            block[c // 2, :, (c % 2) * 16 : (c % 2 + 1) * 16] = hi[
                full32 * 32 : full32 * 32 + 16, c
            ].T
        chunks.append(words(block, np.arange(32)))
    if rem:
        block = np.zeros((-(-nt // (32 // rem)), 1024, 32), dtype=np.uint32)
        for c in range(nt):
            j = (c % (32 // rem)) * rem
            block[c // (32 // rem), :, j : j + rem] = hi[full * 16 :, c].T
        chunks.append(words(block, np.arange(32)))
    return low, b"".join(chunks)


def pack_scales(sc_ng):
    n, g = sc_ng.shape
    if n == 0:
        return b""
    nt = n // TILE
    chunks = []
    for start in range(0, g, 32):
        s = sc_ng[:, start : start + 32].T
        r = len(s)
        s = s.reshape(r, nt, 32).transpose(1, 0, 2)
        parts = [s[:, :16, :16], s[:, :16, 16:]]
        if r > 16:
            parts += [s[:, 16:, :16], s[:, 16:, 16:]]
        chunks.append(
            np.concatenate([p.reshape(nt, -1) for p in parts], axis=1)
            .astype("<u2")
            .tobytes()
        )
    return b"".join(chunks)


_MASK_CACHE: dict[tuple[int, int, int, int, int], tuple[bytes, bytes, bytes]] = {}


def _gu_masks(h: int, stride: int, n: int, slot: int, bits: int):
    key = (h, stride, n, slot, bits)
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        return cached
    mask = np.zeros((h, stride * n * TILE), np.uint8)
    smask = np.zeros((stride * n * TILE, h // 64), "<u2")
    fill = (1 << bits) - 1
    for tile in range(n):
        dst = slice((stride * tile + slot) * TILE, (stride * tile + slot + 1) * TILE)
        mask[:, dst] = fill
        smask[dst] = 65535
    low_mask, high_mask = pack_codes(mask, bits)
    scale_mask = pack_scales(smask)
    res = (low_mask, high_mask, scale_mask)
    _MASK_CACHE[key] = res
    return res


def quant_codes(w, bits):
    """Compute FWHT-128 rotated Strata codes and BF16 G64 scales directly."""
    try:
        import torch

        x = torch.from_numpy(np.array(w, dtype=np.float32, copy=True, order="C")).reshape(-1, 128)
        for step in (1, 2, 4, 8, 16, 32, 64):
            y = x.view(-1, 128 // (2 * step), 2, step)
            a, b = y[:, :, 0, :], y[:, :, 1, :]
            x = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        grouped = (x * float(np.float32(128**-0.5))).view(-1, 64)
        levels = (1 << bits) - 1
        half = float(levels) * 0.5
        eff = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / half
        for _ in range(4):
            q = (grouped / eff + half).round().clamp_(0.0, float(levels)) - half
            num = (grouped * q).sum(dim=-1, keepdim=True)
            den = (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            eff = (num / den).clamp_min(1e-8)
        code = (
            (grouped / eff + half)
            .round()
            .clamp_(0.0, float(levels))
            .to(torch.uint8)
            .reshape(w.shape)
            .numpy()
        )
        u32 = (
            (eff * 0.5)
            .view(torch.int32)
            .numpy()
            .view(np.uint32)
            .reshape(w.shape[0], w.shape[1] // 64)
        )
        scales = (
            (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1)))
            >> np.uint32(16)
        ).astype("<u2")
        return code, scales
    except ImportError:
        rotated = fwht128(w)
        levels = (1 << bits) - 1
        half = np.float32(levels / 2)
        grouped = rotated.reshape(*rotated.shape[:-1], -1, 64)
        eff = (
            np.maximum(np.max(np.abs(grouped), axis=-1, keepdims=True), np.float32(1e-8))
            / half
        )
        for _ in range(4):
            q = np.clip(np.rint(grouped / eff + half), np.float32(0), np.float32(levels)) - half
            num = (grouped * q).sum(axis=-1, keepdims=True)
            den = np.maximum((q * q).sum(axis=-1, keepdims=True), np.float32(1e-8))
            eff = np.maximum(num / den, np.float32(1e-8))
        code = (
            np.clip(np.rint(grouped / eff + half), np.float32(0), np.float32(levels))
            .astype(np.uint8)
            .reshape(w.shape)
        )
        scales = bf16_bits(eff * np.float32(0.5)).reshape(w.shape[0], w.shape[1] // 64)
        return code, scales


@dataclass(frozen=True)
class Segment:
    codec: str
    weight: int
    scale: int
    high: int
    lengths: tuple[int, int, int]


class BankImage:
    """Deterministic addresses make replaying an interrupted shard idempotent."""

    def __init__(self, prefix, h, i, e, codecs, *, cpb=10, ps=None, relu2=False):
        self.prefix, self.h, self.i, self.e = Path(prefix), h, i, e
        self.cpb, self.ps = cpb, ps or gu_parallelism(i)
        self.relu2 = relu2
        if min(h, i, e, cpb, self.ps) < 1 or h % 128 or i % 128 or e % 4:
            raise ValueError("EP4 requires H/I % 128 == 0 and E % 4 == 0")
        self.codecs = tuple(codecs)
        if len(codecs) != e or not set(codecs) <= CODECS.keys():
            raise ValueError("One supported codec is required for every expert")
        mixed = self.prefix.suffix == ".mckp"
        suffix = "" if self.ps == 1 or mixed else f"_ps{self.ps}"
        self.bin = Path(f"{prefix}.bh_ep4{suffix}.bin")
        self.json = self.bin.with_suffix(".json")
        self.segments = {}
        sizes = {p: np.zeros((CHIPS, BANKS), dtype=np.int64) for p in ("gu", "dn")}
        metas = {p: np.zeros((CHIPS, e * BANKS, 16), dtype="<u4") for p in sizes}
        for m in metas.values():
            m[:, :, 0] = 255
        for expert, codec in enumerate(codecs):
            rank = expert % CHIPS
            for bank in range(BANKS):
                for part, k, n in (
                    (
                        "gu",
                        h,
                        (
                            bank_columns(i)[bank][1]
                            if relu2
                            else gu_columns(i, expert, bank)[1] * 2
                        )
                        * TILE,
                    ),
                    ("dn", i, bank_columns(h)[bank][1] * TILE),
                ):
                    if codec == "bfp4_r":
                        lengths = (k // TILE * (n // TILE) * 576, 0, 0)
                    else:
                        lengths = code_bytes(k, n, CODECS[codec])
                    offsets = []
                    for length in lengths:
                        offsets.append(int(sizes[part][rank, bank]) if length else 0)
                        sizes[part][rank, bank] += align64(length)
                    seg = Segment(codec, *offsets, lengths)
                    self.segments[part, expert, bank] = seg
                    metas[part][rank, expert * BANKS + bank, :4] = [
                        CODECS[codec],
                        *offsets,
                    ]
        self.meta = {
            "H": h,
            "I": i,
            "E": e,
            "banks": BANKS,
            "chips": CHIPS,
            "dn_cpb": cpb,
            "gu_ps": self.ps,
            "gu_r": 256,
            "dn_r": 256,
            "activation": "relu2" if relu2 else "silu",
            "tensors": {},
        }
        pos = 0
        for part in ("gu", "gu_meta", "dn", "dn_meta"):
            if part.endswith("meta"):
                shape = (CHIPS, e * BANKS, 64)
            else:
                width = max(64, align64(-(-int(sizes[part].max()) // 256)))
                self.meta[part + "_wrow"] = width
                shape = (CHIPS, 256, BANKS * width)
            length = prod(shape)
            self.meta["tensors"][part] = {
                "off": pos,
                "nbytes": length,
                "shape": list(shape),
            }
            pos += length
        self.nbytes, self.metas = pos, metas
        self._lock = threading.Lock()

    def create(self):
        self.bin.parent.mkdir(parents=True, exist_ok=True)
        with self.bin.open("xb") as file:
            file.truncate(self.nbytes)
            for part, meta in self.metas.items():
                file.seek(self.meta["tensors"][part + "_meta"]["off"])
                file.write(meta.tobytes())
            file.flush()
            os.fsync(file.fileno())
        self._mixed_header()
        atomic_json(self.json, self.meta)

    def _mixed_header(self):
        # The upstream mixed loader reads this file before looking for the DMA image.
        if self.prefix.suffix != ".mckp":
            return
        path = Path(f"{self.prefix}.json")
        header = {
            "H": self.h,
            "I": self.i,
            "E": self.e,
            "records": [],
            "dma_only": True,
        }
        if not path.exists():
            atomic_json(path, header)
        elif json.loads(path.read_text()) != header:
            raise ValueError(f"Incompatible mixed-store manifest: {path}")

    def verify(self):
        if (
            json.loads(self.json.read_text()) != self.meta
            or self.bin.stat().st_size != self.nbytes
        ):
            raise ValueError(f"Incompatible or truncated expert image: {self.bin}")
        self._mixed_header()

    def _write(self, file, part, rank, bank, off, raw, mask=None):
        width = self.meta[part + "_wrow"]
        rows = self.meta[part + "_r"]
        base = self.meta["tensors"][part]["off"] + rank * rows * BANKS * width
        data = memoryview(raw).cast("B")
        while data:
            row, col = divmod(off, width)
            count = min(len(data), width - col)
            if row >= rows:
                raise ValueError("Bank write exceeds its reserved image")
            target = base + row * BANKS * width + bank * width + col
            file.seek(target)
            chunk = data[:count]
            if mask is not None:
                old = np.frombuffer(file.read(count), np.uint8)
                m = np.frombuffer(mask[:count], np.uint8)
                chunk = ((old & ~m) | (np.frombuffer(chunk, np.uint8) & m)).tobytes()
                file.seek(target)
                mask = mask[count:]
            file.write(chunk)
            data, off = data[count:], off + count

    def prepare_projection(self, expert, projection, value):
        """Compute deterministic bank writes without touching disk (thread-safe)."""
        if not 0 <= expert < self.e or projection not in {"gate", "up", "down"}:
            raise ValueError("Invalid expert projection")
        if self.relu2 and projection == "gate":
            raise ValueError("ReLU² has no gate projection")
        shape = (self.h, self.i) if projection == "down" else (self.i, self.h)
        w = np.asarray(value, dtype=np.float32)
        if w.shape != shape or not np.isfinite(w).all():
            raise ValueError(f"Expected finite {shape}, got {w.shape}")
        codec, rank = self.codecs[expert], expert % CHIPS
        part = "dn" if projection == "down" else "gu"
        if codec == "bfp4_r":
            tiles = np.frombuffer(_pack_tile(fwht128(w).T, 4), np.uint8).reshape(
                shape[1] // TILE, shape[0] // TILE, 576
            )
        else:
            q, sc = quant_codes(w, CODECS[codec])
        writes = []
        for bank in range(BANKS):
            seg = self.segments[part, expert, bank]
            if part == "dn" or self.relu2:
                output = self.h if part == "dn" else self.i
                col, n = bank_columns(output)[bank]
                if codec == "bfp4_r":
                    chunks = [
                        tiles[:, start : start + count].tobytes()
                        for b, start, count in core_slices(output, self.cpb)
                        if b == bank
                    ]
                    writes.append(
                        (part, rank, bank, seg.weight, b"".join(chunks), None)
                    )
                else:
                    low, high = pack_codes(
                        q[col * TILE : (col + n) * TILE].T, CODECS[codec]
                    )
                    writes.append((part, rank, bank, seg.weight, low, None))
                    writes.append(
                        (
                            part,
                            rank,
                            bank,
                            seg.scale,
                            pack_scales(sc[col * TILE : (col + n) * TILE]),
                            None,
                        )
                    )
                    if high:
                        writes.append((part, rank, bank, seg.high, high, None))
                continue
            col, n = gu_columns(self.i, expert, bank)
            stride = 1 if self.relu2 else 2
            slot = 0 if projection == "gate" or self.relu2 else 1
            if codec == "bfp4_r":
                bp, rem = divmod(n, self.ps)
                offset = seg.weight
                for ps in range(self.ps):
                    cnt = bp + (ps < rem)
                    start = ps * bp + min(ps, rem)
                    if not cnt:
                        continue
                    block = np.zeros((self.h // TILE, stride * cnt, 576), np.uint8)
                    mask = np.zeros_like(block)
                    block[:, slot::stride] = tiles[
                        :, col + start : col + start + cnt
                    ]
                    mask[:, slot::stride] = 255
                    writes.append(
                        (
                            part,
                            rank,
                            bank,
                            offset,
                            block.tobytes(),
                            mask.tobytes(),
                        )
                    )
                    offset += block.nbytes
            else:
                codes = np.zeros((self.h, stride * n * TILE), np.uint8)
                scales = np.zeros((stride * n * TILE, self.h // 64), "<u2")
                for tile in range(n):
                    src = slice((col + tile) * TILE, (col + tile + 1) * TILE)
                    dst = slice(
                        (stride * tile + slot) * TILE,
                        (stride * tile + slot + 1) * TILE,
                    )
                    codes[:, dst], scales[dst] = q[src].T, sc[src]
                low, high = pack_codes(codes, CODECS[codec])
                low_mask, high_mask, scale_mask = _gu_masks(
                    self.h, stride, n, slot, CODECS[codec]
                )
                writes.append((part, rank, bank, seg.weight, low, low_mask))
                writes.append(
                    (
                        part,
                        rank,
                        bank,
                        seg.scale,
                        pack_scales(scales),
                        scale_mask,
                    )
                )
                if high:
                    writes.append((part, rank, bank, seg.high, high, high_mask))
        return writes

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def apply_writes(self, writes):
        with self._lock:
            with self.bin.open("r+b", buffering=0) as file:
                for part, rank, bank, off, raw, mask in writes:
                    self._write(file, part, rank, bank, off, raw, mask)

    def write_projection(self, expert, projection, value):
        """No full layer, full raw shard, or intermediate expert store is materialized."""
        self.apply_writes(self.prepare_projection(expert, projection, value))

def atomic_json(path, data):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as file:
        json.dump(data, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_image(path):
    path = Path(path)
    m = json.loads(path.read_text())
    if (
        not REQUIRED <= m.keys()
        or (m["chips"], m["banks"]) != (4, 8)
        or any(
            type(m[name]) is not int or m[name] <= 0 for name in REQUIRED - {"tensors"}
        )
        or m["H"] % 128
        or m["I"] % 128
        or m["E"] % 4
        or m["gu_wrow"] % 64
        or m["dn_wrow"] % 64
        or set(m["tensors"]) != {"gu", "gu_meta", "dn", "dn_meta"}
    ):
        raise ValueError("Incompatible Strata EP4 header")
    position = 0
    for name in ("gu", "gu_meta", "dn", "dn_meta"):
        t = m["tensors"][name]
        expected = (
            [4, m["E"] * 8, 64]
            if name.endswith("meta")
            else [4, m[name + "_r"], 8 * m[name + "_wrow"]]
        )
        if (
            t["shape"] != expected
            or t["off"] != position
            or t["nbytes"] != prod(expected)
        ):
            raise ValueError(f"Incompatible tensor descriptor: {name}")
        position += t["nbytes"]
    if path.with_suffix(".bin").stat().st_size != position:
        raise ValueError("Truncated Strata EP4 binary")
    return m


def loader_schema(source):
    """Read literal metadata accesses from the actual upstream loader functions."""
    tree = ast.parse(Path(source).read_text())
    result = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "pack_layer_from_bfp4_store",
            "pack_layer_from_mixed_store",
            "pack_layer_from_mckp_store",
        }:
            result[node.name] = {
                x.slice.value
                for x in ast.walk(node)
                if isinstance(x, ast.Subscript)
                and isinstance(x.value, ast.Name)
                and x.value.id == "epm"
                and isinstance(x.slice, ast.Constant)
            }
    return result
