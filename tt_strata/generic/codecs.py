# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""NumPy implementations of the tt-strata tile and GLM53 compact expert codecs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layout import CODEC_BPW, TILE_BYTES, encoded_shape, matrix_bytes


@dataclass(frozen=True)
class Encoded:
    data: bytes
    shape: tuple[int, ...]
    padded: tuple[int, ...]
    codec: str


def bf16_bits(value):
    words = np.asarray(value, dtype="<f4").view("<u4")
    return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype("<u2")


def bf16_float(words):
    return (np.asarray(words, dtype="<u2").astype("<u4") << np.uint32(16)).view("<f4")


def fwht128(value):
    """Orthonormal Sylvester FWHT on consecutive groups of 128 input columns."""
    if value.shape[-1] % 128:
        raise ValueError("FWHT requires a multiple of 128 input columns")
    x = np.array(value, dtype=np.float32, copy=True, order="C")
    for step in (1, 2, 4, 8, 16, 32, 64):
        y = x.reshape(*x.shape[:-1], -1, 2, step)
        a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :], y[..., 1, :] = a + b, a - b
    return x * np.float32(128 ** -0.5)


def _faces(x):
    rows, cols = x.shape
    return x.reshape(rows // 32, 2, 16, cols // 32, 2, 16).transpose(
        0, 3, 1, 4, 2, 5,
    ).reshape(rows // 32, cols // 32, 64, 16)


def _unface(x):
    rt, ct = x.shape[:2]
    return x.reshape(rt, ct, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(rt * 32, ct * 32)


def _pack_tile(x, bits):
    faces = _faces(x)
    peak = np.max(np.abs(faces), axis=-1)
    _, exponent = np.frexp(peak)
    shared = np.where(peak > 0, np.clip(exponent + 126, 1, 254), 0)
    offset = 127 + (bits - 2)
    step = np.ldexp(1.0, shared - offset)
    bump = (np.rint(peak / step) >= (1 << (bits - 1))) & (shared < 254)
    shared += bump
    step = np.ldexp(1.0, shared - offset)
    largest = (1 << (bits - 1)) - 1
    mag = np.clip(np.rint(np.abs(faces) / step[..., None]), 0, largest).astype(np.uint8)
    code = mag | ((np.signbit(faces) & (mag != 0)).astype(np.uint8) << (bits - 1))
    flat = code.reshape(*code.shape[:2], 1024)
    body = flat if bits == 8 else (flat[..., ::2] | (flat[..., 1::2] << 4))
    return np.concatenate((shared.astype(np.uint8), body), axis=-1).tobytes()


_BFP_STEP_LUT = {
    bits: np.where(
        np.arange(256, dtype=np.int16) > 0,
        np.ldexp(np.float32(1.0), np.arange(256, dtype=np.int16) - 127 - (bits - 2)),
        np.float32(0.0),
    ).astype(np.float32)
    for bits in (4, 8)
}
_BFP4_NIBBLE = np.array([i if i < 8 else -(i - 8) for i in range(16)], dtype=np.float32)
_BFP4_PAIR_LUT = np.stack(
    (_BFP4_NIBBLE[np.arange(256) & 15], _BFP4_NIBBLE[np.arange(256) >> 4]), axis=-1
).astype(np.float32)
_BFP8_CODE_LUT = np.array([i if i < 128 else -(i - 128) for i in range(256)], dtype=np.float32)


def _unpack_tile(raw, shape, bits):
    rows, cols = shape
    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(rows // 32, cols // 32, -1)
    shared, codes = tiles[..., :64], tiles[..., 64:]
    if bits == 4:
        value = _BFP4_PAIR_LUT[codes].reshape(rows // 32, cols // 32, 64, 16)
    else:
        value = _BFP8_CODE_LUT[codes].reshape(rows // 32, cols // 32, 64, 16)
    value *= _BFP_STEP_LUT[bits][shared][..., None]
    return _unface(value)


def _quant_strata_rotated(rotated, bits):
    levels = (1 << bits) - 1
    try:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(rotated, dtype=np.float32))
        grouped = x.reshape(-1, 64)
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
            .reshape(rotated.shape)
            .numpy()
        )
        u32 = (
            (eff * 0.5)
            .view(torch.int32)
            .numpy()
            .view(np.uint32)
            .reshape(*rotated.shape[:-1], rotated.shape[-1] // 64)
        )
        scales = (
            (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1)))
            >> np.uint32(16)
        ).astype("<u2")
        return code, scales
    except ImportError:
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
            .reshape(rotated.shape)
        )
        scales = bf16_bits(eff * np.float32(0.5)).reshape(
            *rotated.shape[:-1], rotated.shape[-1] // 64
        )
        return code, scales


def _pack_strata(rotated, bits):
    code, scales = _quant_strata_rotated(rotated, bits)
    flat = code.ravel()
    low = flat.reshape(-1, 4) & 3
    low_bytes = (low[:, 0] | (low[:, 1] << 2) | (low[:, 2] << 4) | (low[:, 3] << 6)).tobytes()
    high_bytes = np.packbits(flat >> 2, bitorder="little").tobytes() if bits == 3 else b""
    return low_bytes + high_bytes + scales.tobytes()


def _unpack_strata(raw, shape, bits):
    rows, cols = shape
    n = rows * cols
    low = np.frombuffer(raw, dtype=np.uint8, count=n // 4)
    code = ((low[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).ravel()
    if bits == 3:
        hi = np.frombuffer(raw, dtype=np.uint8, count=n // 8, offset=n // 4)
        code |= np.unpackbits(hi, bitorder="little") << 2
    scale = bf16_float(np.frombuffer(raw, dtype="<u2", offset=n * bits // 8))
    return ((2.0 * code.astype(np.float32) - ((1 << bits) - 1)).reshape(-1, 64) * scale[:, None]).reshape(shape)


def encode_matrix(value, codec):
    """Encode one HF [out, in] matrix. Native GPT-OSS groups 16 input columns."""
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or not min(x.shape) or not np.all(np.isfinite(x)):
        raise ValueError(f"Expected a finite nonempty weight matrix, got {x.shape}")
    rows, cols = padded = encoded_shape(x.shape, codec)
    if x.shape != padded:
        x = np.pad(x, [(0, rows - x.shape[0]), (0, cols - x.shape[1])])
    rotated = fwht128(x) if codec in CODEC_BPW else x
    if codec in TILE_BYTES:
        physical = rotated if codec == "bfp4_i" else rotated.T
        data = _pack_tile(physical, 8 if codec == "bfp8" else 4)
    else:
        data = _pack_strata(rotated, {"s2_k": 2, "s3_k": 3}[codec])
    if len(data) != matrix_bytes(value.shape, codec):
        raise ValueError(f"Unexpected encoded length for {codec}")
    return Encoded(data, tuple(value.shape), padded, codec)


def decode_matrix(data, shape, codec, *, rotated=False):
    padded = encoded_shape(shape, codec)
    if len(data) != matrix_bytes(shape, codec):
        raise ValueError(f"Bad {codec} payload length for {shape}")
    if codec == "bfp4_i":
        x = _unpack_tile(data, padded, 4)
    elif codec in TILE_BYTES:
        x = _unpack_tile(data, padded[::-1], 8 if codec == "bfp8" else 4).T
    else:
        x = _unpack_strata(data, padded, {"s2_k": 2, "s3_k": 3}[codec])
    if rotated:
        return x
    if codec in CODEC_BPW:
        x = fwht128(x)
    return np.ascontiguousarray(x[:shape[0], :shape[1]])


def _e2m1(blocks):
    table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    nibbles = np.stack((blocks & 15, blocks >> 4), axis=-1)
    return table[nibbles].reshape(*blocks.shape[:-1], 2 * blocks.shape[-1])


def dequant_mxfp4(blocks, scales):
    """Decode E2M1 (low nibble first) with one E8M0 power-of-two scale per 32 weights."""
    blocks, scales = np.asarray(blocks), np.asarray(scales)
    if blocks.dtype != np.uint8 or scales.dtype != np.uint8 or blocks.shape != (*scales.shape, 16):
        raise ValueError(f"Expected U8 MXFP4 blocks [..., 16] and matching scales, got {blocks.shape}/{scales.shape}")
    with np.errstate(over="ignore"):
        values = np.ldexp(_e2m1(blocks), scales.astype(np.int16)[..., None] - 127)
    values[scales == 255] = np.nan
    return values.reshape(*scales.shape[:-1], scales.shape[-1] * 32)


def dequant_fp8(bits):
    """Finite E4M3FN values as used in the FP8 safetensors checkpoints."""
    u = np.asarray(bits, dtype=np.uint8)
    exponent = ((u >> 3) & 15).astype(np.int16)
    mantissa = (u & 7).astype(np.float32) / 8
    value = np.where(exponent == 0, np.ldexp(mantissa, -6), np.ldexp(1 + mantissa, exponent - 7))
    value[(u & 127) == 127] = np.nan
    return np.where(u & 128, -value, value)


def dequant_mxfp8(bits, scales):
    """Decode matrix E4M3FN weights with one E8M0 scale per 32 inputs per row."""
    if (bits.dtype != np.uint8 or scales.dtype != np.uint8 or bits.ndim != 2
            or bits.shape[1] % 32 or scales.shape != (bits.shape[0], bits.shape[1] // 32)):
        raise ValueError(f"Invalid MXFP8 shape or dtype: {bits.shape}/{scales.shape}")
    with np.errstate(over="ignore"):
        value = np.ldexp(dequant_fp8(bits).reshape(*scales.shape, 32), scales.astype(np.int16)[..., None] - 127)
    value[scales == 255] = np.nan
    return value.reshape(bits.shape)


def dequant_nvfp4(packed, block_scale_bits, weight_global_scale):
    """Decode MiniMax's NVFP4 packed E2M1 with an E4M3 scale per 16 inputs."""
    if (packed.dtype != np.uint8 or block_scale_bits.dtype != np.uint8 or packed.ndim != 2
            or packed.shape[1] % 8 or block_scale_bits.shape != (packed.shape[0], packed.shape[1] // 8)):
        raise ValueError(f"Invalid NVFP4 shape or dtype: {packed.shape}/{block_scale_bits.shape}")
    glob = np.float32(weight_global_scale)
    if not np.isfinite(glob) or glob <= 0:
        raise ValueError(f"Invalid NVFP4 weight global scale: {glob}")
    local = dequant_fp8(block_scale_bits)
    # The global scale normalizes weights before the group quantizer. Invert it
    # after applying the decoded E4M3 group scale.
    value = _e2m1(packed).reshape(*local.shape, 16) * (local / glob)[..., None]
    return value.reshape(packed.shape[0], packed.shape[1] * 2)
