# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Load Glimmer's calibrated signed nibbles and G64 BF16 scales into native banks."""

import numpy as np


FORMAT = "glimmer_bfp4_g64_v1"
CHIP_COUNTS = (1, 2, 4)
SKIP_EXPERT = 255


def native_tiles(packed, n, k):
    """Convert biased codes to sign and magnitude in native tile face order."""
    codes = np.empty((n, k), dtype=np.uint8)
    lut = np.array([15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7, 255], dtype=np.uint8)
    codes[:, ::2] = lut[packed & 15]
    codes[:, 1::2] = lut[packed >> 4]
    if codes.max() > 15:
        raise ValueError("invalid calibrated Glimmer nibble")
    faces = codes.reshape(n // 32, 2, 16, k // 32, 2, 16).transpose(0, 3, 4, 1, 5, 2)
    flat = faces.reshape(n // 32, k // 32, 1024)
    tiles = np.empty((*flat.shape[:2], 576), dtype=np.uint8)
    tiles[..., :64] = 129
    tiles[..., 64:] = flat[..., ::2] | (flat[..., 1::2] << 4)
    return tiles


def native_arrays(path, chips):
    import torch
    from safetensors import safe_open

    from tt_strata.format.tensix_format import CODEC_S3K, pack_scales_compact_bank
    from . import weight_sums

    if chips not in CHIP_COUNTS:
        raise ValueError("calibrated Glimmer supports EP1, EP2 and EP4")
    arrays = []
    with safe_open(path, framework="pt") as file:
        for part, n, k, cols in (("gu", 2560, 6656, 10), ("dn", 6656, 1280, 26)):
            q = weight_sums.tensor(path, part + ".q", lambda: file.get_tensor(part + ".q"))
            s = weight_sums.tensor(path, part + ".s", lambda: file.get_tensor(part + ".s"))
            if (q.dtype != torch.uint8 or q.shape != (16, n, k // 2)
                    or s.dtype != torch.bfloat16 or s.shape != (16, n, k // 64)):
                raise ValueError(f"{path}: invalid calibrated Glimmer {part} dimensions")
            size = cols * (k // 32) * 576
            stride = cols * (k // 32) * (576 + 32)
            dst = np.empty((chips, 8, 16 // chips, stride), dtype=np.uint8)
            headers = np.zeros((chips, 16, 8, 16), dtype="<u4")
            headers[..., 0] = SKIP_EXPERT
            for e in range(16):
                rank, local = e % chips, e // chips
                levels, scales = q[e], s[e]
                if part == "gu":
                    # Keep each gate tile beside its corresponding up tile.
                    levels = levels.reshape(2, 40, 32, -1).transpose(0, 1).reshape(n, -1)
                    scales = scales.reshape(2, 40, 32, -1).transpose(0, 1).reshape(n, -1)
                tiles = native_tiles(levels.numpy(), n, k).reshape(8, size)
                for bank in range(8):
                    index = (bank - e) % 8 if part == "gu" else bank
                    start = index * cols * 32
                    data = dst[rank, bank, local]
                    data[:size] = tiles[index]
                    data[size:] = pack_scales_compact_bank(scales[start:start + cols * 32]).numpy()
                    # The native readers use the S3_K descriptor tag to select
                    # fixed-exponent BFP4 tiles followed by compact G64 scales.
                    headers[rank, e, bank, :3] = CODEC_S3K, local * stride, local * stride + size
            pages = dst.reshape(chips, 8, -1, 2048).transpose(0, 2, 1, 3)
            arrays.extend((pages.reshape(chips, -1, 8 * 2048), headers.view(np.uint8).reshape(chips, 128, 64)))
    return arrays


def pack_layer(device, path, chips):
    from . import glimmer_codes, strata_moe, weight_sums

    arrays, = weight_sums.derived(path, f"{FORMAT}_ep{chips}", lambda: (native_arrays(path, chips),))
    gu, gum, dn, dnm = arrays
    native = glimmer_codes.upload_native(device, (("gu", gu, gum), ("dn", dn, dnm)))
    if chips == 4:
        native.update(glimmer_codes.local_plan(device, gum, dnm))
    bank_cols = [(26 * i, 26) for i in range(8)]
    pack = dict(E=16, E_loc=16 // chips, chips=chips, H=6656, I=1280, banks=8, gu_ps=2, dn_cpb=10,
                bank_cols=bank_cols, core_slices=strata_moe._dn_core_slices(bank_cols, 10),
                inv_sxd=None, inv_sxd_unit=True, is_bfp4_only=False, routed_codecs=frozenset(),
                act_mode="swiglu", mckp_decode_only=0, calibrated_glimmer=True,
                glimmer_gu_native=True, glimmer_dn_native=True,
                per_chip_bytes=native["native_bytes"], total_bytes=native["native_bytes"] * chips)
    pack.update(native)
    for key in ("gu", "gu_meta", "dn", "dn_meta"):
        pack[key] = native["native_" + key]
    return pack
