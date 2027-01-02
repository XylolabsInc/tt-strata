# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Optional EP1 and EP4 decode images. Keep the Strata scales and expert order."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _planes(bank, start, cols, kt, bits):
    """Invert pack_strata_bank_codes, including the shared last packet."""
    span = 32 // bits
    full, tail = divmod(kt, span)
    out = np.empty((cols, kt, 1024), dtype=np.uint8)

    def expand(offset, count, width, dest):
        src = bank[offset:offset + 4096 * count].view("<u4").reshape(count, 1024)
        shifts = np.arange(width, dtype=np.uint32) * bits
        np.right_shift(src[:, None], shifts[None, :, None], out=dest, casting="unsafe")
        dest &= (1 << bits) - 1

    for p in range(full):
        expand(start + p * cols * 4096, cols, span, out[:, p * span:(p + 1) * span])
    if tail:
        count = (cols * tail + span - 1) // span
        tmp = np.empty((count, span, 1024), dtype=np.uint8)
        expand(start + full * cols * 4096, count, span, tmp)
        out[:, -tail:] = tmp.reshape(-1, tail, 1024)[:cols]
    return out


def _expand(bank, header, dest):
    codec, lo, scales, hi = map(int, header[:4])
    cols, kt, _ = dest.shape
    codes = _planes(bank, lo, cols, kt, 2)
    if codec == 3:
        codes |= _planes(bank, hi, cols, kt, 1) << 2
        lut = np.array([15, 13, 11, 9, 1, 3, 5, 7], dtype=np.uint8)
    elif codec == 2:
        lut = np.array([11, 9, 1, 3], dtype=np.uint8)
    else:
        raise ValueError(f"unsupported Glimmer codec {codec}")
    # The sign bit is 8. Magnitude units are 2**(exponent-129).
    nib = lut[codes]
    dest[..., :64] = 129
    dest[..., 64:] = nib[..., ::2] | (nib[..., 1::2] << 4)
    return bank[scales:scales + cols * kt * 32]


def native_image(part, image, meta):
    """Return a width-sharded uint8 array and updated 64-byte descriptors."""
    cols, kt = {"gu": (10, 208), "dn": (26, 40)}[part]
    chips, rows, width = image.shape
    banks = 8
    if chips not in (1, 4) or width % (banks * 64) or meta.shape != (chips, 128, 64):
        raise ValueError("expected Glimmer EP1 or EP4 bank image")
    local_count = 16 // chips
    src = image.reshape(chips, rows, banks, -1)
    headers = meta.copy().view("<u4").reshape(chips, 16, banks, 16)
    stride = cols * kt * (576 + 32)
    # 64-byte aligned pages, no padding inside or between experts.
    pages = local_count * stride // 2048
    assert pages * 2048 == local_count * stride
    dst = np.empty((chips, pages, banks, 2048), dtype=np.uint8)

    def convert(index):
        rank, b = divmod(index, banks)
        bank = src[rank, :, b].flatten()
        local = headers[rank, :, b]
        experts = np.flatnonzero(local[:, 0] != 255)
        if len(experts) != local_count:
            raise ValueError(f"expected {local_count} local experts per rank")
        data = np.empty(local_count * stride, dtype=np.uint8)
        for i, expert in enumerate(experts):
            row = local[expert]
            start = i * stride
            s = start + cols * kt * 576
            tiles = data[start:s].reshape(cols, kt, 576)
            data[s:start + stride] = _expand(bank, row, tiles)
            row[1:4] = start, s, 0
        dst[rank, :, b] = data.reshape(pages, -1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(convert, range(chips * banks)))
    return dst.reshape(chips, pages, -1), headers.view(np.uint8).reshape(meta.shape)


def _local_ids(gu_meta, dn_meta):
    # Derive ownership from the store, including non-contiguous placements.
    def active(meta):
        return meta.view("<u4").reshape(4, 16, 8, 16)[..., 0] != 255

    gu, dn = active(gu_meta), active(dn_meta)
    local = gu[:, :, 0]
    if (not np.array_equal(gu, dn) or not np.all(gu == local[..., None])
            or not np.all(local.sum(axis=1) == 4) or not np.all(local.sum(axis=0) == 1)):
        raise ValueError("Glimmer requires the same four local experts in every GU and DN bank")
    ids = np.full((4, 1, 1, 32), 0xFFFF, dtype=np.uint16)
    for rank in range(4):
        ids[rank, 0, 0, :4] = np.flatnonzero(local[rank])
    return ids


def local_plan(device, gu_meta, dn_meta):
    import torch
    import ttnn

    ids = _local_ids(gu_meta, dn_meta)
    device_ids = ttnn.from_torch(
        torch.from_numpy(ids), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
    )
    return dict(local_ids=device_ids, local_experts=tuple(map(tuple, ids[:, 0, 0, :4].tolist())))


def upload(device, parts, gu, gum, dn, dnm):
    images = {"gu": (gu, gum), "dn": (dn, dnm)}
    return upload_native(device, ((part, *native_image(part, *images[part])) for part in parts))


def upload_native(device, images):
    import torch
    import ttnn
    from .strata_moe import _bank_pages

    result = {}
    size = 0
    for part, image, meta in images:
        chips = image.shape[0]
        shard = {"mesh_mapper": ttnn.ShardTensorToMesh(device, dim=0)} if chips > 1 else {}
        data, mc = _bank_pages(image, image.shape[1], image.shape[2] // 8, 8)
        for suffix, tensor, config in (("", data, mc), ("_meta", torch.from_numpy(meta), ttnn.DRAM_MEMORY_CONFIG)):
            result[f"native_{part}{suffix}"] = ttnn.from_torch(
                tensor[0] if chips == 1 else tensor, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device, memory_config=config, **shard,
            )
        ttnn.synchronize_device(device)
        size += (image.nbytes + meta.nbytes) // chips
    return {**result, "native_bytes": size}
