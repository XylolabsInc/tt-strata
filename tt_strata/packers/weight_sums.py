# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Write `weight_sums.json` for a finished pack: one sum per tensor and chip, for the check while the pack is loaded.

Run it on the machine that made the pack, before SHA256SUMS is written:
    python -m tt_strata.packers.weight_sums STORE
"""

import argparse
import json
from pathlib import Path
import time

from tt_strata.kernels import weight_sums as ws


def _image(path: Path) -> dict:
    meta = json.loads(path.with_suffix(".json").read_text())
    chips = int(meta.get("chips", 4))
    return {name: ws.file_sums(path, t["off"], t["nbytes"], chips if len(t["shape"]) == 3 and t["shape"][0] == chips else 1)
            for name, t in meta["tensors"].items()}


def _five_trit(path: Path) -> dict:
    from tt_strata.kernels.v2 import trit

    if json.loads(path.with_suffix(".json").read_text()).get("group_size") != 128:
        return {}
    image = trit.read_image(str(path).removesuffix(".bh_ep4.bin"))
    meta = image.sidecar
    from tt_strata.kernels.strata_moe_tp4i import dn_bank_cols, dn_core_slices

    slices = dn_core_slices(dn_bank_cols(meta["H"], meta["banks"]), meta["dn_cpb"])
    arrays, schema = trit.prepare(image.prefix, image.manifest, meta, image.arrays, slices, dn_cpb=meta["dn_cpb"], appended=False)
    return {f"{n}@{trit.S15_5TRIT_T_LAYOUT}": ws.array_sums(a, 4) for n, a in zip(ws.PARTS, arrays)} if schema.get("trit_parts") else {}


def _split(path: Path, config: dict) -> dict:
    from tt_strata.packers.prepack_glm53_bh_ep4 import transcode_ep4_to_tp4i
    from tt_strata.runners.expert_sharding import mckp_tp4i_shape, tp4i_layout, tp4i_source

    prefix = Path(str(path).removesuffix(".bh_ep4.bin"))
    try:
        shape = mckp_tp4i_shape(config)
        if tp4i_source(prefix, shape) != "bh_ep4":
            return {}
    except (KeyError, ValueError):
        return {}  # this model isn't split
    packed = transcode_ep4_to_tp4i(prefix, shape)
    return {f"{n}@{tp4i_layout(shape)}": ws.array_sums(packed[n], 4) for n in ws.PARTS}


def _slices(path: Path) -> dict:
    from tt_strata.kernels.strata_moe_tp4i import SLICES_LAYOUT, transcode_ep4_slice_files

    prefixes = [str(path).removesuffix(".bh_ep4.bin").replace("_s0.mckp", f"_s{i}.mckp") for i in range(4)]
    try:
        packed = transcode_ep4_slice_files(prefixes)
    except (OSError, KeyError, ValueError) as error:
        print(f"[weight sums] {path.name}: no sums for the split layout ({error})", flush=True)
        return {}
    return {f"{n}@{SLICES_LAYOUT}": ws.array_sums(packed[n], 4) for n in ws.PARTS}


def _dense(path: Path) -> dict:
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    return {name: ws.file_sums(path, 8 + size + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0])
            for name, t in header.items() if name != "__metadata__"}


def extend(root):
    """Add the files that a list doesn't name yet, for a step that adds images to a pack. Without a list it does nothing."""
    root = Path(root)
    if (root / ws.NAME).is_file():
        write(root, set(json.loads((root / ws.NAME).read_text())["files"]))


def write(root, known: set | None = None) -> Path | None:
    root = Path(root)
    target, files, start = root / ws.NAME, {}, time.monotonic()
    if known is None:
        target.unlink(missing_ok=True)  # an old list must not judge the new files
        ws._list.cache_clear()
    config = root / "config.json"
    config = json.loads(config.read_text()) if config.is_file() else {}
    config = config.get("text_config", config)
    for path in sorted(p for d in (root, *(x for x in root.iterdir() if x.is_dir() and x.name[0] != ".")) for p in d.iterdir()):
        name = str(path.relative_to(root))
        if name in (known or ()):
            continue
        if path.suffix == ".safetensors":
            files[name] = _dense(path)
        elif path.suffix == ".bin" and ".bh_" in path.name and path.with_suffix(".json").is_file():
            files[name] = _image(path)
            if path.name.endswith("_s0.mckp.bh_ep4.bin"):
                files[name] |= _slices(path)
            elif path.name.endswith(".mckp.bh_ep4.bin") and "_s" not in path.name:
                files[name] |= _five_trit(path) | _split(path, config)
        else:
            continue
        print(f"[weight sums] {name}: {len(files[name])}", flush=True)
    if known is not None and not files:
        return target
    if not files:
        print(f"[weight sums] {root} holds no safetensors file and no expert image, so there is no list", flush=True)
        return None
    ws.save(root, files, add=known is not None)
    print(f"[weight sums] {target}: {sum(map(len, files.values()))} tensors in {len(files)} files, {time.monotonic() - start:.0f} s", flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path)
    write(parser.parse_args().store)
