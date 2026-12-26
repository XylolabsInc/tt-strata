# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Publication and writer locking for Ling32 portable stores."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

PACK_FORMAT = 2


@contextmanager
def store_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "pack.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another Ling32 pack is writing {root}") from exc
        yield


def portable_pack_id(root: Path) -> str | None:
    state_path = root / "pack_state.json"
    if not state_path.exists():
        return None
    state = json.loads(state_path.read_bytes())
    if "source" not in state:
        return None
    if state.get("format") != PACK_FORMAT or not state.get("pack_id"):
        raise ValueError(f"{root}: rebuild the unverified Ling32 direct store in a new directory")
    if not (root / "config.json").is_file():
        raise ValueError(f"{root}: Ling32 direct pack is incomplete")
    return state["pack_id"]


def atomic_write(path: Path, write) -> None:
    temp = path.with_name(path.name + ".tmp")
    try:
        write(temp)
        with temp.open("rb") as f:
            os.fsync(f.fileno())
        temp.replace(path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)
