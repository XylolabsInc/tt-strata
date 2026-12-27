# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
from pathlib import Path


def load_stop_ids(store: Path, tokenizer_eos: int | None, *, fallback: tuple[int, ...] = ()) -> set[int]:
    try:
        ids = json.loads((store / "generation_config.json").read_text()).get("eos_token_id")
    except FileNotFoundError:
        ids = fallback
    if isinstance(ids, int):
        ids = (ids,)
    stops = set(ids or ())
    if tokenizer_eos is not None:
        stops.add(tokenizer_eos)
    return stops
