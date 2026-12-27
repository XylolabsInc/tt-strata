# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import warnings
from pathlib import Path


def load_stop_ids(store: Path, tokenizer, *, required: tuple[int, ...]) -> set[int]:
    path = store / "generation_config.json"
    stops = set(required)
    if tokenizer.eos_token_id is not None:
        stops.add(tokenizer.eos_token_id)
    try:
        config = json.loads(path.read_text())
    except FileNotFoundError:
        return stops
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    ids = config.get("eos_token_id")
    if ids is None:
        return stops
    ids = ids if isinstance(ids, list) else [ids]
    if any(type(token_id) is not int or token_id < 0 for token_id in ids):
        raise ValueError(f"{path} eos_token_id must be a nonnegative integer or an array of such integers")

    extra = set(ids) - stops
    if not extra:
        return stops
    special = set(tokenizer.all_special_ids)
    special.update(token_id for token_id, token in tokenizer.added_tokens_decoder.items() if token.special)
    if invalid := extra - special:
        warnings.warn(f"Ignoring non-special eos_token_id values in {path}: {sorted(invalid)}", stacklevel=2)
    return stops | (extra & special)
