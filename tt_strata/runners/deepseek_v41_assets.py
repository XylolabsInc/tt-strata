# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from importlib.resources import files
from pathlib import Path


def published_chat_template() -> bytes:
    return files(__package__).joinpath("templates", "deepseek_v41", "chat_template.jinja").read_bytes()


def install_chat_template(store: Path) -> None:
    template = store / "chat_template.jinja"
    if not template.exists():
        license_file = files(__package__).joinpath("templates", "deepseek_v41", "LICENSE")
        (store / "chat_template.LICENSE").write_bytes(license_file.read_bytes())
        template.write_bytes(published_chat_template())
