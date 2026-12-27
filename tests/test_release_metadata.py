# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

from tt_strata import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_install_example_and_release_notes_match_package_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = project["version"]
    assert version == __version__
    assert f"git clone --branch v{version} " in (ROOT / "README.md").read_text()
    assert f"## v{version}" in (ROOT / "CHANGELOG.md").read_text().splitlines()


def test_wheel_ships_the_source_intellect4_template(tmp_path):
    hatch_wheel = pytest.importorskip("hatchling.builders.wheel")
    builder = hatch_wheel.WheelBuilder(str(ROOT))
    wheel, = builder.build(directory=str(tmp_path), versions=["standard"])
    with ZipFile(wheel) as archive:
        template = archive.read("tt_strata/runners/templates/intellect4/chat_template.jinja")
    assert template == (ROOT / "chat_template.jinja").read_bytes()
