# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import tomllib
from pathlib import Path

from tt_strata import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_install_example_and_release_notes_match_package_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = project["version"]
    assert version == __version__
    assert f"git clone --branch v{version} " in (ROOT / "README.md").read_text()
    assert f"## v{version}" in (ROOT / "CHANGELOG.md").read_text().splitlines()
