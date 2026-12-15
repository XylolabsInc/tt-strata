# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Every tracked file is listed in ORIGINS.md once (excluding LICENSE, NOTICE, ORIGINS.md) and README links it."""

import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOT_LISTED = {"LICENSE", "NOTICE", "ORIGINS.md"}


def tracked():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.splitlines() if p not in NOT_LISTED]


def listed():
    text = (ROOT / "ORIGINS.md").read_text()
    section = re.search(r"^## Files\n(.*?)(?=^## |\Z)", text, re.DOTALL | re.MULTILINE).group(1)
    return re.findall(r"^\| `([^`]+)` \|", section, re.MULTILINE)


def test_every_tracked_file_is_listed_once():
    rows = Counter(listed())
    files = tracked()
    assert [p for p in files if p not in rows] == []
    assert sorted(p for p in rows if p not in files) == []
    assert sorted(p for p, n in rows.items() if n > 1) == []


def test_readme_links_origins():
    assert "(ORIGINS.md)" in (ROOT / "README.md").read_text()
