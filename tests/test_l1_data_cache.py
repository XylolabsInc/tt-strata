# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = "import os, tt_strata; print(sorted(k for k in os.environ if k.startswith('TT_METAL_')))"


def run(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TT_METAL_")}
    env.update(extra, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, check=True)


def test_l1_data_cache_variables_are_removed_at_import():
    r = run({"TT_METAL_ENABLE_L1_DATA_CACHE_CORES": "all", "TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS": "BR", "TT_METAL_HOME": "/x"})
    assert r.stdout.strip() == "['TT_METAL_HOME']"
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1
    assert "TT_METAL_ENABLE_L1_DATA_CACHE_CORES, TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS" in lines[0]


def test_import_fails_when_ttnn_came_first(tmp_path):
    (tmp_path / "ttnn.py").write_text("")
    env = {**os.environ, "TT_METAL_ENABLE_L1_DATA_CACHE_CORES": "all", "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    r = subprocess.run([sys.executable, "-c", "import ttnn, tt_strata"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "TT-NN was imported before" in r.stderr


def test_nothing_is_printed_without_them():
    assert run({}).stderr == ""
