# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Which decode options each runner turns on by default."""

import os
from pathlib import Path

import pytest

from tt_strata.runners.decode_options import MEASURED, enable_measured
from tt_strata.wave2.model_specs import PROFILES

RUNNERS = Path(__file__).parents[1] / "tt_strata" / "runners"
OPTIONS = {option for options in MEASURED.values() for option in options}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # setenv first, so monkeypatch also removes what enable_measured adds.
    for option in OPTIONS:
        monkeypatch.setenv(option, "")
        monkeypatch.delenv(option)


def _on():
    return {option for option in OPTIONS if os.environ.get(option) == "1"}


@pytest.mark.parametrize("name", MEASURED)
def test_measured_options_default_on(name):
    enable_measured(name)
    assert _on() == set(MEASURED[name])


def test_explicit_zero_wins(monkeypatch):
    monkeypatch.setenv("STRATA_TILE_GDP", "0")
    enable_measured("nemochonk")
    assert os.environ["STRATA_TILE_GDP"] == "0"
    assert _on() == set(MEASURED["nemochonk"]) - {"STRATA_TILE_GDP"}


@pytest.mark.parametrize("chips", [1, 2])
def test_other_meshes_stay_off(chips):
    enable_measured("nemochonk", chips=chips)
    assert not _on()


def test_unmeasured_generic_models_stay_off():
    for name in PROFILES:
        if name != "devstral2_123b":
            enable_measured(name)
    assert not _on()


def test_unmeasured_runners_do_not_opt_in():
    users = {p.stem for p in RUNNERS.glob("*_runner.py") if "enable_measured(" in p.read_text()}
    assert users == {"ling32_runner", "glm53_runner", "qwen38_runner", "nemochonk_runner"}
