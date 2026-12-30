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
NEMO_FLASH_ON = {
    "STRATA_NEMO_GDP_ROWS", "STRATA_NEMO_GDP_L1", "STRATA_NEMO_DN_PAIR",
    "STRATA_NEMO_DN_UNPACK", "STRATA_NEMO_ROUTER", "STRATA_NEMO_DN_PREFETCH",
    "STRATA_NEMO_GDP_CONV", "STRATA_NEMO_WIDE_PACK",
}
DEVSTRAL_DEFAULTS = {
    "STRATA_CCL_MODE": "ag_r4",
    "STRATA_CCL_L1": "1",
    "STRATA_CCL_LINKS": "2",
    "TENSIX_DECODE_PROGRAM": "fast",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # setenv first, so monkeypatch also removes what enable_measured adds.
    for option in OPTIONS | DEVSTRAL_DEFAULTS.keys():
        monkeypatch.setenv(option, "")
        monkeypatch.delenv(option)


def _on():
    return {option for option in OPTIONS if os.environ.get(option) == "1"}


@pytest.mark.parametrize("name", MEASURED)
def test_measured_options_default_on(name):
    enable_measured(name)
    assert _on() == set(MEASURED[name])
    settings = {option: os.environ[option] for option in DEVSTRAL_DEFAULTS if option in os.environ}
    assert settings == (DEVSTRAL_DEFAULTS if name == "devstral2_123b" else {})


def test_explicit_zero_wins(monkeypatch):
    monkeypatch.setenv("STRATA_TILE_GDP", "0")
    enable_measured("nemochonk")
    assert os.environ["STRATA_TILE_GDP"] == "0"
    assert _on() == set(MEASURED["nemochonk"]) - {"STRATA_TILE_GDP"}


def test_nemo_flash_defaults(monkeypatch):
    assert set(MEASURED["nemochonk_flash"]) == NEMO_FLASH_ON
    for name, options in MEASURED.items():
        if name != "nemochonk_flash":
            assert not NEMO_FLASH_ON.intersection(options)
    for option in NEMO_FLASH_ON:
        monkeypatch.setenv(option, "0")
    enable_measured("nemochonk_flash")
    assert not _on()


def test_devstral_keeps_explicit_settings(monkeypatch):
    overrides = {
        "STRATA_CCL_MODE": "",
        "STRATA_CCL_L1": "0",
        "STRATA_CCL_LINKS": "1",
        "TENSIX_DECODE_PROGRAM": "exact",
        "STRATA_PACK_DECODE_CCL": "0",
        "STRATA_REUSE_DECODE_ROPE": "0",
    }
    for option, value in overrides.items():
        monkeypatch.setenv(option, value)
    enable_measured("devstral2_123b")
    assert {option: os.environ[option] for option in overrides} == overrides


@pytest.mark.parametrize("chips", [1, 2])
@pytest.mark.parametrize("name", ["nemochonk", "nemochonk_flash", "devstral2_123b"])
def test_other_meshes_stay_off(chips, name):
    enable_measured(name, chips=chips)
    assert not _on()
    assert not DEVSTRAL_DEFAULTS.keys() & os.environ.keys()


def test_unmeasured_generic_models_stay_off():
    for name in PROFILES:
        if name != "devstral2_123b":
            enable_measured(name)
    assert not _on()
    assert not DEVSTRAL_DEFAULTS.keys() & os.environ.keys()


def test_unmeasured_runners_do_not_opt_in():
    users = {p.stem for p in RUNNERS.glob("*_runner.py") if "enable_measured(" in p.read_text()}
    assert users == {"ling32_runner", "glm53_runner", "qwen38_runner", "nemochonk_runner"}
