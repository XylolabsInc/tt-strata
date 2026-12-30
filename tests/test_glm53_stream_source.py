# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The fused GLM stream program is one text per role, with every local header written out once."""

import re

import pytest

from tt_strata.kernels import bh_glm53_stream_prepare as fused

ROLES = ("STREAM_WORKER_READ", "STREAM_WORKER_WRITE", "STREAM_WORKER_COMPUTE", "STREAM_GATE",
         "STREAM_PROJECT_READ", "STREAM_PROJECT_WRITE", "STREAM_PROJECT_COMPUTE",
         "STREAM_COLLAPSE_READ", "STREAM_COLLAPSE_WRITE", "STREAM_COLLAPSE_COMPUTE",
         "STREAM_RMS_READ", "STREAM_RMS_WRITE", "STREAM_RMS_COMPUTE")


@pytest.mark.parametrize("role", ROLES)
def test_local_headers_are_written_out_once(role):
    text = fused._source(role)
    local = [name for name in re.findall(r'#include "([^"]+)"', text) if not name.startswith("api/")]
    assert not local
    assert text.startswith(f"#define {role} 1\n")
    assert text.count("inline void store_done(") <= 1
    assert text.count("#define STRATA_CB_ORDER_H") <= 1


def test_switch_works_with_the_release_options(monkeypatch):
    class Streams:
        use_fast_aux, hc, iters = True, 4, 20

    monkeypatch.setenv("STRATA_FAST_RMSNORM", "1")
    monkeypatch.setenv("STRATA_SINKHORN_FPU", "1")
    assert fused.configured(Streams())
    Streams.iters = 10
    assert not fused.configured(Streams())
