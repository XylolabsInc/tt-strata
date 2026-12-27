# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import numpy as np
import pytest

from tt_strata.format.mckp_metadata import validate_banked_codecs


def metadata(codes):
    out = np.zeros((1, len(codes), 2, 64), dtype=np.uint8)
    out.view("<u4")[0, :, :, 0] = np.array(codes)[:, None]
    return out


def validate(gu, dn, **kwargs):
    return validate_banked_codecs(metadata(gu), metadata(dn), label="fixture", experts=len(gu), banks=2, chips=1, **kwargs)


def test_classifies_bfp4_and_decode_only_shared_experts():
    assert validate([0, 0], [0, 0]) is True
    assert validate([2, 3, 0], [3, 4, 0], decode_only=1) is False
    with pytest.raises(ValueError, match="appended decode-only experts must use BFP4_R"):
        validate([2, 3], [2, 3], decode_only=1)


@pytest.mark.parametrize("gu,dn,match", [
    ([5, 2], [2, 2], "unknown gate/up expert codec"),
    ([2, 3], [2, 5], "unknown down expert codec"),
    ([0, 2], [0, 3], "unsupported routed codecs"),
    ([1, 2], [2, 3], "unsupported routed codecs"),
    ([2, 255], [2, 3], "disagree about which experts are local"),
])
def test_rejects_invalid_bank_metadata(gu, dn, match):
    with pytest.raises(ValueError, match=match):
        validate(gu, dn)


def test_rejects_inconsistent_banks():
    gu = metadata([2, 3])
    gu.view("<u4")[0, 0, 1, 0] = 3
    with pytest.raises(ValueError, match="inconsistent gate/up codec"):
        validate_banked_codecs(gu, metadata([2, 3]), label="fixture", experts=2, banks=2, chips=1)


@pytest.mark.parametrize("declared", [[3, 3], [[2], [3, 3]], "unknown schema", {"dn": {"2": 2}}])
def test_warns_on_advisory_manifest_disagreement(declared, caplog):
    assert validate([2, 3], [2, 3], dn_declared=declared) is False
    assert "disagree" in caplog.text and "Using packed bank codecs" in caplog.text


@pytest.mark.parametrize("sharding", ["ep", "tp4_i"])
def test_checks_projection_counts_per_expert(sharding, caplog):
    if sharding == "ep":
        gu = np.concatenate([metadata([2, 255]), metadata([255, 3])], axis=0)
        dn = np.concatenate([metadata([4, 255]), metadata([255, 4])], axis=0)
    else:
        gu = np.concatenate([metadata([2, 3])] * 2, axis=0)
        dn = np.concatenate([metadata([4, 4])] * 2, axis=0)
    declared = {"gu": {"2": 1, "3": 1, "4": 0}, "dn": {"4": 2}}
    assert not validate_banked_codecs(gu, dn, label="fixture", experts=2, banks=2, chips=2, sharding=sharding,
                                      gu_declared=declared, dn_declared=declared)
    assert not caplog.records


def test_checks_ep_and_tp4i_codec_ownership():
    ep = np.concatenate([metadata([2, 255]), metadata([255, 3])], axis=0)
    tp = np.concatenate([metadata([2, 3])] * 2, axis=0)
    fields = dict(label="fixture", experts=2, banks=2, chips=2)
    assert not validate_banked_codecs(ep, ep, **fields)
    assert not validate_banked_codecs(tp, tp, **fields, sharding="tp4_i")
    with pytest.raises(ValueError, match="codec on 2 rank"):
        validate_banked_codecs(ep, ep, **fields, sharding="tp4_i")
    with pytest.raises(ValueError, match="codec on 1 rank"):
        validate_banked_codecs(tp, tp, **fields)
