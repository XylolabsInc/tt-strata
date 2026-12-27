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
    codes, _ = validate_banked_codecs(metadata(gu), metadata(dn), label="fixture", experts=len(gu), banks=2, chips=1,
                                     **kwargs)
    return codes


def test_classifies_bfp4_and_decode_only_shared_experts():
    assert validate([0, 0], [0, 0]) == {0}
    assert validate([2, 3, 0], [3, 4, 0], decode_only=1) == {2, 3, 4}
    assert validate([0, 1, 2, 3], [0, 2, 4, 3]) == {0, 1, 2, 3, 4}
    with pytest.raises(ValueError, match="appended decode-only experts must use BFP4_R"):
        validate([2, 3], [2, 3], decode_only=1)


@pytest.mark.parametrize("gu,dn,match", [
    ([5, 2], [2, 2], "unknown gate/up expert codec"),
    ([2, 3], [2, 5], "unknown down expert codec"),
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
    assert validate([2, 3], [2, 3], dn_declared=declared) == {2, 3}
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
    assert validate_banked_codecs(gu, dn, label="fixture", experts=2, banks=2, chips=2, sharding=sharding,
                                  gu_declared=declared, dn_declared=declared) == ({2, 3, 4}, 2 if sharding == "tp4_i" else 1)
    assert not caplog.records


def test_checks_ep_and_tp4i_codec_ownership():
    ep = np.concatenate([metadata([2, 255]), metadata([255, 3])], axis=0)
    tp = np.concatenate([metadata([2, 3])] * 2, axis=0)
    fields = dict(label="fixture", experts=2, banks=2, chips=2)
    assert validate_banked_codecs(ep, ep, **fields) == ({2, 3}, 1)
    assert validate_banked_codecs(tp, tp, **fields, sharding="tp4_i") == ({2, 3}, 2)
    with pytest.raises(ValueError, match="codec on 2 rank"):
        validate_banked_codecs(ep, ep, **fields, sharding="tp4_i")
    with pytest.raises(ValueError, match="codec on 1 rank"):
        validate_banked_codecs(tp, tp, **fields)


def test_uneven_ep_image_checks_only_the_configured_prefill():
    owners = np.repeat(np.arange(4), [300, 92, 92, 92])
    records = np.arange(owners.size) % 5
    gu = np.concatenate([metadata(np.where(owners == rank, records, 255)) for rank in range(4)])
    dn = np.concatenate([metadata(np.where(owners == rank, (records + 1) % 5, 255)) for rank in range(4)])
    fields = dict(label="fixture", experts=576, banks=2, chips=4)
    expected = ({0, 1, 2, 3, 4}, 300)
    assert validate_banked_codecs(gu, dn, **fields) == expected
    assert validate_banked_codecs(gu, dn, **fields, prefill=(8, (32, 128, 512, 1024, 2048))) == expected
    assert validate_banked_codecs(gu, dn, **fields, prefill=(32, (32, 128, 512))) == expected
    with pytest.raises(ValueError, match="rank 0 owns 300 routed experts.*1024 rows and top-32.*1314 buckets"):
        validate_banked_codecs(gu, dn, **fields, prefill=(32, (32, 128, 512, 1024)))
    with pytest.raises(ValueError, match="prefill length 4096 exceeds maximum 2048"):
        validate_banked_codecs(gu, dn, **fields, prefill=(8, (32, 4096)))


def test_ep_prefill_allotment_excludes_the_shared_expert():
    gu = np.concatenate([metadata([2, 255, 0]), metadata([255, 3, 255])])
    assert validate_banked_codecs(gu, gu, label="fixture", experts=3, banks=2, chips=2,
                                  decode_only=1) == ({2, 3}, 1)


@pytest.mark.parametrize("counts", [(266, 265), (76, 60, 60, 60), (84, 68, 68, 68)])
def test_ep_accepts_fitting_placements(counts):
    owners = np.repeat(np.arange(len(counts)), counts)
    meta = np.concatenate([metadata(np.where(owners == rank, 2, 255)) for rank in range(len(counts))])
    fields = dict(label="fixture", experts=sum(counts), banks=2, chips=len(counts))
    assert validate_banked_codecs(meta, meta, **fields, prefill=(8, (32, 128, 512))) == ({2}, max(counts))
