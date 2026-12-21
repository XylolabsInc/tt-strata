# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for .strata v1.2 codecs (S1.5..S8_K, S2_E8P), FWHT-128, Block-OBS, and container I/O."""

import json
import struct

import numpy as np
import pytest
import torch

from tt_strata.format import strata_core as sc
from tt_strata.format import tensix_format as sf


@pytest.mark.parametrize("codec", [sf.CODEC_S2K, sf.CODEC_S3K])
def test_cpu_quantization_batches_preserve_codes_and_scales(monkeypatch, codec):
    rng = torch.Generator().manual_seed(247)
    x = torch.randn(35, 4096, generator=rng)
    x[15:17].zero_()
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    full = sf.quantize_to_strata_codes(x, codec)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    batched = sf.quantize_to_strata_codes(x, codec)
    for a, b in zip(full, batched):
        assert torch.equal(a, b)


def test_e8p_codebook_shape_and_uniqueness():
    cb = sc.build_e8p_codebook()
    assert cb.shape == (256, 8)
    assert cb.dtype == np.uint8
    assert len({tuple(r.tolist()) for r in cb}) == 256
    assert cb.max() <= 4


def test_fwht128_orthogonality_and_hessian_rotation():
    h = sc.get_h128(torch.device("cpu"), torch.float32)
    assert h.shape == (128, 128)
    assert torch.allclose(h @ h.T, torch.eye(128), atol=1e-5)

    torch.manual_seed(0)
    x = torch.randn(4, 256)
    y = sc.fwht128_last(x)
    assert torch.allclose(sc.fwht128_last(y), x, atol=1e-5)

    a = torch.randn(256, 256)
    H = a @ a.T
    H_rot = sc.fwht128_H(H)
    assert torch.allclose(H_rot, H_rot.T, atol=1e-4)
    assert torch.allclose(sc.fwht128_H(H_rot), H.double(), atol=1e-4)


@pytest.mark.parametrize("code", [1, 2, 3, 4, 5, 6, 7, 8])
def test_all_8_superblock_codecs_roundtrip(code):
    torch.manual_seed(10 + code)
    w = torch.randn(6, 256, dtype=torch.float32) * 0.25
    D, u, q, rec, aux = sc._quant_subblock_gpu(w, code)
    raw = sc.pack_superblocks_bytes(code, D, u, q, aux)
    assert raw.shape == (6, sc.SB_BYTES[code])
    assert raw.dtype == np.uint8

    dec = sc.decode_superblocks_np(code, raw)
    assert dec.shape == (6, 256)
    assert np.all(np.isfinite(dec))
    # Packed/decoded weights must match the quantizer's own reconstruction bit-for-bit (float32)
    np.testing.assert_allclose(dec, rec.numpy(), rtol=1e-5, atol=1e-5)
    # Correlation quality floor per bit-width
    corr = float(np.corrcoef(w.numpy().ravel(), dec.ravel())[0, 1])
    min_corr = 0.75 if code in (1, 2, 7) else (0.95 if code == 3 else 0.99)
    assert corr > min_corr, (sc.CODE_NAME[code], corr)


def test_full_hessian_block_obs_and_unpack_triu():
    torch.manual_seed(42)
    W = torch.randn(16, 512, dtype=torch.float32) * 0.1
    X = torch.randn(64, 512, dtype=torch.float32)
    H = (X.T @ X) / 64.0
    raw, h_mse, w_energy = sc.quantize_matrix_strata_obs(W, H, code=3, apply_fwht=True)
    assert raw.dtype == np.uint8
    assert raw.size == 16 * 2 * sc.SB_BYTES[3]
    assert h_mse >= 0.0 and h_mse < w_energy * 0.05

    idx = torch.triu_indices(16, 16)
    sym = torch.randn(16, 16)
    sym = 0.5 * (sym + sym.T)
    triu = sym[idx[0], idx[1]].numpy()
    unpacked = sc.unpack_triu_f32(triu, 16)
    assert torch.allclose(unpacked, sym, atol=1e-6)


def test_strata_v12_container_roundtrip_and_sha256_verify(tmp_path):
    s5 = sc.build_section5_selfcheck(codes=(1, 2, 3, 4, 5, 6, 7, 8), n_elems=512)
    assert len(s5) % sc.PAGE_16K == 0
    hdr_len = struct.unpack_from("<I", s5, 0)[0]
    s5_hdr = json.loads(s5[4 : 4 + hdr_len].decode("utf-8"))
    assert [r["code_id"] for r in s5_hdr["records"]] == [1, 2, 3, 4, 5, 6, 7, 8]

    s4_path = tmp_path / "s4.bin"
    s4_path.write_bytes(b"Z" * sc.PAGE_16K)
    out_path = tmp_path / "sample.strata"
    manifest = {"source_model": "test/tiny", "format_version": "1.2", "trunk_tensors": []}
    total = sc.write_strata_v12_file(
        str(out_path),
        manifest,
        s1_bytes=b"" * 1024,
        s2_bytes=b"",
        s3_entries_bytes=b"" * 64,
        s4_file_path=str(s4_path),
        s5_bytes=s5,
    )
    assert total == out_path.stat().st_size
    assert total % sc.PAGE_16K == 0

    info = sc.verify_strata_v12_file(str(out_path))
    assert info["manifest"]["source_model"] == "test/tiny"
    assert info["sections"][4]["length"] == sc.PAGE_16K
    assert info["sections"][5]["length"] == len(s5)

    # Corrupted byte in S4 must fail SHA-256 verification
    buf = bytearray(out_path.read_bytes())
    buf[info["sections"][4]["offset"] + 7] ^= 0xFF
    bad_path = tmp_path / "corrupt.strata"
    bad_path.write_bytes(buf)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sc.verify_strata_v12_file(str(bad_path))
