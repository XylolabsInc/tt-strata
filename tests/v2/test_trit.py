# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import ctypes
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tt_strata.kernels.v2 import trit


@pytest.fixture(scope="session")
def native_library(tmp_path_factory):
    path = tmp_path_factory.mktemp("native-trit") / "libstrata_test.so"
    source = Path(__file__).resolve().parents[2] / "tt_strata/kernels/cpp/v2/trit_gu.cpp"
    cc = shlex.split(os.environ.get("CC", "cc"))
    subprocess.run([*cc, "-std=c11", "-O2", "-shared", "-fPIC", "-DSTRATA_TRIT_HOST", "-x", "c",
                    "-o", str(path), str(source)],
                   check=True, timeout=90)
    assert trit._native(str(path)) is not None, "missing checked native transpose ABI"
    return path


@pytest.fixture(scope="session", autouse=True)
def private_cache(tmp_path_factory):
    """Keep a converter compiled on first use out of the user's own cache folder."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TT_STRATA_CACHE", str(tmp_path_factory.mktemp("strata-cache")))
        yield


def source_tiles(kt, cols, seed=0):
    raw = np.zeros((kt, cols, 208), dtype=np.uint8)
    raw[:, :, :205] = (np.arange(kt * cols * 205, dtype=np.uint32).reshape(kt, cols, 205) + seed) % 243
    raw[:, :, 204] = raw[:, :, 204] % 81 + 81
    return raw


def reference_pages(raw):
    """Assemble the page families from source digits without the production indexing helpers."""
    kt, cols, _ = raw.shape
    base = 3 ** np.arange(5)
    trits = ((raw[..., :205, None] // base) % 3).reshape(kt, cols, 1025)[..., :1024]
    full_tiles = (kt // 20) * 20

    def pack5(tiles):
        return np.einsum("k,kcl->cl", base[:len(tiles)], tiles)

    pages = []
    for k0 in range(0, full_tiles, 20):
        words = np.stack([pack5(trits[k:k + 5]) for k in range(k0, k0 + 20, 5)], axis=-1)
        pages.extend(words)
    tail = trits[full_tiles:]
    if len(tail):
        pairs = np.zeros(((cols + 1) // 2, 1024, 4), dtype=np.uint8)
        for c in range(cols):
            for b, tiles in enumerate((tail[:5], tail[5:10])):
                pairs[c // 2, :, 2 * (c % 2) + b] = pack5(tiles)[c]
        pages.extend(pairs)
    if len(tail) == 12:
        groups = np.zeros(((cols + 3) // 4, 1024, 4), dtype=np.uint8)
        for c, packed in enumerate(pack5(tail[10:])):
            groups[c // 4, :, c % 4] = packed
        pages.extend(groups)
    return np.array(pages, dtype=np.uint8)


@pytest.mark.parametrize("kt,cols,slices", [(128, 10, (6, 4)), (160, 18, (6, 6, 6)), (40, 16, (2,) * 8),
                                           (72, 20, (2,) * 10), (72, 5, (1, 2, 2))])
@pytest.mark.parametrize("use_native", [False, True])
def test_transpose_pages_match_reference_and_inverse(kt, cols, slices, use_native, native_library):
    source = source_tiles(kt, cols)
    assert np.unique(source).size == 243
    expected = reference_pages(source)
    actual = np.zeros_like(expected)
    native = trit._native(str(native_library)) if use_native else None
    first = 0
    for width in slices:
        chunk = np.ascontiguousarray(source[:, first:first + width])
        trit._transpose_slice(chunk, actual, cols, first, native)
        first += width
    assert first == cols
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(trit.inverse(kt, cols, actual), source)


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("kt,row", [(40, 3), (128, 127), (72, 71)])
@pytest.mark.parametrize("byte,value", [(51, 243), (204, 80), (204, 162), (205, 1), (207, 81)])
def test_refuse_bad_code_and_padding(kt, row, byte, value, use_native, native_library):
    raw = source_tiles(kt, 1)
    raw[row, 0, byte] = value
    output = np.zeros((trit.page_count(kt, 1), 1024, 4), dtype=np.uint8)
    native = trit._native(str(native_library)) if use_native else None
    with pytest.raises(trit.InvalidBankCode, match="five-trit"):
        trit._transpose_slice(raw, output, 1, 0, native)


def test_native_rejects_invalid_geometry_and_buffer_sizes(native_library):
    native = trit._native(str(native_library))
    raw = source_tiles(40, 2)
    dst = np.zeros((trit.page_count(40, 2), 1024, 4), dtype=np.uint8)
    max_size = ctypes.c_size_t(-1).value
    src, lut, pages = raw.nbytes, trit._LUT.nbytes, dst.nbytes
    for kt, bank_cols, col0, width, src_bytes, dst_bytes, lut_bytes in (
        (36, 2, 1, 1, src, pages, lut),
        (40, 2, 1, 2, src, pages, lut),
        (40, 2, max_size, 1, src, pages, lut),
        (40, max_size, 0, 1, src, pages, lut),
        (40, max_size, 0, max_size, src, pages, lut),
        (max_size, 2, 0, 2, src, pages, lut),
        (40, 2, 0, max_size, src, pages, lut),
        (40, 2, 0, 2, src - 1, pages, lut),
        (40, 2, 0, 2, src, pages - 1, lut),
        (40, 2, 0, 2, src, pages, lut - 1),
    ):
        dst.fill(239)
        assert native(raw.ctypes.data, src_bytes, dst.ctypes.data, dst_bytes, trit._LUT.ctypes.data, lut_bytes,
                      kt, bank_cols, col0, width) != 0
        assert np.all(dst == 239)


def test_split_offsets_and_overlap_validation():
    # Asymmetric columns cover all eight rotations and empty splits.
    ep = dict(H=128, I=352, E=8, chips=4, banks=8, gu_ps=2, gu_wrow=20000, gu_r=1)
    raw = np.zeros((4, 1, 160000), dtype=np.uint8)
    meta = np.zeros((4, 64, 64), dtype=np.uint8)
    table = meta.reshape(4, 8, 8, 64).view("<u4")
    table[..., 0] = trit.SKIP
    for rank in range(4):
        for bank in range(8):
            cursor = 0
            for e in (rank, rank + 4):
                cols = 2 * (1 + int((bank - e) % 8 < 3))
                weight, scale, _ = trit.bank_blob_lengths(4, cols, trit.CODEC_S2K, 4)
                table[rank, e, bank, :4] = [trit.CODEC_S2K, cursor, cursor + weight, 0]
                cursor += weight + scale
    plan = trit._plan("gu", raw, meta, ep, ())
    assert not plan.enabled
    assert plan.records[0, 0][0].slices == (2, 2)
    assert plan.records[0, 0][1].slices == (2,)
    table[0, 4, 0, 1] = 0
    with pytest.raises(ValueError, match="overlapping"):
        trit._plan("gu", raw, meta, ep, ())
    table[0, 4, 0, 1] = 20000
    with pytest.raises(ValueError, match="outside bank"):
        trit._plan("gu", raw, meta, ep, ())


@pytest.fixture
def expert_image(monkeypatch):
    monkeypatch.setenv("STRATA_TRIT_SFPU", "1")
    revision = "test-ep4"
    monkeypatch.setitem(trit.SCHEMAS, (1280, 1280, 4, 2, 4), revision)
    ep = dict(H=1280, I=1280, E=4, gu_ps=2, dn_cpb=4, banks=8, act_mode="swiglu",
              pack_version=revision, group_size=128)
    manifest = dict(pack_version=revision, group_size=128)
    arrays = []
    for part, splits in (("gu", (6, 4)), ("dn", (2, 3))):
        cols = sum(splits)
        weight, scale, _ = trit.bank_blob_lengths(40, cols, trit.CODEC_S15_5TRIT, 4)
        rows = (weight + scale + 4095) // 4096
        ep.update({f"{part}_r": rows, f"{part}_wrow": 4096})
        data = np.zeros((4, rows, 8, 4096), dtype=np.uint8)
        meta = np.zeros((4, 32, 64), dtype=np.uint8)
        table = meta.reshape(4, 4, 8, 64).view("<u4")
        table[..., 0] = trit.SKIP
        for rank in range(4):
            for bank in range(8):
                table[rank, rank, bank, :4] = [trit.CODEC_S15_5TRIT, 0, weight, 0]
                tiles = source_tiles(40, cols, seed=rank + 3 * bank)
                order = np.split(tiles, [splits[0]], axis=1)
                bank_bytes = np.concatenate([*(x.reshape(-1) for x in order),
                                             np.full(scale, 13 + bank, dtype=np.uint8)])
                padded = np.zeros(rows * 4096, dtype=np.uint8)
                padded[:len(bank_bytes)] = bank_bytes
                data[rank, :, bank] = padded.reshape(rows, 4096)
        arrays.extend((data.reshape(4, rows, -1), meta))
    core_slices = tuple((b, start, width, 0) for b in range(8) for start, width in ((0, 2), (2, 3)))
    return manifest, ep, tuple(arrays), core_slices


def test_mixed_bank_preserves_relocated_s2_and_s3_blobs(native_library):
    kt, cols, banks, experts = 72, 4, 8, 12
    codes = (trit.CODEC_S15_5TRIT, trit.CODEC_S2K, trit.CODEC_S3K)
    lengths = [trit.bank_blob_lengths(kt, cols, codec, 4) for codec in codes]
    width = sum(map(sum, lengths))
    raw = np.zeros((4, 1, banks, width), dtype=np.uint8)
    meta = np.zeros((4, experts * banks, 64), dtype=np.uint8)
    table = meta.reshape(4, experts, banks, 64).view("<u4")
    table[..., 0] = trit.SKIP
    rng = np.random.default_rng(587)
    for rank in range(4):
        for bank in range(banks):
            cursor = 0
            for index, (codec, (w, s, h)) in enumerate(zip(codes, lengths, strict=True)):
                e = rank + index * 4
                table[rank, e, bank, :4] = (codec, cursor, cursor + w, cursor + w + s if h else 0)
                end = cursor + w + s + h
                raw[rank, 0, bank, cursor:end] = rng.integers(0, 256, end - cursor, dtype=np.uint8)
                if codec == trit.CODEC_S15_5TRIT:
                    tiles = source_tiles(kt, cols, seed=rank + bank)
                    raw[rank, 0, bank, cursor:cursor+w] = np.concatenate(
                        tuple(group.flatten() for group in np.split(tiles, 2, axis=1))
                    )
                cursor = end

    ep = dict(I=32*kt, E=experts, banks=banks, chips=4, dn_wrow=width, dn_r=1)
    slices = [(bank, col, 2, 0) for bank in range(banks) for col in (0, 2)]
    matrix = trit._plan("dn", raw.reshape(4, 1, -1), meta, ep, slices)
    assert matrix.enabled
    with ThreadPoolExecutor(max_workers=2) as pool:
        data, new = matrix.convert(pool, trit._native(str(native_library)))
    actual = new.reshape(4, experts, banks, 64).view("<u4")
    page_bytes = trit.page_count(kt, cols) * 4096
    for rank in range(4):
        for bank in range(banks):
            packed = data.reshape(4, -1, banks, 4096)[rank, :, bank].flatten()
            assert actual[rank, rank, bank, 0] == trit.CODEC_S15_5TRIT_T
            np.testing.assert_array_equal(
                trit.inverse(kt, cols, packed[:page_bytes]), source_tiles(kt, cols, seed=rank + bank)
            )
            cursor = page_bytes + lengths[0][1]
            for i, codec in enumerate(codes[1:], start=1):
                e = rank + i * 4
                w, s, h = lengths[i]
                expected = (codec, cursor, cursor + w, cursor + w + s if h else 0)
                np.testing.assert_array_equal(actual[rank, e, bank, :4], expected)
                for src, dst, size in zip(table[rank, e, bank, 1:4], expected[1:], lengths[i], strict=True):
                    if size:
                        assert dst != src, "the test must move the stock blob"
                        np.testing.assert_array_equal(packed[dst:dst+size], raw[rank, 0, bank, src:src+size])
                cursor += w + s + h


def test_prepare_converts_both_projections_without_opening_files(tmp_path, expert_image, native_library, monkeypatch):
    manifest, ep, arrays, core_slices = expert_image
    monkeypatch.setenv("STRATA_TRIT_HOST_LIB", str(native_library))
    converted, status = trit.prepare(tmp_path / "absent.mckp", manifest, ep, arrays, core_slices,
                                     dn_cpb=4, appended=False)
    assert status["trit_parts"] == ("gu", "dn")
    assert status["trit_native"]
    for index, cols in ((0, 10), (2, 5)):
        for rank in range(4):
            for bank in range(8):
                weight_pages = trit.page_count(40, cols)
                real = converted[index].reshape(4, -1, 8, 4096)[rank, :weight_pages, bank].copy()
                np.testing.assert_array_equal(real.reshape(-1, 1024, 4),
                                              reference_pages(source_tiles(40, cols, rank + 3 * bank)))
                old_weight, scale_bytes, _ = trit.bank_blob_lengths(40, cols, trit.CODEC_S15_5TRIT, 4)
                record = converted[index + 1].reshape(4, 4, 8, 64).view("<u4")[rank, rank, bank, :4]
                _, weight_at, scale_at, high_at = map(int, record)
                assert (weight_at, scale_at, high_at) == (0, weight_pages * 4096, 0)
                old_bank = arrays[index].reshape(4, -1, 8, 4096)[rank, :, bank].flatten()
                new_bank = converted[index].reshape(4, -1, 8, 4096)[rank, :, bank].flatten()
                np.testing.assert_array_equal(new_bank[scale_at:scale_at + scale_bytes],
                                              old_bank[old_weight:old_weight + scale_bytes])


@pytest.mark.parametrize("use_native", [False, True])
def test_bad_bank_code_names_the_file_only_when_enabled(
    tmp_path, expert_image, native_library, monkeypatch, use_native,
):
    manifest, ep, arrays, slices = expert_image
    prefix = tmp_path / "broken.mckp"
    arrays[0][0, 0, 0] = 243
    monkeypatch.setenv("STRATA_TRIT_HOST_LIB", str(native_library) if use_native else "")
    monkeypatch.setenv("STRATA_TRIT_SFPU", "0")
    packed, metadata = trit.prepare(prefix, manifest, ep, arrays, slices, dn_cpb=4, appended=False)
    assert packed is arrays and metadata == {}

    monkeypatch.setenv("STRATA_TRIT_SFPU", "1")
    with pytest.raises(trit.InvalidBankCode, match=r"broken\.mckp\.bh_ep4\.bin:.*invalid five-trit"):
        trit.prepare(prefix, manifest, ep, arrays, slices, dn_cpb=4, appended=False)


@pytest.mark.parametrize("error", (OverflowError, IndexError))
def test_prepare_falls_back_as_one_layer_if_down_fails(tmp_path, expert_image, monkeypatch, error):
    manifest, ep, arrays, core_slices = expert_image
    real_convert = trit.Matrix.convert

    def fail_down(self, *args):
        if self.name == "dn":
            raise error("fixture down converter failure")
        return real_convert(self, *args)

    monkeypatch.setattr(trit.Matrix, "convert", fail_down)
    monkeypatch.setattr(trit, "_converter", lambda: None)
    result, status = trit.prepare(tmp_path / "absent.mckp", manifest, ep, arrays, core_slices,
                                  dn_cpb=4, appended=False)
    assert all(a is b for a, b in zip(arrays, result))
    assert status == {"trit_fallback": "fixture down converter failure"}


def test_prepare_falls_back_for_offsets_or_declarations(tmp_path, expert_image):
    manifest, ep, arrays, core_slices = expert_image
    table = arrays[1].reshape(4, 4, 8, 64).view("<u4")
    table[0, 0, 0, 1] = (1 << 32) - 64
    for issue, reason in ((None, "blob outside bank"), ("down codec list disagrees", "down codec list disagrees")):
        result, status = trit.prepare(tmp_path / "absent.mckp", manifest, ep, arrays, core_slices,
                                      dn_cpb=4, appended=False, codec_issue=issue)
        assert all(a is b for a, b in zip(arrays, result))
        assert reason in status["trit_fallback"]


@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    """A package folder without the library, and an empty cache folder."""
    package = tmp_path / "kernels"
    (package / "v2").mkdir(parents=True)
    (package / "cpp").symlink_to(Path(trit.__file__).parents[1] / "cpp")
    monkeypatch.setattr(trit, "__file__", str(package / "v2/trit.py"))
    monkeypatch.delenv("STRATA_TRIT_HOST_LIB", raising=False)
    monkeypatch.setenv("TT_STRATA_CACHE", str(tmp_path / "cache"))
    memos = (trit._build, trit._native, trit._warn_numpy)
    for cached in memos:
        cached.cache_clear()
    yield package
    for cached in memos:
        cached.cache_clear()


def test_converter_prefers_the_packaged_helper(source_tree, native_library, monkeypatch):
    (source_tree / "v2/libstrata_trit.so").write_bytes(native_library.read_bytes())
    monkeypatch.setattr(trit, "_build", lambda: pytest.fail("compiled although the wheel has the library"))
    assert trit._converter() is not None


def test_converter_is_compiled_once_into_the_cache(source_tree, tmp_path, monkeypatch):
    raw = source_tiles(40, 3)
    first = trit.transpose(raw)
    assert trit._converter() is not None
    assert [p.suffix for p in (tmp_path / "cache/host").iterdir()] == [".so"]
    trit._build.cache_clear()
    trit._native.cache_clear()
    monkeypatch.setattr(trit.subprocess, "run", lambda *a, **k: pytest.fail("compiled a second time"))
    assert np.array_equal(trit.transpose(raw), first)
    monkeypatch.setenv("STRATA_TRIT_HOST_LIB", "")
    assert trit._converter() is None
    assert np.array_equal(trit.transpose(raw), first)


@pytest.mark.parametrize("compiler", ["no-such-compiler", "false", "'"])
def test_without_a_compiler_numpy_converts(source_tree, monkeypatch, caplog, compiler):
    monkeypatch.setenv("CC", compiler)
    raw = source_tiles(40, 1)
    pages = trit.transpose(raw)
    assert trit._converter() is None
    assert np.array_equal(trit.inverse(40, 1, pages), raw)
    assert caplog.text.count("Could not compile") == caplog.text.count("slower NumPy") == 1


def test_an_unwritable_cache_falls_back(source_tree, tmp_path):
    (tmp_path / "cache").write_text("a file")
    assert trit._converter() is None


def test_a_named_cache_needs_no_home(source_tree, monkeypatch):
    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", no_home)
    assert trit._converter() is not None


def test_a_library_that_does_not_load_is_reported(source_tree, monkeypatch, caplog):
    monkeypatch.setattr(trit.subprocess, "run", lambda command, **_: Path(command[-1]).write_bytes(b"not a library"))
    assert trit._converter() is None
    assert "compiled but can't be loaded" in caplog.text


def test_numpy_converter_warns_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("STRATA_TRIT_HOST_LIB", str(tmp_path / "missing.so"))
    trit._warn_numpy.cache_clear()
    for _ in range(2):
        trit.transpose(source_tiles(40, 1))
    assert caplog.text.count("Using the slower NumPy converter.") == 1
    trit._warn_numpy.cache_clear()


def test_audit_rejects_partial_conversion_and_unexpected_fallback():
    from test_trit_device import require_layout

    for invalid in (("gu",), ("dn",), ()):
        with pytest.raises(RuntimeError, match="expected"):
            require_layout({"trit_parts": invalid, "trit_fallback": "failed"}, "ds", 3, 1)
    with pytest.raises(RuntimeError, match="requires the checked native"):
        require_layout({"trit_parts": ("gu", "dn")}, "ling", 8, 1)
    with pytest.raises(RuntimeError, match="expected"):
        require_layout({"trit_fallback": "validation failure"}, "ling", 4, 1)
    assert require_layout({"trit_fallback": "no five-trit experts"}, "ling", 4, 1)["parts"] == []



def test_prepare_keeps_a_legitimate_stock_projection(tmp_path, expert_image, native_library, monkeypatch):
    from test_trit_device import require_layout, require_program_mode

    manifest, ep, (gu, gum, _, dnm), core_slices = expert_image
    weight, scale, _ = trit.bank_blob_lengths(40, 5, trit.CODEC_S2K, 4)
    rows = (weight + scale + 4095) // 4096
    ep["dn_r"] = rows
    dn = np.zeros((4, rows, 8 * 4096), dtype=np.uint8)
    table = dnm.reshape(4, 4, 8, 64).view("<u4")
    for rank in range(4):
        table[rank, rank, :, :4] = [trit.CODEC_S2K, 0, weight, 0]
    monkeypatch.setenv("STRATA_TRIT_HOST_LIB", str(native_library))
    converted, status = trit.prepare(tmp_path / "absent.mckp", manifest, ep, (gu, gum, dn, dnm),
                                     core_slices, dn_cpb=4, appended=False)
    assert converted[2] is dn and converted[3] is dnm
    assert require_layout(status, "ling", 5, 1)["parts"] == ["gu"]
    programs = [{"role": "STRATA_GU_READER", "trits": True}, {"role": "STRATA_DN_READER", "trits": False}]
    require_program_mode(programs, parts=status["trit_parts"])
    with pytest.raises(RuntimeError, match="incompatible program layout"):
        require_program_mode(programs, parts=("gu", "dn"))


def test_vector_kernels_are_on_by_default(monkeypatch, expert_image):
    manifest, ep, arrays, slices = expert_image
    monkeypatch.delenv("STRATA_TRIT_SFPU")
    assert trit.requested() and not trit.explicit()
    _, metadata = trit.prepare("missing", manifest, ep, arrays, slices, dn_cpb=4, appended=False)
    assert set(metadata["trit_parts"]) == {"gu", "dn"}
    monkeypatch.setenv("STRATA_TRIT_SFPU", "1")
    assert trit.requested() and trit.explicit()


def test_switch_off_does_not_inspect_a_released_image(monkeypatch, expert_image):
    manifest, ep, arrays, slices = expert_image
    monkeypatch.setenv("STRATA_TRIT_SFPU", "0")
    assert not trit.requested()
    bad_manifest = dict(manifest, pack_version=None)
    packed, metadata = trit.prepare("missing", bad_manifest, ep, arrays, slices,
                                    dn_cpb=4, appended=False, codec_issue="malformed counts")
    assert packed is arrays and metadata == {}


def test_codec_declarations_allow_zero_counts_lists_and_require_down(expert_image, tmp_path):
    manifest, ep, arrays, _ = expert_image
    ep["codecs"] = {"gu": {"4": 4, "2": 0}, "dn": [4] * 4}
    image = trit.LayerImage(tmp_path / "test", manifest, ep, arrays)
    trit._validate_declarations(image)
    ep["codecs_dn"] = [2] * 4
    with pytest.raises(ValueError, match="dn codec declaration"):
        trit._validate_declarations(image)
    del ep["codecs_dn"]
    del ep["codecs"]["dn"]
    with pytest.raises(ValueError, match="missing dn codec declaration"):
        trit._validate_declarations(image)
    manifest["records"] = [dict(e=e, codec=4) for e in range(4)]
    trit._validate_declarations(image)
    del ep["codecs"], manifest["records"]
    with pytest.raises(ValueError, match="missing gu codec declaration"):
        trit._validate_declarations(image)


def test_projection_declarations_take_precedence_over_raw_records(expert_image, tmp_path):
    manifest, ep, arrays, _ = expert_image
    dnm = arrays[3].reshape(4, 4, 8, 64).view("<u4")
    for rank in range(4):
        dnm[rank, rank, :, 0] = trit.CODEC_S2K
    manifest["records"] = [dict(e=e, codec=4) for e in range(4)]
    ep["codecs"] = {"gu": {"4": 4}, "dn": {"2": 4, "4": 0}}
    image = trit.LayerImage(tmp_path / "test", manifest, ep, arrays)
    trit._validate_declarations(image)
    del ep["codecs"]["dn"]
    with pytest.raises(ValueError, match="dn codec declaration disagrees"):
        trit._validate_declarations(image)


@pytest.mark.parametrize("histogram", [
    {"4": 4, "04": 0}, {"4": 4, "bad": 0}, {"4": 4, "17": 0},
    {"4": 4, 4: 0}, {"4": 4, "2": False}, {"4": 4, "2": -1},
])
def test_reject_noncanonical_histograms(expert_image, tmp_path, histogram):
    manifest, ep, arrays, _ = expert_image
    ep["codecs"] = {"gu": histogram, "dn": [4] * 4}
    with pytest.raises(ValueError, match="invalid gu codec histogram"):
        trit._validate_declarations(trit.LayerImage(tmp_path / "test", manifest, ep, arrays))


def test_plan_checks_end_of_last_blob(expert_image, monkeypatch):
    _, ep, (gu, gum, _, _), _ = expert_image
    reference = trit._plan("gu", gu, gum, ep, ())
    last_start, last_size = reference.records[0, 0][-1].target[-1]
    monkeypatch.setattr(trit, "_BANK_LIMIT", last_start + last_size)
    trit._plan("gu", gu, gum, ep, ())
    monkeypatch.setattr(trit, "_BANK_LIMIT", last_start + last_size - 64)
    with pytest.raises(OverflowError, match="bank end"):
        trit._plan("gu", gu, gum, ep, ())


def test_device_checks_end_of_last_page():
    address = trit._BANK_LIMIT - 8192
    tensor = SimpleNamespace(
        shape=(2, 8 * 4096), buffer_address=lambda: address,
        memory_config=lambda: SimpleNamespace(shard_spec=SimpleNamespace(shape=(2, 4096))),
    )
    trit.check_device_pages(tensor, 2, 8)
    address += 4096
    with pytest.raises(OverflowError, match="bank address"):
        trit.check_device_pages(tensor, 2, 8)


@pytest.mark.parametrize("value", ["", "zero", "0", "-2"])
def test_invalid_dn_workers_fall_back_to_loader_default(monkeypatch, value):
    monkeypatch.delenv("STRATA_DN_CPB", raising=False)
    assert trit.requested_dn_cpb(8) == 8
    monkeypatch.setenv("STRATA_DN_CPB", "10")
    assert trit.requested_dn_cpb(8) == 10
    monkeypatch.setenv("STRATA_DN_CPB", value)
    with pytest.raises(ValueError, match="using the loader default"):
        trit.requested_dn_cpb(8)


def test_real_route_priority_supports_gu_only(expert_image):
    from test_trit_device import route_plan

    _, ep, arrays, _ = expert_image
    table = arrays[3].reshape(4, 4, 8, 64).view("<u4")
    for rank in range(4):
        table[rank, rank, :, 0] = trit.CODEC_S2K
    owner, pairs, picks, remote, _ = route_plan(arrays, ep, 1, 0)
    assert picks == [0] and list(owner[remote]) == [1, 2, 3]
    assert pairs[picks[0]] == (trit.CODEC_S15_5TRIT, trit.CODEC_S2K)


@pytest.mark.parametrize("failure", (IndexError, OverflowError))
def test_upload_exception_returns_original_layout(monkeypatch, capsys, failure, tmp_path):
    def refused(*args, **kwargs):
        assert kwargs["require_conversion"]
        assert kwargs["max_banks"] == 8
        raise failure("synthetic upload failure")

    monkeypatch.setattr(trit, "upload_image", refused)
    image = trit.LayerImage(tmp_path / "sample", {}, {}, ())
    packed, metadata = trit.try_upload_image(None, image, max_banks=8)
    assert packed is None and metadata == {"trit_fallback": "synthetic upload failure"}
    assert capsys.readouterr().out.splitlines() == ["[strata trit] sample: stock layout (synthetic upload failure)"]


def test_model_summary_respects_switch(monkeypatch, capsys):
    packs = (
        {"trit_parts": ("gu", "dn")}, {"trit_parts": ["gu"]},
        {"trit_fallback": "no five-trit experts"}, {"trit_fallback": None},
    )
    monkeypatch.setenv("STRATA_TRIT_SFPU", "0")
    trit.report_model("Ling", packs)
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("STRATA_TRIT_SFPU", "1")
    trit.report_model("Ling", packs)
    assert capsys.readouterr().out.splitlines() == [
        "[strata trit] Ling: converted 2/4 routed layers (1 GU, 1 GU+DN). "
        "Stock: no five-trit experts (1), no qualified expert image (1)."
    ]


def test_compose_all_four_v2_sources():
    for family, stem in trit._OPERATIONS:
        for role in ("READER", "WRITER", "COMPUTE"):
            source = trit.kernel_source(f"strata_moe_{family}.cpp", f"{stem}_{role}")
            assert source.startswith(f"#define {stem}_{role} 1\n#define STRATA_TRIT_SFPU 1\n")
            assert "strata_trit::" in source and "// @trit" not in source
            assert '#include "strata_' not in source
        if stem.endswith("GU"):
            assert "static_assert(KT % 20u != 12u," in source


def test_five_trit_sources_follow_the_read_back_switches(monkeypatch):
    # Other tests can replace the module, so use the one that trit imported from.
    config = trit._cb_overrides.__globals__

    def flags():
        trit._overlay.cache_clear()
        trit.kernel_source.cache_clear()
        monkeypatch.setitem(config, "_CB_OVERRIDES", None)
        found = {}
        for family, stem in trit._OPERATIONS:
            text = trit.kernel_source(f"strata_moe_{family}.cpp", f"{stem}_READER")
            found[family] = [line for line in text.splitlines()[:20] if line.startswith("#define STRATA_CB_")]
        return found

    monkeypatch.delenv("STRATA_CB_ALL", raising=False)
    assert not any(flags().values())
    monkeypatch.setenv("STRATA_CB_ALL", "1")
    assert all(flags().values())
    monkeypatch.undo()
    trit._overlay.cache_clear()
    trit.kernel_source.cache_clear()


@pytest.mark.parametrize(("kt", "cols"), [(0, 2), (36, 2), (40, 0)])
def test_reject_invalid_page_geometry(kt, cols):
    with pytest.raises(ValueError, match="unsupported five-trit geometry"):
        trit.page_count(kt, cols)


def test_reject_wrong_pack_revision_without_opening_it(expert_image):
    manifest, ep, arrays, slices = expert_image
    ep["pack_version"] = "old-four-runs"
    packed, metadata = trit.prepare("unused.mckp", manifest, ep, arrays, slices,
                                    dn_cpb=4, appended=False)
    assert packed is arrays
    assert metadata == {"trit_fallback": "outside the validated G128 Ling/DeepSeek EP4 layouts"}


def test_a_wrapped_stock_function_does_not_enter_the_five_trit_path_again():
    from functools import wraps
    from types import ModuleType

    calls = []

    def _uses_trits(pack, part):
        return part in pack["trit_parts"]

    scope = {"_uses_trits": _uses_trits}
    exec("def gate_up(x, P):\n    if _uses_trits(P, 'gu'):\n        return again(x, P)\n    return x + 1\n", scope)
    module = ModuleType("stock")
    module.gate_up, module.ttnn, module._cb = scope["gate_up"], None, None
    pack = {"trit_parts": ("gu",), "trit_layout": trit.S15_5TRIT_T_LAYOUT}
    scope["again"] = lambda x, P: trit._select(module, "gate_up", "gu", P, decode=True)(x, P)
    plain = trit._select(module, "gate_up", "gu", pack, decode=True)
    for _ in range(2):  # every profiler run puts a new wrapper there
        stock = scope["gate_up"]

        @wraps(stock)
        def phase(*args, **kwargs):
            calls.append(1)
            return stock(*args, **kwargs)

        module.gate_up = phase
        assert module.gate_up(1, pack) == 2
        assert trit._select(module, "gate_up", "gu", pack, decode=True) is plain  # and keeps the program cache
    assert len(calls) == 2
