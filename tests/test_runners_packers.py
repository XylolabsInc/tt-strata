# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for tt_strata runners, packers, verifiers, evaluator, and repository hygiene."""

import ast
import inspect
import sys
from pathlib import Path

import numpy as np

from tt_strata.packers import (
    pack_glm53_mckp,
    pack_qwen38_full,
    prepack_bfp4_bh_ep4,
    prepack_glm53_bh_ep4,
    transcode_ling32_strata,
)
from tt_strata.quant import build_strata, eval_strata, pack_sidecars, shard_strata
from tt_strata.runners import bh_kda_mla, bh_tp4_ops, glm53_runner, ling32_runner, paths, qwen38_runner
from tt_strata.verify import verify_glm53_cpu_ref, verify_ling32_cpu_ref, verify_qwen38_cpu_ref

ROOT = Path(__file__).resolve().parents[1]


def test_paths_env_and_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("TENSIX_KERNELS", str(tmp_path / "tk"))
    monkeypatch.setenv("TENSIX_MGD_DIR", str(tmp_path / "mgds"))
    monkeypatch.setenv("TENSIX_1X4_MGD", str(tmp_path / "m1x4.textproto"))
    monkeypatch.setenv("TT_STRATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TT_STRATA_STORE", str(tmp_path / "stores"))
    monkeypatch.setenv("TT_STRATA_RESULTS", str(tmp_path / "results"))

    assert paths.kernels_root() == str(tmp_path / "tk")
    assert paths.mesh_graph_descriptor_dir() == str(tmp_path / "mgds")
    assert paths.default_1x4_mgd() == str(tmp_path / "m1x4.textproto")
    assert paths.default_1x4_mgd("/custom/a.textproto") == "/custom/a.textproto"
    assert paths.default_cache_dir("s0") == str(tmp_path / "cache" / "s0")
    assert paths.default_store_dir("m") == str(tmp_path / "stores" / "m")
    assert paths.default_results_path("out.json") == str(tmp_path / "results" / "out.json")


def test_descriptor_lookup_does_not_initialize_ttnn(monkeypatch, tmp_path):
    monkeypatch.delenv("TENSIX_MGD_DIR", raising=False)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    package = tmp_path / "ttnn"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('unexpected device import')")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert paths.mesh_graph_descriptor_dir() == str(package / "tt_metal" / "fabric" / "mesh_graph_descriptors")
    assert "ttnn" not in sys.modules


def test_stage_specs_across_models_and_modes(tmp_path):
    for mod, n_layers in ((qwen38_runner, 48), (ling32_runner, 42), (glm53_runner, 45)):
        tp4 = mod.build_stage_specs("tp4ep4", cache_dir=str(tmp_path), mgd_override="m1x4.textproto")
        assert len(tp4) == 1 and tp4[0]["layers"] == list(range(n_layers))
        assert tp4[0]["mgd"] == "m1x4.textproto" and Path(tp4[0]["cache"]).parent == tmp_path

        tp2 = mod.build_stage_specs("tp2pp2", cache_dir=str(tmp_path), mgd_override="m1x2.textproto")
        assert len(tp2) == 2 and tp2[0]["layers"] + tp2[1]["layers"] == list(range(n_layers))

        pp4 = mod.build_stage_specs("pp4", cache_dir=str(tmp_path), mgd_override="m1x1.textproto")
        assert len(pp4) == 4 and sum((s["layers"] for s in pp4), []) == list(range(n_layers))


def test_runner_packer_verifier_and_eval_helpers():
    for sym in ("reduce_add_mesh", "all_gather_mesh", "reduce_add_rmsnorm_mesh", "decode_local_max16_host"):
        assert callable(getattr(bh_tp4_ops, sym)), sym
    assert hasattr(bh_kda_mla.BlackholeSinkhornMHC, "inject_reduce4")
    sig = inspect.signature(prepack_bfp4_bh_ep4.prepack_one)
    assert "gu_ps" in sig.parameters and sig.parameters["gu_ps"].default == 1
    for mod in (
        pack_glm53_mckp,
        pack_qwen38_full,
        prepack_glm53_bh_ep4,
        transcode_ling32_strata,
        verify_ling32_cpu_ref,
        verify_qwen38_cpu_ref,
        verify_glm53_cpu_ref,
        build_strata,
        shard_strata,
        pack_sidecars,
    ):
        assert callable(getattr(mod, "main", None)) or hasattr(mod, "__file__")

    # Self-KL must be 0.0 when candidate logits match BF16 reference logprobs
    logits = np.array([[4.0, 2.0, 1.0, 0.0]], dtype=np.float32)
    lse = np.log(np.exp(logits).sum(axis=1)).astype(np.float32)
    ids = np.array([[10, 20, 30, 40]], dtype=np.int32)
    ref_lp = (logits - lse[:, None]).astype(np.float32)
    kl_sum, t1, rows, miss = eval_strata.score_tf_against_ref(ids, logits, lse, ids, ref_lp, vocab_size=4)
    assert rows == 1 and t1 == 1 and miss == 0.0 and kl_sum < 1e-6


def test_glm53_packer_repo_and_model_name_resolution(tmp_path, capsys):
    assert pack_glm53_mckp.resolve_base_url("perplexity-ai/hydra-1-flash", "0932da0b") == (
        "https://huggingface.co/perplexity-ai/hydra-1-flash/resolve/0932da0b"
    )
    pack_glm53_mckp.main(["--dry-run", "--repo", "perplexity-ai/hydra-1-flash", "--revision", "0932da0b"])
    out = capsys.readouterr().out
    assert '"model": "perplexity-ai/hydra-1-flash"' in out
    assert '"revision": "0932da0b"' in out

    store = tmp_path / "hydra_store"
    store.mkdir()
    assert glm53_runner._resolve_model_name(store) == "zai-org/GLM-5.3-Flash"
    (store / "pack_state.json").write_text('{"repo": "perplexity-ai/hydra-1-flash"}', encoding="utf-8")
    assert glm53_runner._resolve_model_name(store) == "perplexity-ai/hydra-1-flash"
    assert glm53_runner._resolve_model_name(store, "custom/model") == "custom/model"

    # EP4 rank balance: every layer quota is divisible by 4 and balanced across e % 4 ranks
    for s3_frac in (0.30, 0.50, 0.60, 0.62, 0.65):
        for lid in range(pack_glm53_mckp.FIRST_MOE_LAYER, pack_glm53_mckp.N_LAYERS):
            q = pack_glm53_mckp.layer_s3_quota(lid, s3_frac)
            assert q % 4 == 0 and 0 <= q <= pack_glm53_mckp.E_MOE
    norms = {e: float((e * 37) % 288) for e in range(pack_glm53_mckp.E_MOE)}
    s3 = pack_glm53_mckp.select_ep4_s3_experts(norms, 196)
    assert len(s3) == 196
    assert [sum(1 for e in s3 if e % 4 == r) for r in range(4)] == [49, 49, 49, 49]


def test_repo_python_ast_and_hygiene():
    for py in sorted((ROOT / "tt_strata").rglob("*.py")):
        txt = py.read_text(encoding="utf-8")
        ast.parse(txt, filename=str(py))
        for bad in ('"/tmp/', "'/tmp/", "STRATA_ROOT", "STRATA_VENDOR_DIR", "TENSIX_ROOT"):
            assert bad not in txt, (py.relative_to(ROOT), bad)


def test_host_bfp4_tile_packing_needs_no_ttnn(monkeypatch):
    import torch
    from tt_strata.format.tensix_format import bfp4_tiles_bytes

    monkeypatch.setitem(sys.modules, "ttnn", None)
    monkeypatch.setitem(sys.modules, "tt_strata.kernels.strata_moe", None)
    # Exactly representable +/-1 use exponent 127 and magnitudes 4.
    mat = torch.tensor([1., -1.]).repeat(32, 16)
    tile = bfp4_tiles_bytes(mat)
    assert tile.shape == (1, 1, 576)
    assert torch.all(tile[..., :64] == 127)
    assert torch.all(tile[..., 64:] == 0xC4)
    assert not bfp4_tiles_bytes(torch.zeros_like(mat)).any()
    monkeypatch.setattr(pack_qwen38_full, "KT", 4)
    monkeypatch.setattr(pack_qwen38_full, "PAIRS", 4)
    x = torch.ones((128, 128))
    data = pack_qwen38_full.pack_one_expert_bfp4(x, -x, x)
    assert len(data) == 3 * 4 * 4 * 576
    assert data[:576] != data[576:1152]


def test_flash_mla_skips_full_decode_mask(monkeypatch):
    from unittest.mock import MagicMock

    import torch

    tt = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.delenv("STRATA_FLASH_MLA", raising=False)
    dev = object()
    assert bh_kda_mla._make_causal_mask_tile(dev, 4, 4224) is None
    tt.from_torch.assert_not_called()
    monkeypatch.setenv("STRATA_FLASH_MLA", "0")
    assert bh_kda_mla._make_causal_mask_tile(dev, 4, 32) is tt.from_torch.return_value
    table = tt.from_torch.call_args.args[0]
    assert torch.equal(table, torch.full((32, 32), -1e4, dtype=torch.bfloat16).triu(1))
    tt.ReplicateTensorToMesh.assert_called_once_with(dev)
