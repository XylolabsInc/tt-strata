# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tt_strata.runners.bh_kda_mla import swiglu_clamped_ref
from tt_strata.verify import kl_ling32_air as score


def test_ant_reference_clamps_activated_gate():
    prefix = "model.layers.35.mlp."
    cfg = dict(first_k_dense_replace=2, num_experts_per_tok=1, n_group=1, topk_group=1,
               routed_scaling_factor=2.0, norm_topk_prob=True, expert_swiglu_limit_list=[0] * 35 + [4],
               share_expert_swiglu_limit_list=[0] * 35 + [5])
    gate, up, down = (torch.tensor([[x]], dtype=torch.float32) for x in (6, 8, 1))
    zero = torch.zeros((1, 1))
    weights = {prefix + "gate.weight": zero, prefix + "gate.expert_bias": zero[0],
               prefix + "shared_experts.gate_proj.weight": gate,
               prefix + "shared_experts.up_proj.weight": -up, prefix + "shared_experts.down_proj.weight": down}
    source = SimpleNamespace(cfg=cfg, experts=lambda _layer, _ids: [(0, (gate, up, down))])
    x = torch.ones((1, 1))
    # Routed +4 * 4, shared +5 * -5. Clamping the gate input would give -9.1204.
    assert score.feed_forward(x, weights, source, 35).item() == -9.0
    assert swiglu_clamped_ref(x, gate, up, down, 4).item() == pytest.approx(15.712220)


class FakeStage:
    cfg = {"vocab_size": 5, "max_position_embeddings": 4224}
    vocab = 5
    settings = {"implementation": "same stage"}

    def __init__(self, shift=0):
        self.shift = shift
        self.calls = []
        self.context = []

    def row(self):
        logits = torch.zeros(self.vocab)
        logits[(sum(self.context) + self.shift) % self.vocab] = 2
        return logits

    def prefill_stage(self, tokens, payload, *, return_logits):
        assert payload is None and return_logits
        self.calls.append(("prefill", tuple(tokens)))
        self.context = list(tokens)
        return -1, {"logits": self.row()}

    def decode_stage(self, token, pos, payload, *, return_logits):
        assert payload is None and return_logits and pos == len(self.context)
        self.calls.append(("decode", token, pos))
        self.context.append(token)
        return self.row()


def test_teacher_forcing_aligns_every_logit_and_resets_context(tmp_path):
    stage = FakeStage()
    tokens = [[2, 4, 1], [3, 2]]
    token_report = [{"rows": len(ids), "sha256": str(i)} for i, ids in enumerate(tokens)]
    score.save_runner_logits(stage, tokens, token_report, tmp_path / "runner", stage.settings)
    assert stage.calls == [("prefill", (2,)), ("decode", 4, 1), ("decode", 1, 2),
                           ("prefill", (3,)), ("decode", 2, 1)]
    paths, settings = score.runner_logits(tmp_path / "runner", token_report, stage.cfg)
    assert settings == stage.settings
    assert [np.load(path).argmax(-1).tolist() for path in paths] == [[2, 1, 2], [3, 0]]
    with pytest.raises(ValueError, match="token IDs"):
        score.runner_logits(tmp_path / "runner", token_report[::-1], stage.cfg)
    (tmp_path / "runner/manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        score.runner_logits(tmp_path / "runner", token_report, stage.cfg)


def test_kl_worse_candidate_has_nonzero_exit(tmp_path, monkeypatch):
    stage = FakeStage()
    paths = [tmp_path / f"text{i}.json" for i in range(3)]
    for i, path in enumerate(paths):
        path.write_text(json.dumps([i + 1, 1, 3] * 340))
    tokens, token_report = score.read_token_files(paths, stage.vocab, stage.cfg["max_position_embeddings"])
    present_dir = tmp_path / "present"
    candidate_dir = tmp_path / "candidate"
    score.save_runner_logits(stage, tokens, token_report, present_dir, stage.settings)
    score.save_runner_logits(FakeStage(shift=1), tokens, token_report, candidate_dir, stage.settings)
    original, _ = score.runner_logits(present_dir, token_report, stage.cfg)
    monkeypatch.setattr(score, "Weights", lambda *_args: SimpleNamespace(cfg=stage.cfg))
    monkeypatch.setattr(score, "save_logits", lambda *_args: original)
    output = tmp_path / "score"
    args = ["--original", str(tmp_path), "--present-logits", str(present_dir), "--candidate-logits", str(candidate_dir),
            "--tokens", *(str(path) for path in paths), "--out-dir", str(output), "--cpu-threads", "1"]
    with pytest.raises(SystemExit) as exc:
        score.main(args)
    assert exc.value.code == 1
    report = json.loads((output / "report.json").read_bytes())
    assert report["rows"] == 3060 and report["present"]["mean_nats"] == 0
    assert report["candidate_at_most_present"] is False
    assert report["candidate"]["mean_nats"] == pytest.approx(2 * (np.exp(2) - 1) / (np.exp(2) + 4))
    paths[-1].write_text(json.dumps([2, 1, 3]))
    with pytest.raises(ValueError, match="3060 positions"):
        score.read_token_files(paths, stage.vocab, stage.cfg["max_position_embeddings"])


def test_kl_near_tie_does_not_score_below_identical(tmp_path):
    rng = torch.Generator().manual_seed(2102)
    exact = torch.randn(1, 17, generator=rng)
    for _ in range(4):
        different = exact + 1e-5 * torch.randn(1, 17, generator=rng)
    a, b = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(a, exact.numpy())
    np.save(b, different.numpy())
    assert score.kl([a], [a])["mean_nats"] == 0
    assert score.kl([a], [b])["mean_nats"] > 0
