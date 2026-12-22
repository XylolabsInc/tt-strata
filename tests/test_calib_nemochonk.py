# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The NemoChonk calibration driver on a tiny random model: engine checks, then text -> stores -> packed experts."""

import base64
import http.server
import json
import sys
import threading

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tt_strata.format.strata_calib import load_calib_store
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, fwht128
from tt_strata.packers import pack_nemochonk_flash as pk
from tt_strata.quant import calib_nemochonk as calib
from tt_strata.verify import nemochonk_ref as ref

E, HIDDEN, LATENT, DIM, VOCAB = 8, 1024, 256, 32, 64
PARAMS = {
    "dim": DIM, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-5, "squared_relu_tanh_clamp_scale": 16.0,
    "hybrid_layer_pattern": "M-ME*EM",
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    "gdp": {"n_qk_heads": 2, "qk_head_dim": 16, "v_head_dim": 8, "num_householder": 3, "decay": {"lower_bound": -20.0}},
    "dsa": {"topk": 2048, "sharing": "off,off,off,off,full,off,off"},
    "moe": {"num_experts": E, "num_experts_per_tok": 2, "routed_scale": 3.0, "router_bias_space": "logit",
            "expert_latent_dim": LATENT, "expert_hidden_dim": HIDDEN},
}  # fmt: skip


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d, g, bf = tmp_path_factory.mktemp("model"), torch.Generator().manual_seed(0), torch.bfloat16
    t = {}

    def rand(name, *shape, scale=None):
        t[name] = (torch.randn(*shape, generator=g) * (shape[-1] ** -0.5 if scale is None else scale)).to(bf)

    def connection(pre):
        rand(f"{pre}.reader.read_logit", 3, scale=1)
        rand(f"{pre}.writer.write_logit", 3, scale=1)
        rand(f"{pre}.writer.discount.retention_logit", 3, scale=1)

    rand("tok_embeddings.weight", VOCAB, DIM, scale=1)
    rand("output.weight", VOCAB, DIM, scale=1)
    rand("wide_residual_readout.read_logit", 3, scale=1)
    t["norm.weight"] = torch.ones(DIM, dtype=bf)
    for b in pk.parse_blocks(PARAMS):
        p = f"layers.{b['mixer_idx']}."
        connection(p + "attention_connection")
        t[p + "attention_norm.weight"] = torch.ones(DIM, dtype=bf)
        if b["mixer_type"] == "gdp":
            for n, out in (("wq", 32), ("wk", 96), ("wv", 48), ("wo_gate", 16), ("w_decay", 2), ("w_beta", 6)):
                rand(f"{p}attention.{n}.weight", out, DIM)
            for n, ch in (("q", 32), ("k", 96), ("v", 48)):
                rand(f"{p}attention.{n}_conv1d.weight", ch, 4, scale=0.5)
            rand(p + "attention.wo.weight", DIM, 16)
            rand(p + "attention.decay.A_log", 2, scale=0.3)
            rand(p + "attention.decay.dt_bias", 2, scale=0.3)
            t[p + "attention.o_norm.weight"] = torch.ones(16, dtype=bf)
        else:
            for n, out in (("wq", 32), ("wk", 16), ("wv", 16)):
                rand(f"{p}attention.{n}.weight", out, DIM)
            rand(p + "attention.wo.weight", DIM, 32)
        if b["ffn_type"] == "none":
            continue
        connection(p + "ffn_connection")
        t[p + "ffn_norm.weight"] = torch.ones(DIM, dtype=bf)
        name = f"layers.{b['ffn_idx']}.ffn.ffn" if b["ffn_type"] == "dense" else p + "shared_experts"
        rand(f"{name}.w1.weight", 64, DIM)
        rand(f"{name}.w2.weight", DIM, 64)
        if b["ffn_type"] == "moe":
            rand(p + "shortcut_moe_reader.read_logit", 3, scale=1)
            t[p + "shortcut_moe_pre_norm.weight"] = torch.ones(DIM, dtype=bf)
            rand(p + "gate.weight", E, DIM, scale=1)
            t[p + "router_biases"] = torch.zeros(E)
            rand(p + "routed_expert_down_proj.weight", LATENT, DIM)
            rand(p + "routed_expert_up_proj.weight", DIM, LATENT)
            t[p + "routed_expert_norm.weight"] = torch.ones(LATENT, dtype=bf)
            for e in range(E):
                for n, rows, cols in (("w1", HIDDEN, LATENT), ("w2", LATENT, HIDDEN)):
                    x = f"{p}experts.{e}.{n}."
                    t[x + "weight"] = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
                    t[x + "weight_scale"] = torch.randint(120, 124, (rows, cols // 32), dtype=torch.uint8, generator=g)
    save_file(t, str(d / "a.safetensors"))
    (d / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(t, "a.safetensors")})
    )
    (d / "params.json").write_text(json.dumps(PARAMS))
    (d / "tekken.json").write_text("{}")
    (d / "LICENSE.md").write_text("")
    ids = torch.randint(0, VOCAB, (12, 512), generator=g).tolist()
    (d / "calib.json").write_text(json.dumps(ids[:8]))
    (d / "score.json").write_text(json.dumps(ids[8:]))
    return d


def test_gated_delta_product_matches_a_token_by_token_fp64_recurrence(model):
    w = ref.Weights(model)
    c = ref.Config.from_params(w.params)
    t, _ = ref.load_block(w, c.blocks[0], c)
    x = torch.randn(1, 9, DIM, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    got = ref.gated_delta_product(x, t, c)

    a = {k.split(".", 1)[1]: v for k, v in t.items() if k.startswith("attention.")}
    lin = {n: F.linear(x[0], a[f"{n}.weight"]) for n in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")}

    def conv(n, i):  # causal, one kernel per channel
        past = torch.cat([torch.zeros(3, lin["w" + n].shape[1]), lin["w" + n].float()])[i : i + 4]
        return F.silu((past.T * a[f"{n}_conv1d.weight"].float()).sum(1).to(torch.bfloat16)).double()

    s, rows = torch.zeros(2, 8, 16, dtype=torch.float64), []
    for i in range(9):
        q, k, v = conv("q", i).view(2, 16), conv("k", i).view(2, 3, 16), conv("v", i).view(2, 3, 8)
        q, k = (y / (y.square().sum(-1, keepdim=True) + 1e-6).sqrt() for y in (q, k))
        rate = a["decay.A_log"].double().exp() * F.softplus(lin["w_decay"][i].double() + a["decay.dt_bias"].double())
        beta = lin["w_beta"][i].double().sigmoid().view(2, 3)
        s = s * (-rate).clamp_min(-20).exp()[:, None, None]
        for j in range(3):
            pred = torch.einsum("hvk,hk->hv", s, k[:, j])
            s = s + torch.einsum("hv,hk->hvk", (v[:, j] - pred) * beta[:, j, None], k[:, j])
        y = torch.einsum("hvk,hk->hv", s, q) / 4
        y = y * F.silu(lin["wo_gate"][i].double()).view(2, 8)
        rows.append((y / (y.square().mean(-1, keepdim=True) + 1e-5).sqrt()).flatten())
    want = F.linear(torch.stack(rows).float(), a["wo.weight"].float())
    assert torch.allclose(got[0].float(), want, atol=0.02, rtol=0.02)


def test_blocks_are_causal(model):
    w = ref.Weights(model)
    c = ref.Config.from_params(w.params)
    table = w.tensors(["tok_embeddings.weight"])["tok_embeddings.weight"]
    a = torch.arange(40)[None] % VOCAB
    b = a.clone()
    b[0, 30:] = 5
    x, y = ref.embed(a, table, c), ref.embed(b, table, c)
    for block in c.blocks:
        t, packed = ref.load_block(w, block, c)
        experts = [ref.dequant_mxfp4(packed[p, "raw"], packed[p, "scale"]) for p in ("w1", "w2")] if packed else None
        x, y = (ref.forward_block(s, block, t, c, experts) for s in (x, y))
    assert torch.allclose(x[:, :30].float(), y[:, :30].float(), atol=0.05)
    assert not torch.allclose(x[:, 30:].float(), y[:, 30:].float(), atol=0.05)


def _args(model, out, *extra):
    return ["--src-dir", str(model), "--calib-text", str(model / "calib.json"), "--out", str(out), "--seqs", "8", "--seq-len", "512",
            "--n-slices", "2", "--device", "cpu", *extra]  # fmt: skip


def test_text_to_packed_experts(model, tmp_path, monkeypatch):
    plan = {str(s): {"w1": [CODEC_S3K, CODEC_S2K] * 4, "w2": [CODEC_S2K] * 6 + [CODEC_S3K] * 2} for s in (2, 4)}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    out = tmp_path / "stores"
    extra = [
        "--codec-plan",
        str(tmp_path / "plan.json"),
        "--score-text",
        str(model / "score.json"),
        "--score-chunks",
        "4",
    ]
    res = calib.main(_args(model, out, *extra))
    assert res["calibrated"]["kl"] < res["rtn"]["kl"]
    for sub in (2, 4):
        err = load_calib_store(out, sub)["calib"]["held_out_error"]
        assert 0 < err["calibrated"] < 0.8 * err["rtn"]

    assert calib.main(_args(model, out, *extra)) == res  # a finished run only scores again
    with pytest.raises(ValueError, match="other inputs"):
        calib.main(_args(model, out))
    (out / "progress.pt").rename(tmp_path / "progress.pt")
    with pytest.raises(ValueError, match="already holds stores"):  # stores of two runs must not mix
        calib.main(_args(model, out, *extra))

    packed = tmp_path / "packed"
    packer = [
        "pack",
        "--src-dir",
        str(model),
        "--out-dir",
        str(packed),
        "--skip-dense",
        "--chips",
        "1",
        "--n-slices",
        "2",
        "--dn-cpb",
        "1",
        "--workers",
        "2",
    ]
    monkeypatch.setattr(pk.shutil, "disk_usage", lambda _: type("U", (), {"free": 1 << 40})())
    monkeypatch.setattr(sys, "argv", [*packer, "--calib-codes", str(out), "--codec-plan", str(tmp_path / "plan.json")])
    pk.main()
    for sub in (2, 4):
        meta = json.loads((packed / f"experts/layer_{sub:02d}_s1.mckp.json").read_text())
        assert (
            meta["calibrated"] and meta["codecs"] == plan[str(sub)]["w1"] and meta["codecs_dn"] == plan[str(sub)]["w2"]
        )

    other = [str(tmp_path / "other") if a == str(packed) else a for a in packer if a != "--skip-dense"]
    other[other.index("--n-slices") + 1] = "1"
    monkeypatch.setattr(sys, "argv", [*other, "--calib-codes", str(out), "--codec-plan", str(tmp_path / "plan.json")])
    with pytest.raises(ValueError, match="calibrated with --n-slices 2, not 1"):
        pk.main()
    assert not (tmp_path / "other/dense").exists() and not (tmp_path / "other/experts").exists()


def test_a_stopped_run_continues_to_the_same_codes(model, tmp_path, monkeypatch):
    calib.main(_args(model, tmp_path / "whole"))
    real, calls = ref.load_block, []

    def stop_at_block_two(w, block, c):
        calls.append(block["block_idx"])
        if block["block_idx"] == 2:
            raise KeyboardInterrupt
        return real(w, block, c)

    monkeypatch.setattr(ref, "load_block", stop_at_block_two)
    with pytest.raises(KeyboardInterrupt):
        calib.main(_args(model, tmp_path / "parts"))
    monkeypatch.setattr(ref, "load_block", real)
    calib.main(_args(model, tmp_path / "parts"))
    for sub in (2, 4):
        a, b = (load_calib_store(tmp_path / d, sub) for d in ("whole", "parts"))
        for p in ("w1", "w2"):
            assert torch.equal(a[p][CODEC_S2K]["q"], b[p][CODEC_S2K]["q"]) and torch.equal(
                a[p][CODEC_S2K]["s"], b[p][CODEC_S2K]["s"]
            )


def test_nano_router_and_decay_settings(model, tmp_path):
    """Nano adds the router bias to the sigmoid scores and has no decay floor; Flash uses the logits and -20."""
    p = json.loads(json.dumps(PARAMS))
    p["moe"]["router_bias_space"], p["gdp"]["decay"]["lower_bound"] = "score", None
    flash, nano = ref.Config.from_params(PARAMS), ref.Config.from_params(p)
    x = torch.eye(DIM, dtype=torch.bfloat16)[:1]
    gate, bias = torch.zeros(E, DIM), torch.zeros(E)
    gate[:3, 0] = torch.tensor([4.0, 3.0, 2.0])  # sigmoid: 0.982, 0.953, 0.881
    bias[2] = 0.2  # enough to win on scores, too little on logits
    t = {
        "gate.weight": gate,
        "router_biases": bias,
        "routed_expert_down_proj.weight": torch.zeros(LATENT, DIM, dtype=torch.bfloat16),
    }
    assert sorted(ref.route(x, t, flash)[1][0].tolist()) == [0, 1]
    ids, w = ref.route(x, t, nano)[1:]
    assert sorted(ids[0].tolist()) == [0, 2]
    assert w.sum().item() == pytest.approx(3.0) and w[0].max() / w[0].min() == pytest.approx(
        0.98201 / 0.88080, rel=1e-3
    )

    w = ref.Weights(model)
    t, _ = ref.load_block(w, nano.blocks[0], nano)
    t["attention.decay.dt_bias"] = torch.full((2,), 40.0, dtype=torch.bfloat16)  # decay far below -20
    x = torch.randn(1, 6, DIM, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    assert torch.isfinite(ref.gated_delta_product(x, t, nano)).all()


def test_hessian_prior_and_split_match_a_direct_computation(monkeypatch):
    c = ref.Config.from_params(PARAMS)
    g = torch.Generator().manual_seed(3)
    n, k = 400, c.top_k
    z = torch.randn(n, LATENT, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E - 1, generator=g)[:k] for _ in range(n)])  # expert E-1 sees nothing
    w = torch.rand(n, k, generator=g)
    fitted = torch.arange(n) < 300
    routed = calib.Routed(z, ids, w, fitted, E)
    w1, w2 = (
        torch.randn(E, *s, generator=g).mul(0.05).to(torch.bfloat16) for s in ((HIDDEN, LATENT), (LATENT, HIDDEN))
    )
    seen = []

    def spy(rot, hess, codec, **kw):
        seen.append(hess.clone())
        return real(rot, hess, codec, **kw)

    real = calib.calibrate_strata_codes
    monkeypatch.setattr(calib, "calibrate_strata_codes", spy)
    plan = {p: [CODEC_S2K] * E for p in ("w1", "w2")}
    calib.calibrate_block(routed, w1, w2, plan, c, HIDDEN // 2, E)

    def inputs(p, e):
        rows = [(t, j) for t in range(300) for j in range(k) if ids[t, j] == e]
        x = torch.stack([z[t] for t, _ in rows]) if rows else z[:0]
        if p == "w2":
            x = ref.activation(F.linear(x, w1[e]), c.clamp)
        return fwht128(x.float()) * torch.tensor([float(w[t, j]) for t, j in rows]).view(-1, 1)

    for p, width, got in (("w1", LATENT, seen[0]), ("w2", HIDDEN // 2, seen[1])):
        feats = [inputs(p, e) for e in range(E)]
        diag = sum(f.square().sum(0) for f in feats) / (300 * k) / 300 * calib.PRIOR[p]
        for e in (0, 3, E - 1):
            for s in range(len(diag) // width):
                cut = slice(s * width, (s + 1) * width)
                want = feats[e][:, cut].T @ feats[e][:, cut] / 300 + torch.diag(diag[cut])
                assert torch.allclose(got[e * (len(diag) // width) + s], want, rtol=1e-3, atol=1e-5)


def test_text_is_tokenized_with_the_model_pattern(model, tmp_path, monkeypatch):
    pytest.importorskip("regex")
    vocab = [bytes([b]) for b in range(256)] + [b" the", "é".encode(), b"cat"]
    tekken = {
        "config": {"default_num_special_tokens": 10, "default_vocab_size": 300, "pattern": r" ?\p{L}+|\s+|[^\s\p{L}]"},
        "special_tokens": [],
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(vocab)],
    }
    (tmp_path / "tekken.json").write_text(json.dumps(tekken))
    (tmp_path / "a.txt").write_text("cat the é" * 3, encoding="utf-8")
    ids = calib.read_tokens([tmp_path / "a.txt"], tmp_path / "tekken.json", 1, 4)
    assert ids.tolist() == [[10 + 258, 10 + 256, 10 + 32, 10 + 257]]  # "cat", " the", " ", "é"
    (tmp_path / "b.txt").write_text("".join(chr(97 + i) + "." for i in range(7)))  # 7 rows of 2 tokens, 4 wanted
    rows = calib.read_tokens([tmp_path / "b.txt"], tmp_path / "tekken.json", 4, 2)
    assert (rows[:, 0] - 10 - 97).tolist() == [0, 1, 3, 5]
    monkeypatch.setitem(sys.modules, "regex", None)
    with pytest.raises(RuntimeError, match="regex"):
        calib.read_tokens([tmp_path / "a.txt"], tmp_path / "tekken.json", 1, 4)


@pytest.fixture
def servers(monkeypatch):
    """A "hub" that redirects to a second host, which serves the bytes 0..99 and cuts its first answer short."""
    log = {"hub": [], "cdn": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            side = "hub" if self.server is hub else "cdn"
            log[side].append(dict(self.headers))
            if "missing" in self.path:
                self.send_error(404)
            elif side == "hub":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{cdn.server_port}{self.path}")
                self.end_headers()
            else:
                a, b = (int(v) for v in self.headers["Range"][6:].split("-"))
                body = bytes(range(100))[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:3] if len(log["cdn"]) == 1 else body)

        def log_message(self, *_):
            pass

    hub, cdn = (http.server.HTTPServer(("127.0.0.1", 0), Handler) for _ in range(2))
    for s in (hub, cdn):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(ref.time, "sleep", lambda _: None)
    monkeypatch.setenv("HF_TOKEN", "secret")
    w = object.__new__(ref.Weights)
    w.dir, w.url = None, f"http://127.0.0.1:{hub.server_port}/"
    yield w, log
    for s in (hub, cdn):
        s.shutdown()
        s.server_close()


def test_streaming_retries_and_keeps_the_token_at_the_first_host(servers):
    w, log = servers
    assert w.read("shard", 10, 30) == bytes(range(10, 30))
    assert len(log["cdn"]) == 2  # the first answer was cut short
    assert all(h.get("Authorization") == "Bearer secret" for h in log["hub"])
    assert not any("Authorization" in h for h in log["cdn"])
    before = len(log["hub"])
    with pytest.raises(RuntimeError, match="404"):
        w.read("missing", 0, 4)
    assert len(log["hub"]) == before + 1  # no retries for a wrong name


def test_inputs_are_checked(model, tmp_path):
    with pytest.raises(ValueError, match="share"):
        calib.main(_args(model, tmp_path / "a", "--score-text", str(model / "calib.json"), "--score-chunks", "2"))
    with pytest.raises(ValueError, match="need 9"):
        calib.main([*_args(model, tmp_path / "b"), "--seqs", "9"])
    with pytest.raises(ValueError, match="commit hash"):
        ref.Weights(repo="org/model", revision="main")
