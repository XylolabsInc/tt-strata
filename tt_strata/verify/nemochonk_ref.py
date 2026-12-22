# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""PyTorch reference engine for NemoChonk (Nano and Flash), one decoder block at a time.

It runs whole sequences of up to `dsa.topk` tokens (2,048 for both models). At that length the sparse attention keeps
every position, so the indexer is not needed. Weights come from a local folder with the consolidated safetensors shards
or from a pinned Hugging Face commit over HTTPS ranges, without a copy on disk.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tt_strata.packers.pack_nemochonk_flash import parse_blocks

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8}
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
HEAD_KEYS = ("wide_residual_readout.read_logit", "norm.weight", "output.weight")


class Weights:
    """Read tensors by name from `src_dir`, or from `repo` at a full commit hash."""

    def __init__(
        self, src_dir: Path | None = None, repo: str | None = None, revision: str | None = None, threads: int = 16
    ):
        if (src_dir is None) == (repo is None):
            raise ValueError("give either src_dir or repo")
        self.dir = Path(src_dir) if src_dir else None
        if repo:
            if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
                raise ValueError("a repo needs a full 40-character commit hash as its revision")
            self.url = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.source = f"{repo}@{revision}" if repo else None
        self.map = json.loads(self.read("consolidated.safetensors.index.json"))["weight_map"]
        self.params = json.loads(self.read("params.json"))
        self.headers: dict[str, tuple[int, dict]] = {}
        self.pool = ThreadPoolExecutor(threads)

    def read(self, name: str, start: int = 0, end: int | None = None) -> bytes:
        if self.dir is not None:
            with open(self.dir / name, "rb") as f:
                f.seek(start)
                return f.read() if end is None else f.read(end - start)
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url + name)
                if end is not None:
                    req.add_header("Range", f"bytes={start}-{end - 1}")
                if token := os.environ.get("HF_TOKEN"):
                    req.add_unredirected_header("Authorization", f"Bearer {token}")  # not sent on to the download host
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if end is None or len(data) == end - start:
                    return data
                raise OSError(f"{name}: got {len(data)} of {end - start} bytes")
            except (OSError, http.client.HTTPException) as err:
                if getattr(err, "code", None) in (401, 403, 404):
                    raise RuntimeError(
                        f"{self.url}{name}: HTTP {err.code}; check the repo, the revision and HF_TOKEN"
                    ) from err
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        raise AssertionError

    def _place(self, key: str):
        shard = self.map[key]
        if shard not in self.headers:
            n = struct.unpack("<Q", self.read(shard, 0, 8))[0]
            self.headers[shard] = (8 + n, json.loads(self.read(shard, 8, 8 + n)))
        base, head = self.headers[shard]
        lo, hi = head[key]["data_offsets"]
        return shard, base + lo, base + hi, key, _DTYPES[head[key]["dtype"]], head[key]["shape"]

    def tensors(self, keys) -> dict[str, torch.Tensor]:
        spans: list[list] = []
        for item in sorted(self._place(k) for k in keys):  # merge neighbours into reads of up to 48 MiB
            if (
                spans
                and spans[-1][0] == item[0]
                and item[1] - spans[-1][2] <= 1 << 20
                and item[2] - spans[-1][1] <= 48 << 20
            ):
                spans[-1][2] = max(spans[-1][2], item[2])
                spans[-1][3].append(item)
            else:
                spans.append([item[0], item[1], item[2], [item]])

        def fetch(span):
            shard, a, b, items = span
            raw = np.frombuffer(self.read(shard, a, b), dtype=np.uint8)
            return {
                k: torch.from_numpy(raw[lo - a : hi - a].copy()).view(dt).reshape(shape)
                for _, lo, hi, k, dt, shape in items
            }

        out: dict[str, torch.Tensor] = {}
        for part in self.pool.map(fetch, spans):
            out.update(part)
        return out


@dataclass(frozen=True)
class Config:
    dim: int
    n_heads: int
    head_dim: int
    eps: float
    clamp: float
    residuals: int
    max_forget: float
    gdp_heads: int
    gdp_k: int
    gdp_v: int
    householder: int
    decay_floor: float | None
    max_len: int
    experts: int
    top_k: int
    routed_scale: float
    bias_space: str
    latent: int
    hidden: int
    blocks: tuple[dict, ...]

    @classmethod
    def from_params(cls, p: dict) -> Config:
        g, m, w = p["gdp"], p["moe"], p["residual"]["wide_residual"]
        return cls(
            dim=p["dim"],
            n_heads=p["n_heads"],
            head_dim=p["head_dim"],
            eps=p["norm_eps"],
            clamp=p["squared_relu_tanh_clamp_scale"],
            residuals=w["num_residuals"],
            max_forget=w["retention"]["max_forget"],
            gdp_heads=g["n_qk_heads"],
            gdp_k=g["qk_head_dim"],
            gdp_v=g["v_head_dim"],
            householder=g["num_householder"],
            decay_floor=(g.get("decay") or {}).get("lower_bound"),
            max_len=p["dsa"]["topk"],
            experts=m["num_experts"],
            top_k=m["num_experts_per_tok"],
            routed_scale=m["routed_scale"],
            bias_space=m.get("router_bias_space", "logit"),
            latent=m["expert_latent_dim"],
            hidden=m["expert_hidden_dim"],
            blocks=tuple(parse_blocks(p)),
        )


def dequant_mxfp4(raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4: two E2M1 values per byte (even column in the low nibble), one E8M0 exponent per 32 columns -> BF16."""
    lut = torch.tensor(_E2M1, device=raw.device)
    val = torch.stack((lut[(raw & 15).int()], lut[(raw >> 4).int()]), -1).reshape(*raw.shape[:-1], -1, 32)
    exp = torch.where(
        scale == 0, torch.tensor(2.0**-127, device=raw.device), (scale.to(torch.int32) << 23).view(torch.float32)
    )
    return (val * exp.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()).to(weight.dtype)


def activation(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """Squared ReLU of the tanh-clamped input."""
    return F.relu((clamp * torch.tanh(x.float() / clamp)).to(x.dtype)).square()


def read_residual(streams: torch.Tensor, logit: torch.Tensor, norm: torch.Tensor, eps: float) -> torch.Tensor:
    gate = torch.sigmoid(logit.float()).to(streams.dtype).float()
    return rms_norm((streams.float() * gate.view(-1, 1)).sum(-2).to(norm.dtype), norm, eps)


def write_residual(streams: torch.Tensor, update: torch.Tensor, t: dict, name: str, max_forget: float) -> torch.Tensor:
    write = 2.0 * torch.sigmoid(t[f"{name}.writer.write_logit"].float()).view(-1, 1)
    keep = 1.0 - max_forget * torch.sigmoid(-t[f"{name}.writer.discount.retention_logit"].float()).view(-1, 1)
    return (streams.float() * keep + update.float().unsqueeze(-2) * write).to(streams.dtype)


def gated_delta_product(x: torch.Tensor, t: dict, c: Config) -> torch.Tensor:
    """Gated DeltaProduct over [B, T, D]: per token one decay, then `householder` delta-rule updates of an FP32 state."""
    b, n, _ = x.shape
    h, u = c.gdp_heads, c.householder

    def proj(name: str) -> torch.Tensor:
        return F.linear(x, t[f"attention.{name}.weight"])

    def conv(name: str) -> torch.Tensor:
        w = t[f"attention.{name}_conv1d.weight"]
        y = proj(f"w{name}").transpose(1, 2)
        return F.silu(F.conv1d(F.pad(y, (w.shape[1] - 1, 0)), w.unsqueeze(1), groups=w.shape[0]).transpose(1, 2))

    def unit(y: torch.Tensor) -> torch.Tensor:
        y = y.float()
        return y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)

    q = unit(conv("q").view(b, n, h, c.gdp_k)) * c.gdp_k**-0.5
    k = unit(conv("k").view(b, n, h, u, c.gdp_k))
    v = conv("v").view(b, n, h, u, c.gdp_v)
    decay = -torch.exp(t["attention.decay.A_log"].float()) * F.softplus(
        proj("w_decay").float() + t["attention.decay.dt_bias"].float()
    )
    if c.decay_floor is not None:
        decay = decay.clamp_min(c.decay_floor)
    decay, beta = decay.exp(), torch.sigmoid(proj("w_beta").float()).view(b, n, h, u)
    state = torch.zeros((b, h, c.gdp_v, c.gdp_k), device=x.device)
    out = torch.empty((b, n, h, c.gdp_v), device=x.device)
    for i in range(n):
        state.mul_(decay[:, i, :, None, None])
        for j in range(u):
            kj = k[:, i, :, j]
            err = (v[:, i, :, j].float() - (state @ kj.unsqueeze(-1)).squeeze(-1)) * beta[:, i, :, j, None]
            state.addcmul_(err.unsqueeze(-1), kj.unsqueeze(-2))
        out[:, i] = (state @ q[:, i].unsqueeze(-1)).squeeze(-1)
    y = out.to(v.dtype).reshape(b, n, h * c.gdp_v)
    y = (y.float() * F.silu(proj("wo_gate").float())).view(b, n, h, c.gdp_v)
    y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + c.eps)).flatten(-2) * t["attention.o_norm.weight"].float()
    return F.linear(y.to(x.dtype), t["attention.wo.weight"])


def multi_query_attention(x: torch.Tensor, t: dict, c: Config) -> torch.Tensor:
    b, n, _ = x.shape
    if n > c.max_len:
        raise ValueError(f"sequences longer than {c.max_len} tokens need the sparse-attention indexer")
    q = F.linear(x, t["attention.wq.weight"]).view(b, n, c.n_heads, c.head_dim).transpose(1, 2)
    k, v = (
        F.linear(x, t[f"attention.{w}.weight"]).view(b, n, 1, c.head_dim).transpose(1, 2).expand_as(q)
        for w in ("wk", "wv")
    )
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=c.head_dim**-0.5)
    return F.linear(y.transpose(1, 2).reshape(b, n, -1), t["attention.wo.weight"])


def route(x: torch.Tensor, t: dict, c: Config) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Latent expert inputs [N, L], expert ids [N, k] and FP32 weights [N, k] for normed inputs [N, D]."""
    logits, bias = F.linear(x.float(), t["gate.weight"].float()), t["router_biases"].float()
    score = torch.sigmoid(logits)
    ids = torch.topk((logits if c.bias_space == "logit" else score) + bias, c.top_k, dim=-1).indices
    w = score.gather(-1, ids)
    return F.linear(x, t["routed_expert_down_proj.weight"]), ids, w / w.sum(-1, keepdim=True) * c.routed_scale


def shortcut_input(streams: torch.Tensor, t: dict, c: Config) -> torch.Tensor:
    x = read_residual(streams, t["shortcut_moe_reader.read_logit"], t["shortcut_moe_pre_norm.weight"], c.eps)
    return x.reshape(-1, c.dim)


def forward_block(streams: torch.Tensor, block: dict, t: dict, c: Config, experts=None) -> torch.Tensor:
    """One decoder block over residual streams [B, T, S, D]. `experts` is (w1 [E, I, L], w2 [E, L, I]) for MoE blocks."""
    x = read_residual(streams, t["attention_connection.reader.read_logit"], t["attention_norm.weight"], c.eps)
    moe_in = shortcut_input(streams, t, c) if block["ffn_type"] == "moe" else None
    mixer = gated_delta_product if block["mixer_type"] == "gdp" else multi_query_attention
    streams = write_residual(streams, mixer(x, t, c), t, "attention_connection", c.max_forget)
    if block["ffn_type"] == "none":
        return streams
    x = read_residual(streams, t["ffn_connection.reader.read_logit"], t["ffn_norm.weight"], c.eps)
    name = "ffn.ffn" if block["ffn_type"] == "dense" else "shared_experts"
    y = F.linear(activation(F.linear(x, t[f"{name}.w1.weight"]), c.clamp), t[f"{name}.w2.weight"])
    if moe_in is not None:
        z, ids, w = route(moe_in, t, c)
        flat, order = ids.flatten().sort(stable=True)
        tok, w = order // c.top_k, w.flatten()[order]
        latent = torch.zeros(z.shape, device=z.device)
        ends = torch.bincount(flat, minlength=c.experts).cumsum(0).tolist()
        for e, (a, b) in enumerate(zip([0, *ends], ends)):
            if a < b:
                h = activation(F.linear(z[tok[a:b]], experts[0][e]), c.clamp)
                latent.index_add_(0, tok[a:b], F.linear(h, experts[1][e]).float() * w[a:b, None])
        latent = rms_norm(latent.to(torch.bfloat16), t["routed_expert_norm.weight"], c.eps)
        y = F.linear(latent, t["routed_expert_up_proj.weight"]).view_as(x) + y
    return write_residual(streams, y, t, "ffn_connection", c.max_forget)


def embed(tokens: torch.Tensor, table: torch.Tensor, c: Config) -> torch.Tensor:
    return F.embedding(tokens, table).unsqueeze(-2).repeat(1, 1, c.residuals, 1)


def logits(streams: torch.Tensor, head: dict, c: Config) -> torch.Tensor:
    x = read_residual(streams, head[HEAD_KEYS[0]], head[HEAD_KEYS[1]], c.eps)
    return F.linear(x.float(), head[HEAD_KEYS[2]].float())


def load_block(w: Weights, block: dict, c: Config) -> tuple[dict, dict]:
    """Host tensors of one block: named weights, and for MoE blocks the packed MXFP4 experts stacked over E."""
    pre = {f"layers.{block['mixer_idx']}."} | (
        {f"layers.{block['ffn_idx']}."} if block["ffn_type"] == "dense" else set()
    )
    t, packed = {}, {}
    for key, val in w.tensors([k for k in w.map if k.startswith(tuple(pre))]).items():
        name = key.split(".", 2)[2]
        if name.startswith("experts."):
            _, e, proj, kind = name.split(".")
            slot = (proj, "raw" if kind == "weight" else "scale")
            if slot not in packed:
                packed[slot] = torch.empty((c.experts, *val.shape), dtype=val.dtype)
            packed[slot][int(e)] = val
        else:
            t[name] = val
    return t, packed
