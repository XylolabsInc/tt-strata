# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Independent CPU readers and small FP32 forward checks; never imported by device decode."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from tt_strata.generic.codecs import (
    _unface,
    _unpack_tile,
    bf16_float,
    decode_matrix,
    encode_matrix,
    fwht128,
)
from tt_strata.wave2.bh_store import BankImage, bank_columns, core_slices, gu_columns


def read_bank(image, part, rank, bank, offset, count):
    m = image.meta
    width, rows = m[part + "_wrow"], m[part + "_r"]
    data = bytearray()
    with image.bin.open("rb") as file:
        while count:
            row, col = divmod(offset, width)
            n = min(count, width - col)
            file.seek(
                m["tensors"][part]["off"]
                + rank * rows * 8 * width
                + row * 8 * width
                + bank * width
                + col
            )
            chunk = file.read(n)
            if len(chunk) != n:
                raise EOFError(image.bin)
            data.extend(chunk)
            offset, count = offset + n, count - n
    return bytes(data)


def unpack_codes(low, high, k, n, bits):
    kt, nt = k // 32, n // 32
    f = np.zeros((kt, nt, 1024), np.uint8)
    full, rem = divmod(kt, 16)
    words = np.frombuffer(low, "<u4")
    for tile in range(kt):
        for col in range(nt):
            if tile < full * 16:
                start = ((tile // 16) * nt + col) * 1024
                shift = 2 * (tile % 16)
            else:
                per = 16 // rem
                start = (full * nt + col // per) * 1024
                shift = 2 * ((col % per) * rem + tile % 16)
            f[tile, col] = (words[start : start + 1024] >> shift) & 3
    if bits == 3:
        words = np.frombuffer(high, "<u4")
        for tile in range(kt):
            for col in range(nt):
                if tile < kt // 32 * 32:
                    start = ((tile // 32) * nt + col) * 1024
                    shift = tile % 32
                elif tile < full * 16:
                    start = ((kt // 32) * nt + col // 2) * 1024
                    shift = col % 2 * 16 + tile % 16
                else:
                    per = 32 // rem
                    start = (
                        (kt // 32) * nt + (-(-nt // 2) if full % 2 else 0) + col // per
                    ) * 1024
                    shift = col % per * rem + tile % 16
                f[tile, col] |= (
                    ((words[start : start + 1024] >> shift) & 1) << 2
                ).astype(np.uint8)
    return _unface(f.reshape(kt, nt, 64, 16))


def unpack_scales(raw, n, groups):
    result = np.zeros((n, groups), "<u2")
    offset = 0
    nt = n // 32
    for start in range(0, groups, 32):
        r = min(32, groups - start)
        block = np.frombuffer(raw, "<u2", count=n * r, offset=offset).reshape(
            nt, r * 32
        )
        offset += n * r * 2
        p = 0
        for a, b, col in (
            (0, min(16, r), 0),
            (0, min(16, r), 16),
            (16, r, 0),
            (16, r, 16),
        ):
            if a >= b:
                continue
            size = (b - a) * 16
            data = block[:, p : p + size].reshape(nt, b - a, 16)
            result.reshape(nt, 32, groups)[:, col : col + 16, start + a : start + b] = (
                data.transpose(0, 2, 1)
            )
            p += size
    return bf16_float(result)


def image_projection(image, expert, projection, *, rotated=False):
    """Decode the final bank bytes, independently of the generic rank decoder."""
    part = "dn" if projection == "down" else "gu"
    inp, out = (image.i, image.h) if part == "dn" else (image.h, image.i)
    result = np.zeros((inp, out), np.float32)
    codec, rank = image.codecs[expert], expert % 4
    for bank in range(8):
        seg = image.segments[part, expert, bank]
        native_dn = part == "dn" or image.relu2
        if native_dn:
            start, nt = bank_columns(out)[bank]
            stride = 1
        else:
            start, nt = gu_columns(image.i, expert, bank)
            stride = 2
        n = nt * 32 * stride
        if not n:
            continue
        low = read_bank(image, part, rank, bank, seg.weight, seg.lengths[0])
        if codec == "bfp4_r":
            if native_dn:
                tiles = np.zeros((inp // 32, nt, 576), np.uint8)
                pos = 0
                for b, col, count in core_slices(out, image.cpb):
                    if b != bank:
                        continue
                    size = inp // 32 * count * 576
                    tiles[:, col - start : col - start + count] = np.frombuffer(
                        low, np.uint8, count=size, offset=pos
                    ).reshape(inp // 32, count, 576)
                    pos += size
                values = _unpack_tile(tiles.tobytes(), (inp, n), 4)
            else:
                values = np.zeros((inp, n), np.float32)
                q, r = divmod(nt, image.ps)
                pos = 0
                for ps in range(image.ps):
                    count = q + (ps < r)
                    col = ps * q + min(ps, r)
                    size = inp // 32 * count * 2 * 576
                    if count:
                        values[:, col * 64 : (col + count) * 64] = _unpack_tile(
                            low[pos : pos + size], (inp, count * 64), 4
                        )
                    pos += size
        else:
            bits = 2 if codec == "s2_k" else 3
            high = read_bank(image, part, rank, bank, seg.high, seg.lengths[2])
            q = unpack_codes(low, high, inp, n, bits)
            sc = unpack_scales(
                read_bank(image, part, rank, bank, seg.scale, seg.lengths[1]),
                n,
                inp // 64,
            )
            values = (2 * q.astype(np.float32) - ((1 << bits) - 1)) * sc.T.repeat(
                64, axis=0
            )
        if not native_dn:
            slot = 0 if projection == "gate" else 1
            values = values.reshape(inp, nt, 2, 32)[:, :, slot].reshape(inp, nt * 32)
        result[:, start * 32 : (start + nt) * 32] = values
    return result.T if rotated else fwht128(result.T)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rms(x, weight, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def route(x, weight, bias, spec):
    logits = x @ weight.T
    scores = sigmoid(logits) if spec.router == "sigmoid" else softmax(logits)
    ids = np.argsort(-(scores + bias), axis=-1, kind="stable")[:, : spec.top_k]
    values = np.take_along_axis(scores, ids, axis=-1)
    if spec.normalize_topk:
        values = values / (values.sum(axis=-1, keepdims=True) + np.float32(1e-20))
    return ids, values * spec.routed_scale


def pcc(x, y):
    return float(np.corrcoef(np.asarray(x).ravel(), np.asarray(y).ravel())[0, 1])


class SyntheticLayer:
    """A small residual block retaining each family's routing and mixer equations.

    Gaussian matrices have standard deviation 0.5/sqrt(fan-in). Tests measure
    both the residual output and the routed branch; random weights are off-grid.
    """

    def __init__(self, spec, *, seed=1701):
        rng = np.random.default_rng(seed)
        layer = next((layer for layer in spec.layers if layer.moe), spec.layers[0])
        kind = (
            "gdn"
            if spec.family == "qwen3_5_moe"
            else "mamba"
            if spec.family == "nemotron_h"
            else layer.kind
        )
        self.spec = replace(
            spec,
            hidden=128,
            latent=128,
            expert_hidden=256,
            experts=32,
            top_k=min(spec.top_k, 32),
            shared=128 if spec.shared else 0,
        )
        self.layer = replace(
            layer,
            kind=kind,
            q_heads=8,
            kv_heads=2,
            head_dim=32,
            rotary_dim=16
            if 0 < layer.rotary_dim < layer.head_dim
            else 32
            if layer.rotary_dim
            else 0,
            window=3 if layer.window else 0,
        )
        self.x = rng.normal(size=(7, 128)).astype(np.float32)
        self.w = {}

        def matrix(name, out, inp, scale=0.5):
            self.w[name] = rng.normal(0, scale / np.sqrt(inp), (out, inp)).astype(
                np.float32
            )

        for p, out, inp in (
            ("q", 256, 128),
            ("k", 64, 128),
            ("v", 64, 128),
            ("o", 128, 256),
        ):
            matrix(p, out, inp)
        self.biases = {
            p: rng.normal(0, 0.03, self.w[p].shape[0]).astype(np.float32)
            if spec.attention_bias
            else np.zeros(self.w[p].shape[0], np.float32)
            for p in "qkv"
        }
        matrix("router", 32, 128, 0.1)
        self.router_bias = (
            rng.normal(0, 0.01, 32).astype(np.float32)
            if spec.router_bias
            else np.zeros(32, np.float32)
        )
        for e in range(32):
            if spec.activation != "relu2":
                matrix(f"{e}:gate", 256, 128)
            matrix(f"{e}:up", 256, 128)
            matrix(f"{e}:down", 128, 256)
        if spec.shared:
            for p, out, inp in (
                ("sg", 128, 128),
                ("su", 128, 128),
                ("sd", 128, 128),
                ("shared_gate", 1, 128),
            ):
                matrix(p, out, inp)
        matrix("latent_in", 128, 128)
        matrix("latent_out", 128, 128)
        matrix("gdn_qkv", 384, 128)
        matrix("gdn_ab", 8, 128)
        matrix("gdn_z", 128, 128)
        matrix("recurrent_out", 128, 128)
        self.conv = rng.normal(0, 0.2, (384, 4)).astype(np.float32)

    def _mix(self, x, w):
        s, layer = self.spec, self.layer
        if layer.kind in {"gdn", "mamba"}:
            raw = x @ w["gdn_qkv"].T
            history = np.zeros((3, 384), np.float32)
            conv = []
            for row in raw:
                window = np.concatenate((history, row[None]))
                v = np.sum(window * self.conv.T, axis=0)
                conv.append(v * sigmoid(v))
                history = window[1:]
            q, k, v = np.split(np.asarray(conv).reshape(-1, 3, 4, 32), 3, axis=1)
            q, k, v = q[:, 0], k[:, 0], v[:, 0]
            gates = x @ w["gdn_ab"].T
            state = np.zeros((4, 32, 32), np.float32)
            outputs = []
            for t in range(len(x)):
                if layer.kind == "gdn":
                    qt = (
                        q[t]
                        / np.sqrt((q[t] ** 2).sum(-1, keepdims=True) + 1e-6)
                        / np.sqrt(32)
                    )
                    kt = k[t] / np.sqrt((k[t] ** 2).sum(-1, keepdims=True) + 1e-6)
                    state *= np.exp(-np.logaddexp(0, gates[t, :4]))[:, None, None]
                    delta = (v[t] - np.einsum("hkv,hk->hv", state, kt)) * sigmoid(
                        gates[t, 4:]
                    )[:, None]
                    state += kt[:, :, None] * delta[:, None, :]
                    out = np.einsum("hkv,hk->hv", state, qt)
                    gate = x[t] @ w["gdn_z"].T
                    out = (
                        rms(out, np.ones(32), s.eps).reshape(128) * gate * sigmoid(gate)
                    )
                else:
                    dt = np.logaddexp(0, gates[t, :4])
                    state *= np.exp(-dt)[:, None, None]
                    state += dt[:, None, None] * k[t, :, :, None] * v[t, :, None, :]
                    out = np.einsum("hkv,hk->hv", state, q[t]) + v[t]
                    gate = (x[t] @ w["gdn_z"].T).reshape(4, 32)
                    out = rms(out * gate * sigmoid(gate), np.ones(32), s.eps).reshape(
                        128
                    )
                outputs.append(out)
            return np.asarray(outputs) @ w["recurrent_out"].T
        q = (x @ w["q"].T + self.biases["q"]).reshape(-1, 8, 32)
        k = (x @ w["k"].T + self.biases["k"]).reshape(-1, 2, 32)
        v = (x @ w["v"].T + self.biases["v"]).reshape(-1, 2, 32)
        if layer.qk_norm:
            q, k = [rms(z, np.ones(32), s.eps) for z in (q, k)]
        r = layer.rotary_dim
        if r:
            inv = layer.theta ** (-np.arange(0, r, 2, dtype=np.float32) / r)
            angle = np.arange(len(x))[:, None] * inv
            phases = (
                np.repeat(angle, 2, axis=-1)
                if layer.rope_interleaved
                else np.concatenate((angle, angle), -1)
            )
            co, si = np.cos(phases)[:, None], np.sin(phases)[:, None]
            for z in (q, k):
                rot = z[..., :r].copy()
                if layer.rope_interleaved:
                    pairs = rot.reshape(*rot.shape[:-1], r // 2, 2)
                    twist = np.stack((-pairs[..., 1], pairs[..., 0]), axis=-1).reshape(
                        rot.shape
                    )
                else:
                    twist = np.concatenate(
                        (-rot[..., r // 2 :], rot[..., : r // 2]), -1
                    )
                z[..., :r] = rot * co + twist * si
        logits = np.einsum("thd,shd->hts", q, np.repeat(k, 4, axis=1)) / np.sqrt(32)
        delta = np.arange(len(x))[:, None] - np.arange(len(x))[None]
        mask = (delta >= 0) & ((delta < layer.window) if layer.window else True)
        a = np.einsum(
            "hts,shd->thd",
            softmax(np.where(mask, logits, -np.inf)),
            np.repeat(v, 4, axis=1),
        )
        return a.reshape(-1, 256) @ w["o"].T

    def forward(self, expert_weights=None, *, dense_quant=False):
        s = self.spec
        w = self.w.copy()
        if dense_quant:
            for name, value in w.items():
                if ":" not in name and name != "router":
                    encoded = encode_matrix(value, "bfp8")
                    w[name] = decode_matrix(encoded.data, value.shape, "bfp8")
        x = self.x + self._mix(rms(self.x, np.ones(128), s.eps), w)
        norm = rms(x, np.ones(128), s.eps)
        ids, weights = route(norm, w["router"], self.router_bias, s)
        routed_x = norm @ w["latent_in"].T if s.activation == "relu2" else norm
        partials = np.zeros((4, len(x), 128), np.float32)
        for e in range(32):
            rows, slots = np.where(ids == e)
            if not len(rows):
                continue

            def ew(p, e=e):
                return (
                    expert_weights[e, p]
                    if expert_weights is not None
                    else w[f"{e}:{p}"]
                )

            up = routed_x[rows] @ ew("up").T
            if s.activation == "relu2":
                act = np.maximum(up, 0) ** 2
            else:
                gate = routed_x[rows] @ ew("gate").T
                act = gate * sigmoid(gate) * up
            partials[e % 4, rows] += (act @ ew("down").T) * weights[rows, slots, None]
        branch = partials.sum(axis=0)
        if s.activation == "relu2":
            branch = branch @ w["latent_out"].T
        if s.shared:
            up = norm @ w["su"].T
            if s.activation == "relu2":
                shared = np.maximum(up, 0) ** 2 @ w["sd"].T
            else:
                gate = norm @ w["sg"].T
                shared = (gate * sigmoid(gate) * up) @ w["sd"].T
            if s.shared_gate:
                shared *= sigmoid(norm @ w["shared_gate"].T)
            branch += shared
        return x + branch, branch, ids

    def packed_forward(self, directory, mode):
        codecs = (
            ["bfp4_r"] * 32
            if mode == "bfp4_r"
            else [
                "s2_k" if e % 8 == 0 else "bfp4_r" if e == 1 else "s3_k"
                for e in range(32)
            ]
        )
        image = BankImage(
            Path(directory) / ("layer.mckp" if mode == "mckp" else "layer.bfp4.bin"),
            128,
            256,
            32,
            codecs,
            relu2=self.spec.activation == "relu2",
        )
        image.create()
        projections = (
            ("up", "down")
            if self.spec.activation == "relu2"
            else ("gate", "up", "down")
        )
        for e in range(32):
            for p in projections:
                image.write_projection(e, p, self.w[f"{e}:{p}"])
        weights = {
            (e, p): image_projection(image, e, p)
            for e in range(32)
            for p in projections
        }
        return self.forward(weights, dense_quant=True), image
