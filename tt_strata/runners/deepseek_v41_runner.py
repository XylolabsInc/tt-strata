#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% on-NPU Blackhole 4-chip `P300x2` `tt-strata` runner for `deepseek-ai/DeepSeek-V4.1-Flash-1214`
(763B, 40L, H=5120, I=2304, E=384 top-6 + 1 shared expert, 4-stream pipelined Sinkhorn-20 mHC,
4-layer shared compressed KV + DSA Indexer, host-mmap 203 GB Engram -> on-NPU gated fusion).

ZERO host compute: embedding, pipelined 4-stream Sinkhorn-20 mHC, on-NPU Engram `wkv` + signed-sqrt
gated residual fusion (only 6 KiB/tok n-gram table rows read from host-mmap safetensors),
shared-KV single-KV-head attention (16Q/chip TP4, D=512, trailing-64 interleaved RoPE + inverse
output RoPE, exact `attn_sink` softmax, sliding_window=128 + 4 shared compressed KV pools
[L2, L8, L14, L20] + 8 on-NPU DSA Indexers, 8-group `wo_a` + `wo_b`), `sqrtsoftplus` `noaux_tc`
top-6 router, `CODEC_S15_5TRIT` (`G=128`, 208 B/tile, 1.75 bpw) EP4 MoE (96 experts/chip,
`27.69 GiB/chip` experts, `~29.6 GiB/chip` total <= 31.8 GiB/chip), TP4 `BlackholeSwiGLUClamped`
shared expert, final pipelined collapse + RMSNorm, and TP4 `lm_head_fast_top1` argmax ALL run
on Blackhole silicon.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property
from http.server import BaseHTTPRequestHandler
import json
import math
import mmap
import os
from pathlib import Path
import struct
import threading
import time

import numpy as np
import torch

from tt_strata.kernels.upload_check import checks_uploads
from ..format.tensix_format import check_s15_5trit_layout
from ..kernels import ccl
from ..kernels._source import path_in_use
from ..kernels.host_memory import WeightsFile
from ..kernels.q8_embedding import PackedEmbedding, packed_embedding_pair, read_embedding, unpack_embedding
from ..kernels.q8_embedding import unpack_q8_g32 as _unpack_q8_g32
from . import paths as _paths, server_stop
from .chat_requests import (
    REQUEST_ERRORS, completion_budget, read_request, request_effort, request_max_tokens,
    request_messages, request_thinking, template_ids, template_options, validate_tools,
)
from .compressed_decode import (
    CompressedDecode, CompressedTail, DecodeTraceError, free_head, head_output, pool_group, prepare_tables,
    read_head, read_window, rope_rows, warmed_model, window_pages, write_row,
)
from .deepseek_v41_assets import published_chat_template
from .openai_chat import NativeChatReply
from .prompt_pieces import (
    configured_prompt_piece, groups_capacity, groups_mask, groups_starts, one_row, pages_from, prompt_pieces,
    warm_up_steps, window_mask, window_span,
)

_paths.ensure_kernels_on_path()

PIECES = (32, 128, 512)
BF16_PIECES = (32, 128, 256)


def _check_prompt_piece() -> int:
    piece = configured_prompt_piece()
    if piece > PIECES[-1]:
        raise ValueError(
            f"DeepSeek-V4.1-Flash stays at {PIECES[-1]}-token prompt pieces (STRATA_PROMPT_PIECE={piece}): "
            "_sink_attn_npu materializes two [1, 16, T, 128 + T + c_pad] score tensors "
            "(281-419 MiB peak at 1,024; 692-966 MiB at 2,048), exceeding safe DRAM margin "
            "(~148 MiB Q8-embedding savings already separated 512 from BF16_PIECES=256). "
            "Set STRATA_PROMPT_PIECE=512."
        )
    return piece

TILE = 32


def _ds_fast_dense() -> bool:
    return os.environ.get("STRATA_DS_FAST_DENSE", "0") == "1"


def _ds_fast_router() -> bool:
    return os.environ.get("STRATA_DS_FAST_ROUTER", "0") == "1"


def _ds_packed_ccl() -> bool:
    return os.environ.get("STRATA_DS_PACKED_CCL", "0") == "1"


ANS7 = [
    ("capital_france", "What is the capital of France? Answer with the city name only.", ("paris",)),
    ("mul_17_23", "What is 17 * 23? Answer with the integer only.", ("391",)),
    ("element_au", "What chemical element has the symbol Au? Answer with the element name only.", ("gold",)),
    ("planet_red", "Which planet is known as the Red Planet? Answer with the planet name only.", ("mars",)),
    ("korean_hello", "Translate 'thank you' into polite Korean (one word/phrase).", ("감사합니다", "고맙습니다")),
    ("python_sq", "Write a one-line Python expression for the sum of squares from 1 to 10 (no explanation).", ("sum(", "range(", "385")),
    ("bool_logic", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer Yes or No.", ("yes",)),
]


def _encode_chat(
    tok, msgs: list[dict], *, enable_thinking: bool = False, reasoning_effort=None, tools: list[dict] | None = None,
) -> list[int]:
    # The maker's template sorts on IDs again and can move results without IDs.
    return template_ids(
        tok, msgs, tools=tools, omit_mixed_result_ids=True,
        enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
    )


def _load_chat_tokenizer(store: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(store), trust_remote_code=False, local_files_only=True)
    if not tokenizer.chat_template:
        tokenizer.chat_template = published_chat_template().decode("utf-8")
    _encode_chat(tokenizer, [{"role": "user", "content": "Hi"}])
    return tokenizer


def _to_dev_rep(dev, t: torch.Tensor, chips: int, *, dtype=None, layout=None, mc=None):
    import ttnn
    from . import bh_tp4_ops as tp4

    dt = dtype or ttnn.bfloat16
    lo = layout or ttnn.TILE_LAYOUT
    m = mc or ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(t, dtype=dt, layout=lo, device=dev, memory_config=m, **tp4.rep_kw(dev, chips))


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while not _is_prime(cand) or cand in seen:
        cand += 1
    return cand


def _build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Exact replica of upstream `inference/engram.py:build_compressed_token_map`."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


class HostMmapEngramProvider:
    """Zero-copy host mmap n-gram hash table reader directly over official upstream
    `model-00047-of-00048.safetensors` (L1) and `model-00048-of-00048.safetensors` (L14).
    Performs ONLY integer n-gram hashing + 24-row (6 KiB/tok) table lookup on host;
    all `wkv`, `q*k`, RMS, signed-sqrt gate, and residual math run 100% on Blackhole NPU."""

    def __init__(self, tc: dict, tokenizer, engram_dir: str | Path, max_seq: int = 4096):
        self.layer_ids = tuple(int(x) for x in tc.get("engram_layer_ids", []))
        self.max_ngram = int(tc.get("engram_max_ngram_size", 4))
        self.n_heads = int(tc.get("engram_n_heads", 8))
        self.head_dim = int(tc.get("engram_head_dim", 256))
        self.n_hash_cols = (self.max_ngram - 1) * self.n_heads  # 24
        self.engram_dir = Path(engram_dir)

        token_map, vocab_size = _build_compressed_token_map(tokenizer)
        expected_v = int(tc.get("engram_compressed_vocab_size", vocab_size))
        assert vocab_size == expected_v, f"Engram compressed vocab mismatch: {vocab_size} != {expected_v}"
        pad_tok = int(tc.get("engram_pad_token_id", tc.get("engram_pad_id", 2)))
        self.pad_id = token_map[pad_tok]
        self.token_map = np.asarray(token_map, dtype=np.int64)

        seen: set[int] = set()
        primes = []
        engram_vocab_size = int(tc["engram_vocab_size"])
        for _ in self.layer_ids:
            per_ng = []
            for _ in range(self.max_ngram - 1):
                sizes, cur = [], engram_vocab_size - 1
                for _ in range(self.n_heads):
                    cur = _find_next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ng.append(sizes)
            primes.append(per_ng)
        self.primes = np.asarray(primes, dtype=np.int64)  # [n_layers, max_ngram-1, n_heads]
        flat = [[p for per_ng in ly for p in per_ng] for ly in primes]
        self.offsets = np.asarray([np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64)

        max_long = np.iinfo(np.int64).max
        mult_bound = max(1, (max_long // vocab_size) // 2)
        mults = []
        for lid in self.layer_ids:
            gen = np.random.default_rng(10007 * lid)
            vals = gen.integers(low=0, high=mult_bound, size=(self.max_ngram,), dtype=np.int64)
            mults.append(vals * 2 + 1)
        self.multipliers = np.stack(mults, axis=0)  # [n_layers, max_ngram]
        self.cache = np.zeros((max_seq,), dtype=np.int64)

        # Open zero-copy mmaps directly on upstream safetensors shards
        shard_map = {1: "model-00047-of-00048.safetensors", 14: "model-00048-of-00048.safetensors"}
        self._mmaps: dict[int, tuple] = {}
        for lid in self.layer_ids:
            sh = self.engram_dir / shard_map[lid]
            if not sh.is_file():
                raise FileNotFoundError(f"Missing Engram shard {sh}")
            f = open(sh, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            base = 8 + hlen
            wk = f"layers.{lid}.engram.embed.weight"
            sk = f"layers.{lid}.engram.embed.scale"
            w0, w1 = hdr[wk]["data_offsets"]
            s0, s1 = hdr[sk]["data_offsets"]
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[lid] = (f, mm, base + w0, base + s0, self.head_dim, self.head_dim // 32)
        # Precompute 256-entry FP8 E4M3 & UE8M0 lookup tables for instant scalar lookup
        fp8_u8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        self._fp8_lut = np.nan_to_num(fp8_u8, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        ue8_i = np.arange(256, dtype=np.int32)
        ue8_f = (ue8_i << 23).view(np.float32)
        ue8_f[0] = np.float32(2.0 ** -127)
        self._ue8_lut = ue8_f

    def compute_hashes(self, token_ids: list[int], start_pos: int) -> np.ndarray:
        """Returns `[L, n_engram_layers, n_hash_cols]` int64 hash indices."""
        L = len(token_ids)
        comp = self.token_map[np.asarray(token_ids, dtype=np.int64)]
        self.cache[start_pos : start_pos + L] = comp
        pos = np.arange(start_pos, start_pos + L, dtype=np.int64)
        toks = np.empty((L, self.max_ngram), dtype=np.int64)
        for sh in range(self.max_ngram):
            src_pos = np.maximum(pos - sh, 0)
            vals = self.cache[src_pos]
            toks[:, sh] = np.where(pos < sh, self.pad_id, vals)
        # [L, n_layers, max_ngram]
        prod = toks[:, None, :] * self.multipliers[None, :, :]
        rolling = prod[:, :, 0]
        parts = []
        for i in range(1, self.max_ngram):
            rolling = np.bitwise_xor(rolling, prod[:, :, i])
            parts.append(rolling[:, :, None] % self.primes[None, :, i - 1, :])
        return np.concatenate(parts, axis=-1) + self.offsets[None, :, :]

    def lookup_rows_bf16(self, lid: int, h_ids_2d: np.ndarray, t_pad: int) -> torch.Tensor:
        """`h_ids_2d`: `[L, 24]` int64 -> `[1, 1, t_pad, 6144]` BF16."""
        _, mm, w_base, s_base, dim, sc_cols = self._mmaps[lid]
        L, n_cols = h_ids_2d.shape
        out = np.zeros((t_pad, n_cols * dim), dtype=np.float32)
        fp8_lut = self._fp8_lut
        ue8_lut = self._ue8_lut
        for ti in range(L):
            row_out = out[ti].reshape(n_cols, sc_cols, 32)
            for ci in range(n_cols):
                rid = int(h_ids_2d[ti, ci])
                w_off = w_base + rid * dim
                s_off = s_base + rid * sc_cols
                w_u8 = np.frombuffer(mm, dtype=np.uint8, count=dim, offset=w_off)
                s_u8 = np.frombuffer(mm, dtype=np.uint8, count=sc_cols, offset=s_off)
                row_out[ci] = fp8_lut[w_u8].reshape(sc_cols, 32) * ue8_lut[s_u8][:, None]
        return torch.from_numpy(out).to(torch.bfloat16).reshape(1, 1, t_pad, n_cols * dim).contiguous()

    def close(self) -> None:
        for f, mm, *_ in self._mmaps.values():
            mm.close()
            f.close()
        self._mmaps.clear()


class DeepSeekV41Store:
    def __init__(self, store_dir: str | Path):
        self.root = Path(store_dir)
        cfg_all = json.loads((self.root / "config.json").read_text())
        self.cfg = cfg_all.get("text_config", cfg_all)
        self.codec = json.loads((self.root / "pack_meta.json").read_text())["codec"]  # the packer names it, not the runner
        self.dense_dir = self.root / "dense_q8"
        self._handles: dict[str, object] = {}
        for lid in range(int(self.cfg["num_hidden_layers"])):
            prefix = self.expert_prefix(lid)
            if Path(f"{prefix}.bh_ep4.bin").is_file():
                check_s15_5trit_layout(prefix)

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = WeightsFile(sp)
        return self._handles[sp]

    def _get_from_st(self, path: Path, key: str) -> torch.Tensor:
        h = self._open(path)
        ks = h.keys()
        if key in ks:
            return h.get_tensor(key)
        if (key + ".q8") in ks:
            return _unpack_q8_g32(h.get_tensor(key + ".q8"), h.get_tensor(key + ".q8_s"))
        raise KeyError(f"{key!r} not in {path}")

    def get_global(self, key: str) -> torch.Tensor:
        if key == "embed.weight":
            return unpack_embedding(self._embedding_data)
        return self._get_from_st(self.dense_dir / "global.safetensors", key)

    @cached_property
    def _embedding_data(self):
        h = self._open(self.dense_dir / "global.safetensors")
        return read_embedding(
            h, h.keys(), "embed.weight", (int(self.cfg["vocab_size"]), int(self.cfg["hidden_size"])), prefer_raw=True,
        )

    @cached_property
    def packed_embedding(self):
        return packed_embedding_pair(self._embedding_data)

    def get_layer(self, lid: int, key: str) -> torch.Tensor:
        return self._get_from_st(self.dense_dir / f"layer_{lid:02d}.safetensors", key)

    def expert_prefix(self, lid: int) -> Path:
        return self.root / "experts" / f"layer_{lid:02d}.mckp"


def _make_j64_dev(dev, chips: int, rdim: int = 64):
    j = torch.zeros((rdim, rdim), dtype=torch.bfloat16)
    for p in range(0, rdim, 2):
        j[p, p + 1] = 1.0
        j[p + 1, p] = -1.0
    return _to_dev_rep(dev, j.reshape(1, 1, rdim, rdim).contiguous(), chips)


def _precompute_freqs_cos_sin(
    dim: int, seqlen: int, original_seq_len: int, base: float, factor: float, beta_fast: float, beta_slow: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to `ref/model.py:precompute_freqs_cis` returning `(cos, sin)` `[seqlen, dim]` BF16."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)  # [seqlen, dim//2]
    cos_h = torch.cos(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
    sin_h = torch.sin(angles).repeat_interleave(2, dim=-1).to(torch.bfloat16).contiguous()
    return cos_h, sin_h


def _build_dsv41_rope_dev(dev, chips: int, tc: dict, max_seq: int) -> dict[str, tuple]:
    import ttnn

    rdim = int(tc["qk_rope_head_dim"])  # 64
    rs = tc.get("rope_scaling") or {}
    orig = int(rs.get("original_max_position_embeddings", 0))
    fac = float(rs.get("factor", 16.0))
    bf = float(rs.get("beta_fast", 32.0))
    bs = float(rs.get("beta_slow", 1.0))
    pad_seq = max_seq + TILE  # +1 spare tile so slice never aliases!

    out = {}
    for lt, (orig_l, theta) in (
        ("main", (0, float(tc.get("rope_theta", 10000.0)))),
        ("compress", (orig, float(tc.get("compress_rope_theta", 160000.0)))),
    ):
        cos_bf, sin_bf = _precompute_freqs_cos_sin(rdim, pad_seq, orig_l, theta, fac, bf, bs)
        out[lt] = (
            _to_dev_rep(dev, cos_bf.reshape(1, 1, pad_seq, rdim), chips, layout=ttnn.TILE_LAYOUT),
            _to_dev_rep(dev, sin_bf.reshape(1, 1, pad_seq, rdim), chips, layout=ttnn.TILE_LAYOUT),
            _to_dev_rep(dev, cos_bf, chips, layout=ttnn.ROW_MAJOR_LAYOUT),
            _to_dev_rep(dev, sin_bf, chips, layout=ttnn.ROW_MAJOR_LAYOUT),
        )
        if lt == "compress":
            for rate in (1, 2):
                n_g = max(TILE, ((max_seq // rate + TILE - 1) // TILE) * TILE) + TILE
                idx = (torch.arange(n_g) * rate).clamp_max(pad_seq - 1)
                out[f"compress_g{rate}"] = (
                    _to_dev_rep(dev, cos_bf[idx].reshape(1, 1, n_g, rdim).contiguous(), chips, layout=ttnn.TILE_LAYOUT),
                    _to_dev_rep(dev, sin_bf[idx].reshape(1, 1, n_g, rdim).contiguous(), chips, layout=ttnn.TILE_LAYOUT),
                )
    return out


def _apply_trailing_rope_npu(x, cos_d, sin_d, j64, *, inverse: bool = False):
    import ttnn

    sh = list(x.shape)
    d = sh[-1]
    r = int(cos_d.shape[-1])
    x_pass = ttnn.slice(x, [0, 0, 0, 0], [sh[0], sh[1], sh[2], d - r])
    x_rot = ttnn.slice(x, [0, 0, 0, d - r], [sh[0], sh[1], sh[2], d])
    xr_j = ttnn.matmul(x_rot, j64)
    p1 = ttnn.multiply(x_rot, cos_d); ttnn.deallocate(x_rot)
    p2 = ttnn.multiply(xr_j, sin_d); ttnn.deallocate(xr_j)
    xr_out = ttnn.subtract(p1, p2) if inverse else ttnn.add(p1, p2)
    ttnn.deallocate(p1); ttnn.deallocate(p2)
    out = ttnn.concat([x_pass, xr_out], dim=3)
    ttnn.deallocate(x_pass); ttnn.deallocate(xr_out)
    return out


class BlackholeEngram:
    """100% on-NPU Engram gated residual injection (`layers [1, 14]`), TP4-sharded `wkv` (`39 MB/chip`)."""

    def __init__(self, dev, chips: int, store: DeepSeekV41Store, lid: int, fmt: str = "bfp8"):
        from . import bh_tp4_ops as tp4

        self.dev = dev
        self.chips = chips
        self.lid = lid
        self.H = int(store.cfg["hidden_size"])
        self.hc = int(store.cfg["hc_mult"])
        self.eps = float(store.cfg["rms_norm_eps"])
        self.inv_sqrt_d = self.H ** -0.5
        self.fmt = fmt

        wkv = store.get_layer(lid, "engram.wkv.weight")  # [(hc+1)*H, 6144]
        parts = wkv.split([self.H] * (self.hc + 1), dim=0)
        self.w_k = [tp4.sharded_col_matrix(dev, parts[c].contiguous(), fmt, chips) for c in range(self.hc)]
        self.w_v = tp4.sharded_col_matrix(dev, parts[self.hc].contiguous(), fmt, chips)
        qk = (store.get_layer(lid, "engram.q_weight").float() * store.get_layer(lid, "engram.k_weight").float()).to(torch.bfloat16)
        self.qk_w = [_to_dev_rep(dev, qk[c].reshape(1, 1, 1, self.H).contiguous(), chips) for c in range(self.hc)]

    def _gather_dim3(self, t):
        import ttnn
        if self.chips <= 1:
            return t
        out = ccl.all_gather(t, dim=3)
        ttnn.deallocate(t)
        return out

    def _apply_one_stream(self, h_s, e_dev, val, c: int, fid: str):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        hifi = ops.compute_config("hifi4")
        key = self._gather_dim3(tp4.local_linear(e_dev, self.w_k[c], fid))
        h_f = ttnn.typecast(h_s, ttnn.float32)
        k_f = ttnn.typecast(key, ttnn.float32); ttnn.deallocate(key)
        hm = ttnn.multiply(ttnn.sum(ttnn.multiply(h_f, h_f), dim=3, keepdim=True, compute_kernel_config=hifi), 1.0 / self.H)
        km = ttnn.multiply(ttnn.sum(ttnn.multiply(k_f, k_f), dim=3, keepdim=True, compute_kernel_config=hifi), 1.0 / self.H)
        hm_e = ttnn.add(hm, self.eps); ttnn.deallocate(hm)
        km_e = ttnn.add(km, self.eps); ttnn.deallocate(km)
        rs_h = ttnn.rsqrt(hm_e, fast_and_approximate_mode=False); ttnn.deallocate(hm_e)
        rs_k = ttnn.rsqrt(km_e, fast_and_approximate_mode=False); ttnn.deallocate(km_e)
        rstd = ttnn.multiply(rs_h, rs_k); ttnn.deallocate(rs_h); ttnn.deallocate(rs_k)

        qw_f = ttnn.typecast(self.qk_w[c], ttnn.float32)
        hw = ttnn.multiply(h_f, qw_f); ttnn.deallocate(qw_f)
        hwk = ttnn.multiply(hw, k_f); ttnn.deallocate(hw); ttnn.deallocate(k_f)
        dot0 = ttnn.sum(hwk, dim=3, keepdim=True, compute_kernel_config=hifi); ttnn.deallocate(hwk)
        dot_r = ttnn.multiply(dot0, rstd); ttnn.deallocate(dot0); ttnn.deallocate(rstd)
        dot = ttnn.multiply(dot_r, self.inv_sqrt_d); ttnn.deallocate(dot_r)

        ab = ttnn.abs(dot)
        ad = ttnn.maximum(ab, 1e-6); ttnn.deallocate(ab)
        sq = ttnn.sqrt(ad); ttnn.deallocate(ad)
        sg = ttnn.sign(dot); ttnn.deallocate(dot)
        sgsq = ttnn.multiply(sg, sq); ttnn.deallocate(sg); ttnn.deallocate(sq)
        gate_f = ttnn.sigmoid(sgsq); ttnn.deallocate(sgsq)
        delta = ttnn.multiply(gate_f, val); ttnn.deallocate(gate_f)
        h_sum = ttnn.add(h_f, delta); ttnn.deallocate(h_f); ttnn.deallocate(delta)
        out = ttnn.typecast(h_sum, ttnn.bfloat16); ttnn.deallocate(h_sum)
        return out

    def forward_decode(self, hyper_4xh, e_dev):
        """`hyper_4xh`: `[1,1,4,H]` TILE, `e_dev`: `[1,1,1,6144]` TILE -> `[1,1,4,H]` TILE."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        val_bf = self._gather_dim3(tp4.local_linear(e_dev, self.w_v, fid))
        val_f = ttnn.typecast(val_bf, ttnn.float32); ttnn.deallocate(val_bf)
        h_rm = ttnn.to_layout(hyper_4xh, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(hyper_4xh)
        rows = []
        for c in range(self.hc):
            r_rm = ttnn.slice(h_rm, [0, 0, c, 0], [1, 1, c + 1, self.H])
            r_t = ttnn.to_layout(r_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(r_rm)
            r_out = self._apply_one_stream(r_t, e_dev, val_f, c, fid); ttnn.deallocate(r_t)
            rows.append(ttnn.to_layout(r_out, ttnn.ROW_MAJOR_LAYOUT)); ttnn.deallocate(r_out)
        ttnn.deallocate(h_rm); ttnn.deallocate(val_f)
        cat_rm = ttnn.concat(rows, dim=2)
        for r in rows:
            ttnn.deallocate(r)
        out = ttnn.to_layout(cat_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(cat_rm)
        return out

    def forward_batch(self, streams: tuple, e_dev) -> tuple:
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        val_bf = self._gather_dim3(tp4.local_linear(e_dev, self.w_v, fid))
        val_f = ttnn.typecast(val_bf, ttnn.float32); ttnn.deallocate(val_bf)
        out = []
        for c in range(self.hc):
            out.append(self._apply_one_stream(streams[c], e_dev, val_f, c, fid))
            ttnn.deallocate(streams[c])
        ttnn.deallocate(val_f)
        return tuple(out)


def _ds_fast_streams() -> bool:
    return os.environ.get("STRATA_DS_FAST_STREAMS", "0") == "1"


class BlackholePipelinedMHC:
    """Pipelined 4-stream Sinkhorn-20 mHC for DeepSeek-V4.1 (`ref/model.py:Block`).
    Computes `(next_pre, post, comb_t)` from `x`, collapses `x` using *incoming* `prev_pre`,
    and injects branch output with `(post, comb_t)`."""

    def __init__(self, dev, chips: int, fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor, *, hc_mult: int = 4, iters: int = 20, hc_eps: float = 1e-6, rms_eps: float = 1e-20, use_fast_aux: bool | None = None):
        from .bh_kda_mla import BlackholeSinkhornMHC

        fast = _ds_fast_streams() if use_fast_aux is None else bool(use_fast_aux)
        self.mhc = BlackholeSinkhornMHC(
            dev, chips, fn, base, scale, hc_mult=hc_mult, iters=iters, hc_eps=hc_eps, rms_eps=rms_eps,
            use_fast_aux=fast,
        )
        self.dev = dev
        self.hc = hc_mult
        self.use_fast_aux = bool(getattr(self.mhc, "use_fast_aux", False))

    def compute_mixes_decode(self, hyper_4xh):
        """Returns `(next_pre_row [1,1,1,4], post_bf [1,1,4,1], comb_t [1,1,4,4])`."""
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels.bh_sinkhorn_mhc import sinkhorn_mhc_4x4

        m = self.mhc
        if self.use_fast_aux and m.fn_t is not None and m.params_rm is not None:
            path_in_use("STRATA_DS_FAST_STREAMS")
            from tt_strata.kernels import bh_fast_aux

            # The scalar reduction keeps FP32. Through the matrix unit the partial sums lose 13 mantissa bits.
            use_fpu = os.environ.get("STRATA_SINKHORN_FPU", "0") == "1"
            if use_fpu:
                path_in_use("STRATA_SINKHORN_FPU")
            return bh_fast_aux.mhc_proj_sinkhorn(
                hyper_4xh, m.fn_t, m.params_rm,
                iters=m.iters, rms_eps=m.rms_eps, hc_eps=m.hc_eps, hc=m.hc,
                use_fpu=use_fpu,
            )
        H = int(hyper_4xh.shape[-1])
        hifi = ops.compute_config("hifi4")
        h_f32 = ttnn.typecast(hyper_4xh, ttnn.float32)
        sq = ttnn.multiply(h_f32, h_f32)
        s1 = ttnn.sum(sq, dim=3, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False); ttnn.deallocate(sq)
        s2 = ttnn.sum(s1, dim=2, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False); ttnn.deallocate(s1)
        ms = ttnn.multiply(s2, 1.0 / (m.hc * H)); ttnn.deallocate(s2)
        inv_rms = ttnn.rsqrt(ttnn.add(ms, m.rms_eps), fast_and_approximate_mode=False); ttnn.deallocate(ms)
        h_norm = ttnn.typecast(ttnn.multiply(h_f32, inv_rms), ttnn.bfloat16); ttnn.deallocate(h_f32); ttnn.deallocate(inv_rms)
        h_rm = ttnn.to_layout(h_norm, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(h_norm)
        flat_rm = ttnn.reshape(h_rm, (1, 1, 1, m.hc * H))
        flat_n = ttnn.to_layout(flat_rm, ttnn.TILE_LAYOUT); del flat_rm; ttnn.deallocate(h_rm)
        proj = ttnn.matmul(flat_n, m.fn_t, dtype=ttnn.float32, compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=m.dev))
        ttnn.deallocate(flat_n)
        next_pre_row, post_bf, comb_t = sinkhorn_mhc_4x4(proj, m.params_rm, iters=m.iters)
        ttnn.deallocate(proj)
        return next_pre_row, post_bf, comb_t

    def collapse_with_decode(self, hyper_4xh, pre_row):
        import ttnn
        from tensix_runner import ops

        if self.use_fast_aux:
            from tt_strata.kernels import bh_fast_aux

            kt = int(hyper_4xh.shape[-1]) // TILE
            nc = kt // 4 if (kt % 4 == 0 and kt >= 128) else 32
            y = bh_fast_aux.mhc_collapse(pre_row, hyper_4xh, cores=nc, memory_config=ttnn.L1_MEMORY_CONFIG)
            return ops.rows(y, 1)
        y = ttnn.matmul(pre_row, hyper_4xh, compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev))
        return ops.rows(y, 1)

    def inject_decode(self, hyper_4xh, branch_1xh, post_bf, comb_t):
        return self.mhc.inject(hyper_4xh, branch_1xh, post_bf, comb_t)

    def gather_inject_reduce4_decode(self, hyper_4xh, y_local, post_bf, comb_t):
        return self.mhc.gather_inject_reduce4(hyper_4xh, y_local, post_bf, comb_t)

    def compute_mixes_batch(self, streams: tuple):
        """Returns `mhc_out [24, 1, t_pad, 1]` TILE."""
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels.bh_sinkhorn_mhc import sinkhorn_mhc_4x4_batch

        m = self.mhc
        t_pad = int(streams[0].shape[-2])
        H = int(streams[0].shape[-1])
        hifi = ops.compute_config("hifi4")
        ck = ops.compute_config("hifi4", matmul=True, device=m.dev)
        sq_sum = None
        for s in range(m.hc):
            sf = ttnn.typecast(streams[s], ttnn.float32)
            sq = ttnn.multiply(sf, sf); ttnn.deallocate(sf)
            ss = ttnn.sum(sq, dim=3, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False); ttnn.deallocate(sq)
            if sq_sum is None:
                sq_sum = ss
            else:
                n2 = ttnn.add(sq_sum, ss); ttnn.deallocate(sq_sum); ttnn.deallocate(ss); sq_sum = n2
        ms = ttnn.multiply(sq_sum, 1.0 / (m.hc * H)); ttnn.deallocate(sq_sum)
        inv_rms = ttnn.rsqrt(ttnn.add(ms, m.rms_eps), fast_and_approximate_mode=False); ttnn.deallocate(ms)
        proj = None
        for s in range(m.hc):
            sf = ttnn.typecast(streams[s], ttnn.float32)
            sn = ttnn.typecast(ttnn.multiply(sf, inv_rms), ttnn.bfloat16); ttnn.deallocate(sf)
            p_s = ttnn.matmul(sn, m.fn_t_splits[s], dtype=ttnn.float32, compute_kernel_config=ck); ttnn.deallocate(sn)
            if proj is None:
                proj = p_s
            else:
                p2 = ttnn.add(proj, p_s); ttnn.deallocate(proj); ttnn.deallocate(p_s); proj = p2
        ttnn.deallocate(inv_rms)
        mhc_out = sinkhorn_mhc_4x4_batch(proj, m.params_rm, t_pad=t_pad, iters=m.iters)
        ttnn.deallocate(proj)
        return mhc_out

    def collapse_with_batch(self, streams: tuple, pre_4):
        """`pre_4`: `[4, 1, t_pad, 1]` TILE -> `[1, 1, t_pad, H]` TILE."""
        import ttnn

        t_pad = int(streams[0].shape[-2])
        collapsed = None
        for s in range(self.hc):
            cs = ttnn.slice(pre_4, [s, 0, 0, 0], [s + 1, 1, t_pad, 1])
            term = ttnn.multiply(streams[s], cs); ttnn.deallocate(cs)
            if collapsed is None:
                collapsed = term
            else:
                c2 = ttnn.add(collapsed, term); ttnn.deallocate(collapsed); ttnn.deallocate(term); collapsed = c2
        return collapsed

    def inject_batch(self, streams: tuple, branch, mhc_out):
        return self.mhc.inject_batch(streams, branch, mhc_out)


@dataclass
class SharedKVState:
    """Shared compressed KV & DSA Indexer state handed down `L2..L39` (exact `ref/model.py:SharedAttentionRuntime`)."""

    comp_pages: object = None
    n_comp_pages: int = 0
    n_comp: int = 0
    comp_ratio: int = 0
    index_k_pages: object = None
    n_idx_pages: int = 0
    comp_mask_dev: object = None  # [1, 1, t_pad, c_pad] additive mask (0 / -1e9), owned by last index source
    cand_mask_dev: object = None  # [1, 1, t_pad, c_pad] candidate block mask from L20


def _index_selection_mask(scores, causal, top_k):
    import ttnn

    masked = ttnn.add(scores, causal)
    values, indices = ttnn.topk(masked, k=top_k, dim=3, largest=True, sorted=True)
    ttnn.deallocate(masked)
    selected = ttnn.multiply(values, 0.0); ttnn.deallocate(values)
    hidden = ttnn.subtract(causal, 1e9)
    sparse = ttnn.scatter(hidden, 3, indices, selected)
    ttnn.deallocate(hidden); ttnn.deallocate(indices); ttnn.deallocate(selected)
    out = ttnn.add(sparse, causal); ttnn.deallocate(sparse)
    return out


class BlackholeDeepSeekV41Attention:
    """100% on-NPU TP4 DeepSeek-V4.1 Attention: sliding window 128 + 4 shared compressed KV pools + on-NPU Indexer."""

    def __init__(self, dev, chips: int, store: DeepSeekV41Store, lid: int, *, max_seq: int, rope_dev: dict, j64, attn_fmt: str = "bfp8", trace_decode: bool = False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        c = store.cfg
        self.dev = dev
        self.chips = chips
        self.lid = lid
        self.H = int(c["hidden_size"])
        self.n_q = int(c["num_attention_heads"])      # 64
        self.H_loc = self.n_q // chips                # 16
        self.D = int(c["head_dim"])                   # 512
        self.R = int(c["qk_rope_head_dim"])           # 64
        self.o_rank = int(c["o_lora_rank"])           # 1024
        self.o_groups = int(c["o_groups"])            # 8
        self.o_groups_loc = self.o_groups // chips    # 2
        self.window = int(c["sliding_window"])        # 128
        self.eps = float(c["rms_norm_eps"])
        self.scale = self.D ** -0.5
        self.comp_ratio = int(c["compress_ratios"][lid])
        self.is_kv_src = lid in set(int(x) for x in c["kv_source_layer_ids"])
        self.is_idx_src = lid in set(int(x) for x in c["index_source_layer_ids"])
        self.idx_heads = int(c.get("index_n_heads", 32))
        self.idx_h_loc = self.idx_heads // chips
        self.idx_dim = int(c.get("index_head_dim", 128))
        self.idx_topk = int(c.get("index_topk", 512))
        self.idx_scale = (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
        self.rope_type = "compress" if self.comp_ratio > 0 else "main"
        self.cos_tile, self.sin_tile, self.cos_rm, self.sin_rm = rope_dev[self.rope_type]
        self.cos_c_rm, self.sin_c_rm = rope_dev["compress"][2], rope_dev["compress"][3]
        self.j64 = j64
        self.fmt = attn_fmt
        self.max_seq = max_seq

        fast_dense = _ds_fast_dense()
        if fast_dense:
            path_in_use("STRATA_DS_FAST_DENSE")
        self.w_qa = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.wq_a.weight"), attn_fmt, chips, force_fl=fast_dense)
        self.q_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.q_norm.weight"), offset=0.0)
        self.w_qb = tp4.sharded_col_matrix(dev, store.get_layer(lid, "attn.wq_b.weight"), attn_fmt, chips, force_fl=fast_dense)
        self.w_kv = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.wkv.weight"), attn_fmt, chips, force_fl=fast_dense)
        self.kv_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.kv_norm.weight"), offset=0.0)

        woa = store.get_layer(lid, "attn.wo_a.weight").reshape(self.o_groups, self.o_rank, -1)
        self.w_oa_groups = []
        for gl in range(self.o_groups_loc):
            ranks = [woa[r * self.o_groups_loc + gl].contiguous() for r in range(chips)]
            self.w_oa_groups.append(tp4.sharded_col_ranks(dev, ranks, attn_fmt, chips, force_fl=fast_dense))
        self.w_ob = tp4.sharded_row_matrix(dev, store.get_layer(lid, "attn.wo_b.weight"), attn_fmt, chips, force_fl=fast_dense)

        sinks_full = store.get_layer(lid, "attn.attn_sink").to(torch.bfloat16).reshape(1, self.n_q, 1, 1).contiguous()
        if chips > 1:
            self.sinks_dev = ttnn.from_torch(
                sinks_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=1),
            )
        else:
            self.sinks_dev = ttnn.from_torch(sinks_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # Sliding-window paged LatentCache (+1 spare page so slice never aliases)
        self.n_kv_pages = window_pages(max_seq, self.window, trace_decode)
        self.kv_table = _to_dev_rep(dev, torch.arange(self.n_kv_pages, dtype=torch.int32)[None], chips, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.cache_shard = ttnn.create_sharded_memory_config(
            shape=(TILE, self.D), core_grid=ops.user_grid(dev, 1),
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.kv_pages = _to_dev_rep(dev, torch.zeros((self.n_kv_pages, 1, TILE, self.D), dtype=torch.bfloat16), chips, layout=ttnn.TILE_LAYOUT)

        if self.is_kv_src:
            self.cos_cg_tile, self.sin_cg_tile = rope_dev[f"compress_g{self.comp_ratio}"]
            self.comp_wkv = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.compressor.wkv.weight"), attn_fmt, chips)
            self.comp_wgate = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.compressor.wgate.weight"), attn_fmt, chips) if self.comp_ratio > 1 else None
            self.comp_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.compressor.norm.weight"), offset=0.0)
            self.max_comp = max(TILE, ((max_seq // self.comp_ratio) + TILE - 1) // TILE * TILE)
            self.n_comp_pages = self.max_comp // TILE + 1
            self.comp_table = _to_dev_rep(dev, torch.arange(self.n_comp_pages, dtype=torch.int32)[None], chips, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            self.comp_pages = _to_dev_rep(dev, torch.zeros((self.n_comp_pages, 1, TILE, self.D), dtype=torch.bfloat16), chips, layout=ttnn.TILE_LAYOUT)
            # Indexer K cache (D=128)
            self.idx_wk = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.indexer.wk.weight"), attn_fmt, chips)
            self.idx_k_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.indexer.k_norm.weight"), offset=0.0)
            self.idx_k_shard = ttnn.create_sharded_memory_config(
                shape=(TILE, self.idx_dim), core_grid=ops.user_grid(dev, 1),
                strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self.idx_k_pages = _to_dev_rep(dev, torch.zeros((self.n_comp_pages, 1, TILE, self.idx_dim), dtype=torch.bfloat16), chips, layout=ttnn.TILE_LAYOUT)
            self._tail_kv: list = []
            self._tail_g: list = []
            self._n_comp = 0

        if self.is_idx_src:
            self.idx_wqb = tp4.sharded_col_matrix(dev, store.get_layer(lid, "attn.indexer.wq_b.weight"), attn_fmt, chips)
            wp_raw = store.get_layer(lid, "attn.indexer.weights_proj.weight")  # [32, H]
            wp_ranks = []
            for r in range(chips):
                pad = torch.zeros((TILE, self.H), dtype=wp_raw.dtype)
                pad[: self.idx_h_loc] = wp_raw[r * self.idx_h_loc : (r + 1) * self.idx_h_loc]
                wp_ranks.append(pad.contiguous())
            self.idx_wp = tp4.sharded_col_ranks(dev, wp_ranks, "bf16", chips)
        self._seen = 0
        self.decode_tail = None

    def reset(self) -> None:
        import ttnn
        self._seen = 0
        if self.is_kv_src:
            for t in self._tail_kv:
                ttnn.deallocate(t)
            for t in self._tail_g:
                ttnn.deallocate(t)
            self._tail_kv = []
            self._tail_g = []
            self._n_comp = 0

    def _update_paged_one(self, pages, table, shard_cfg, row_tile, idx: int) -> None:
        import ttnn
        pos_i32 = _to_dev_rep(self.dev, torch.tensor([idx], dtype=torch.int32), self.chips, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        write_row(pages, table, shard_cfg, row_tile, pos_i32)
        ttnn.deallocate(pos_i32)

    def _compress_and_index_k_npu(self, x_dev, real_n: int, start_pos: int, shared: SharedKVState) -> None:
        """Runs on `kv_source_layer_ids = [2, 8, 14, 20]`: updates `comp_pages` and `idx_k_pages`."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        if self.comp_ratio == 1:
            # Ratio 1 (L20): plain wkv + norm, no softmax gate
            raw = tp4.local_linear(x_dev, self.comp_wkv, fid)
            latent = ops.rms_norm(raw, self.comp_norm_w, self.eps); ttnn.deallocate(raw)
            t_pad = int(latent.shape[2])
            if t_pad == 1:
                pos_u = _to_dev_rep(self.dev, torch.tensor([[start_pos]], dtype=torch.int32).to(torch.uint32), self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                c_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u, self.cos_c_rm, layout=ttnn.TILE_LAYOUT))
                s_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u, self.sin_c_rm, layout=ttnn.TILE_LAYOUT))
                ttnn.deallocate(pos_u)
            else:
                c_g = ttnn.slice(self.cos_cg_tile, [0, 0, start_pos, 0], [1, 1, start_pos + t_pad, self.R])
                s_g = ttnn.slice(self.sin_cg_tile, [0, 0, start_pos, 0], [1, 1, start_pos + t_pad, self.R])
            # Indexer K before RoPE on latent
            ik_raw = tp4.local_linear(latent, self.idx_wk, fid)
            ik_n = ops.rms_norm(ik_raw, self.idx_k_norm_w, self.eps); ttnn.deallocate(ik_raw)
            ik_rot = _apply_trailing_rope_npu(ik_n, c_g, s_g, self.j64); ttnn.deallocate(ik_n)
            # Compressed KV rotated
            kv_rot = _apply_trailing_rope_npu(latent, c_g, s_g, self.j64); ttnn.deallocate(latent)
            ttnn.deallocate(c_g); ttnn.deallocate(s_g)
            if t_pad == 1:
                self._update_paged_one(self.idx_k_pages, self.comp_table, self.idx_k_shard, ik_rot, start_pos)
                self._update_paged_one(self.comp_pages, self.comp_table, self.cache_shard, kv_rot, start_pos)
            else:
                table = pages_from(self, "groups", self.n_comp_pages, start_pos, self.dev, self.chips)
                ttnn.experimental.paged_fill_cache(self.idx_k_pages, ik_rot, table, batch_idx=0)
                ttnn.experimental.paged_fill_cache(self.comp_pages, kv_rot, table, batch_idx=0)
            ttnn.deallocate(ik_rot); ttnn.deallocate(kv_rot)
            self._n_comp = min(start_pos + real_n, self.max_comp)
        else:
            # Ratio 2 (L2, L8, L14): softmax pooling over consecutive pairs, NO overlap!
            ckv = tp4.local_linear(x_dev, self.comp_wkv, fid)
            cg = tp4.local_linear(x_dev, self.comp_wgate, fid)
            ckv_rm = ttnn.to_layout(ckv, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ckv)
            cg_rm = ttnn.to_layout(cg, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(cg)
            t_pad = int(ckv_rm.shape[2])
            if t_pad > 1:
                assert start_pos % self.comp_ratio == 0, (start_pos, self.comp_ratio)
                n_grp = t_pad // self.comp_ratio
                first_grp, done = start_pos // self.comp_ratio, real_n // self.comp_ratio
                k_cut, g_cut = ckv_rm, cg_rm
                k_4 = ttnn.to_layout(ttnn.reshape(k_cut, (1, n_grp, self.comp_ratio, self.D)), ttnn.TILE_LAYOUT)
                g_4 = ttnn.to_layout(ttnn.reshape(g_cut, (1, n_grp, self.comp_ratio, self.D)), ttnn.TILE_LAYOUT)
                gt = ttnn.transpose(g_4, 2, 3); ttnn.deallocate(g_4)
                wt = ttnn.softmax(gt, dim=3); ttnn.deallocate(gt)
                w = ttnn.transpose(wt, 2, 3); ttnn.deallocate(wt)
                prod = ttnn.multiply(k_4, w); ttnn.deallocate(k_4); ttnn.deallocate(w)
                p4 = ttnn.sum(prod, dim=2, keepdim=True); ttnn.deallocate(prod)
                p_rm = ttnn.to_layout(p4, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(p4)
                p_1n = ttnn.reshape(p_rm, (1, 1, n_grp, self.D))
                c_pad = ((n_grp + TILE - 1) // TILE) * TILE
                if c_pad > n_grp:
                    pp_rm = ttnn.pad(p_1n, [(0, 0), (0, 0), (0, c_pad - n_grp), (0, 0)], 0.0)
                    del p_1n; ttnn.deallocate(p_rm)
                    p_t = ttnn.to_layout(pp_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(pp_rm)
                else:
                    p_t = ttnn.to_layout(p_1n, ttnn.TILE_LAYOUT); del p_1n; ttnn.deallocate(p_rm)
                latent = ops.rms_norm(p_t, self.comp_norm_w, self.eps); ttnn.deallocate(p_t)
                c_g = ttnn.slice(self.cos_cg_tile, [0, 0, first_grp, 0], [1, 1, first_grp + c_pad, self.R])
                s_g = ttnn.slice(self.sin_cg_tile, [0, 0, first_grp, 0], [1, 1, first_grp + c_pad, self.R])
                ik_raw = tp4.local_linear(latent, self.idx_wk, fid)
                ik_n = ops.rms_norm(ik_raw, self.idx_k_norm_w, self.eps); ttnn.deallocate(ik_raw)
                ik_rot = _apply_trailing_rope_npu(ik_n, c_g, s_g, self.j64); ttnn.deallocate(ik_n)
                kv_rot = _apply_trailing_rope_npu(latent, c_g, s_g, self.j64); ttnn.deallocate(latent)
                ttnn.deallocate(c_g); ttnn.deallocate(s_g)
                table = pages_from(self, "groups", self.n_comp_pages, first_grp, self.dev, self.chips)
                ttnn.experimental.paged_fill_cache(self.idx_k_pages, ik_rot, table, batch_idx=0)
                ttnn.experimental.paged_fill_cache(self.comp_pages, kv_rot, table, batch_idx=0)
                ttnn.deallocate(ik_rot); ttnn.deallocate(kv_rot)
                self._n_comp = min(first_grp + done, self.max_comp)
                for i in range(done * self.comp_ratio, real_n):
                    self._tail_kv.append(ttnn.slice(ckv_rm, [0, 0, i, 0], [1, 1, i + 1, self.D]))
                    self._tail_g.append(ttnn.slice(cg_rm, [0, 0, i, 0], [1, 1, i + 1, self.D]))
                ttnn.deallocate(ckv_rm); ttnn.deallocate(cg_rm)
            else:
                owned = True
                for i in range(real_n):
                    if int(ckv_rm.shape[2]) == 1:
                        rk, rg = ckv_rm, cg_rm
                        owned = False
                    else:
                        rk = ttnn.slice(ckv_rm, [0, 0, i, 0], [1, 1, i + 1, self.D])
                        rg = ttnn.slice(cg_rm, [0, 0, i, 0], [1, 1, i + 1, self.D])
                    self._tail_kv.append(rk); self._tail_g.append(rg)
                    pos_after = start_pos + i + 1
                    if pos_after % self.comp_ratio == 0:
                        grp_pos = (pos_after // self.comp_ratio - 1) * self.comp_ratio
                        cur_k_rm = ttnn.concat(self._tail_kv[-self.comp_ratio :], dim=2)
                        cur_g_rm = ttnn.concat(self._tail_g[-self.comp_ratio :], dim=2)
                        for t in self._tail_kv:
                            ttnn.deallocate(t)
                        for t in self._tail_g:
                            ttnn.deallocate(t)
                        self._tail_kv = []; self._tail_g = []
                        cur_k = ttnn.to_layout(cur_k_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(cur_k_rm)
                        cur_g = ttnn.to_layout(cur_g_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(cur_g_rm)
                        pooled = pool_group(cur_k, cur_g)
                        latent = ops.rms_norm(pooled, self.comp_norm_w, self.eps); ttnn.deallocate(pooled)
                        pos_u = _to_dev_rep(self.dev, torch.tensor([[grp_pos]], dtype=torch.int32).to(torch.uint32), self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                        c_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u, self.cos_c_rm, layout=ttnn.TILE_LAYOUT))
                        s_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u, self.sin_c_rm, layout=ttnn.TILE_LAYOUT))
                        ttnn.deallocate(pos_u)
                        ik_raw = tp4.local_linear(latent, self.idx_wk, fid)
                        ik_n = ops.rms_norm(ik_raw, self.idx_k_norm_w, self.eps); ttnn.deallocate(ik_raw)
                        ik_rot = _apply_trailing_rope_npu(ik_n, c_g, s_g, self.j64); ttnn.deallocate(ik_n)
                        kv_rot = _apply_trailing_rope_npu(latent, c_g, s_g, self.j64); ttnn.deallocate(latent)
                        ttnn.deallocate(c_g); ttnn.deallocate(s_g)
                        if self._n_comp < self.max_comp:
                            self._update_paged_one(self.idx_k_pages, self.comp_table, self.idx_k_shard, ik_rot, self._n_comp)
                            self._update_paged_one(self.comp_pages, self.comp_table, self.cache_shard, kv_rot, self._n_comp)
                            self._n_comp += 1
                        ttnn.deallocate(ik_rot); ttnn.deallocate(kv_rot)
                if owned:
                    ttnn.deallocate(ckv_rm); ttnn.deallocate(cg_rm)

        self._share_cache(shared, self._n_comp)

    def _share_cache(self, shared, n_comp):
        shared.comp_pages = self.comp_pages
        shared.n_comp_pages = self.n_comp_pages
        shared.n_comp = n_comp
        shared.comp_ratio = self.comp_ratio
        shared.index_k_pages = self.idx_k_pages
        shared.n_idx_pages = self.n_comp_pages

    def _compress_decode(self, x_dev, group, shared):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        key = tp4.local_linear(x_dev, self.comp_wkv, fid)
        if self.comp_ratio == 1:
            pooled = key
        else:
            gate = tp4.local_linear(x_dev, self.comp_wgate, fid)
            keys, gates = self.decode_tail.update(key, gate, group)
            logical = (1, 1, self.comp_ratio, self.D)
            padded = (1, 1, self.decode_tail.rows, self.D)
            pooled = pool_group(*(ttnn.clone(ttnn.reshape(t, logical, padded)) for t in (keys, gates)))
        latent = ops.rms_norm(pooled, self.comp_norm_w, self.eps); ttnn.deallocate(pooled)
        cos, sin = rope_rows(self.cos_c_rm, self.sin_c_rm, group.rope)
        ik = tp4.local_linear(latent, self.idx_wk, fid)
        ik_n = ops.rms_norm(ik, self.idx_k_norm_w, self.eps); ttnn.deallocate(ik)
        ik_rot = _apply_trailing_rope_npu(ik_n, cos, sin, self.j64); ttnn.deallocate(ik_n)
        kv_rot = _apply_trailing_rope_npu(latent, cos, sin, self.j64); ttnn.deallocate(latent)
        ttnn.deallocate(cos); ttnn.deallocate(sin)
        write_row(self.idx_k_pages, self.comp_table, self.idx_k_shard, ik_rot, group.row)
        write_row(self.comp_pages, self.comp_table, self.cache_shard, kv_rot, group.row)
        ttnn.deallocate(ik_rot); ttnn.deallocate(kv_rot)
        self._share_cache(shared, 0)

    def _compute_indexer_mask_npu(self, x_dev, qr, cos_q, sin_q, real_n, start_pos, c_pad, shared, *, mask=None):
        """100% on-NPU exact DSA Indexer top-512 mask when `shared.n_comp > index_topk`."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        t_pad = int(x_dev.shape[-2])
        iq_flat = tp4.local_linear(qr, self.idx_wqb, fid)  # [1, 1, t_pad, 8*128]
        iq_rm = ttnn.to_layout(iq_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(iq_flat)
        iq_p = ttnn.permute(ttnn.reshape(iq_rm, (1, t_pad, self.idx_h_loc, self.idx_dim)), (0, 2, 1, 3)); ttnn.deallocate(iq_rm)
        iq_t = ttnn.to_layout(iq_p, ttnn.TILE_LAYOUT); ttnn.deallocate(iq_p)
        iq_rot = _apply_trailing_rope_npu(iq_t, cos_q, sin_q, self.j64); ttnn.deallocate(iq_t)  # [1, 8, t_pad, 128]

        ik_seq = ttnn.reshape(shared.index_k_pages, (1, 1, shared.n_idx_pages * TILE, self.idx_dim))
        ik_sl = ttnn.slice(ik_seq, [0, 0, 0, 0], [1, 1, c_pad, self.idx_dim])
        del ik_seq
        ik_t = ttnn.transpose(ik_sl, 2, 3); ttnn.deallocate(ik_sl)  # [1, 1, 128, c_pad]
        sc_raw = ttnn.matmul(iq_rot, ik_t); ttnn.deallocate(iq_rot); ttnn.deallocate(ik_t)  # [1, 8, t_pad, c_pad]
        sc_relu = ttnn.relu(sc_raw); ttnn.deallocate(sc_raw)

        # weights_proj(x): [1, 1, t_pad, 32] (first idx_h_loc active) -> [1, 8, t_pad, 1]
        wp_raw = tp4.local_linear(x_dev, self.idx_wp, "hifi4")
        wp_s = ttnn.multiply(wp_raw, self.idx_scale); ttnn.deallocate(wp_raw)
        wp_rm_all = ttnn.to_layout(wp_s, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(wp_s)
        wp_rm = ttnn.slice(wp_rm_all, [0, 0, 0, 0], [1, 1, t_pad, self.idx_h_loc]); ttnn.deallocate(wp_rm_all)
        wp_p = ttnn.permute(ttnn.reshape(wp_rm, (1, t_pad, self.idx_h_loc, 1)), (0, 2, 1, 3)); ttnn.deallocate(wp_rm)
        wp_t = ttnn.to_layout(wp_p, ttnn.TILE_LAYOUT); ttnn.deallocate(wp_p)

        w_sc = ttnn.multiply(sc_relu, wp_t); ttnn.deallocate(sc_relu); ttnn.deallocate(wp_t)
        s_loc = ttnn.sum(w_sc, dim=1, keepdim=True); ttnn.deallocate(w_sc)  # [1, 1, t_pad, c_pad]
        scores = tp4.reduce_sum_mesh(s_loc, self.chips) if self.chips > 1 else s_loc

        # Causal reachability mask + exact top-k threshold mask on NPU!
        cm_dev = mask
        if mask is None:
            cm = groups_mask(start_pos, real_n, t_pad, shared.comp_ratio, shared.n_comp, c_pad)
            cm_dev = _to_dev_rep(self.dev, cm, self.chips)
        add_mask = _index_selection_mask(scores, cm_dev, self.idx_topk)
        ttnn.deallocate(scores)
        if mask is None:
            ttnn.deallocate(cm_dev)
        return add_mask

    def _sink_attn_npu(self, q_1htd, kv_11sd, mask_11ts):
        import ttnn

        kt = ttnn.transpose(kv_11sd, 2, 3)
        logits = ttnn.matmul(q_1htd, kt); ttnn.deallocate(kt)
        logits_s = ttnn.multiply(logits, self.scale); ttnn.deallocate(logits)
        if mask_11ts is not None:
            l_m = ttnn.add(logits_s, mask_11ts); ttnn.deallocate(logits_s); logits_s = l_m
        m_l = ttnn.max(logits_s, dim=3, keepdim=True)
        m = ttnn.maximum(m_l, self.sinks_dev); ttnn.deallocate(m_l)
        diff_l = ttnn.subtract(logits_s, m); ttnn.deallocate(logits_s)
        e_l = ttnn.exp(diff_l); ttnn.deallocate(diff_l)
        diff_s = ttnn.subtract(self.sinks_dev, m); ttnn.deallocate(m)
        e_s = ttnn.exp(diff_s); ttnn.deallocate(diff_s)
        s_l = ttnn.sum(e_l, dim=3, keepdim=True)
        denom = ttnn.add(s_l, e_s); ttnn.deallocate(s_l); ttnn.deallocate(e_s)
        inv_d = ttnn.reciprocal(denom); ttnn.deallocate(denom)
        probs = ttnn.multiply(e_l, inv_d); ttnn.deallocate(e_l); ttnn.deallocate(inv_d)
        out = ttnn.matmul(probs, kv_11sd); ttnn.deallocate(probs)
        return out

    def _finish_output_npu(self, ao_1htd, cos_q, sin_q, t_pad: int, real_n: int, *, reduce: bool = True):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        ao_unrot = _apply_trailing_rope_npu(ao_1htd, cos_q, sin_q, self.j64, inverse=True); ttnn.deallocate(ao_1htd)
        ao_rm = ttnn.to_layout(ao_unrot, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ao_unrot)
        ao_p = ttnn.permute(ao_rm, (0, 2, 1, 3)); ttnn.deallocate(ao_rm)
        ao_flat = ttnn.reshape(ao_p, (1, 1, t_pad, self.H_loc * self.D))
        grp_w = (self.H_loc // self.o_groups_loc) * self.D
        oa_outs = []
        for gl in range(self.o_groups_loc):
            g_rm = ttnn.slice(ao_flat, [0, 0, 0, gl * grp_w], [1, 1, t_pad, (gl + 1) * grp_w])
            g_tile = ttnn.to_layout(g_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(g_rm)
            oa_outs.append(tp4.local_linear(g_tile, self.w_oa_groups[gl], fid)); ttnn.deallocate(g_tile)
        del ao_flat; ttnn.deallocate(ao_p)
        return self._project_output(oa_outs, fid, t_pad, reduce)

    def _project_output(self, oa_outs: list, fid: str, t_pad: int, reduce: bool):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        oa_cat = ttnn.concat(oa_outs, dim=3)
        for t in oa_outs:
            ttnn.deallocate(t)
        if not reduce:
            from tt_strata.kernels import strata_moe as sm

            y = tp4.local_linear(oa_cat, self.w_ob, fid, mc=sm.ccl_mem_cfg()); ttnn.deallocate(oa_cat)
        else:
            packed_ccl = (t_pad == 1) and (self.chips == 4) and _ds_packed_ccl()
            if packed_ccl:
                path_in_use("STRATA_DS_PACKED_CCL")
                y_mc = ttnn.L1_MEMORY_CONFIG if (os.environ.get("STRATA_CCL_L1", "").strip() or "1") == "1" else ttnn.DRAM_MEMORY_CONFIG
                y_part = tp4.local_linear(oa_cat, self.w_ob, fid, mc=y_mc); ttnn.deallocate(oa_cat)
                y = tp4.reduce_sum_mesh(y_part, self.chips, pack_row=True, num_links=2)
            else:
                y_part = tp4.local_linear(oa_cat, self.w_ob, fid); ttnn.deallocate(oa_cat)
                y = tp4.reduce_sum_mesh(y_part, self.chips) if self.chips > 1 else y_part
            ccl_mode = os.environ.get("STRATA_CCL_MODE", "").strip().lower()
            used_reduce4 = (t_pad == 1) and (self.chips == 4) and (ccl_mode == "ag_r4" or (packed_ccl and not ccl_mode))
            if t_pad == 1 and isinstance(self.w_ob, tp4._FLWeight) and not used_reduce4:
                y_mc_out = y.memory_config()
                y_rm = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(y)
                y = ttnn.to_layout(y_rm, ttnn.TILE_LAYOUT, memory_config=y_mc_out); ttnn.deallocate(y_rm)
        return ops.rows(y, t_pad)

    def _forward_decode_fused(self, x_dev, qa, qb_flat, kv, real_n: int, start_pos: int, shared: SharedKVState, decode, fid: str, *, reduce: bool = True):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels.bh_ds_fused_attn import ds_fused_decode_attn
        from . import bh_tp4_ops as tp4

        if self.is_kv_src:
            self._compress_decode(x_dev, decode.groups[self.comp_ratio], shared)

        c_pad, group, comp_pages = 0, None, None
        if self.comp_ratio > 0 and shared.comp_pages is not None:
            group = decode.groups[shared.comp_ratio]
            c_pad = group.capacity
            comp_pages = shared.comp_pages

        if self.is_idx_src:
            if shared.comp_mask_dev is not None:
                ttnn.deallocate(shared.comp_mask_dev)
                shared.comp_mask_dev = None
            if c_pad > self.idx_topk:
                cos_q, sin_q = rope_rows(self.cos_rm, self.sin_rm, decode.pos)
                shared.comp_mask_dev = self._compute_indexer_mask_npu(
                    x_dev, qa, cos_q, sin_q, real_n, start_pos, c_pad, shared, mask=group.mask if group is not None else None,
                )
                ttnn.deallocate(cos_q); ttnn.deallocate(sin_q)
        ttnn.deallocate(qa)

        comp_mask = None
        if group is not None:
            comp_mask = shared.comp_mask_dev if shared.comp_mask_dev is not None else group.mask

        out_groups, kv_rot = ds_fused_decode_attn(
            qb_flat,
            kv,
            self.cos_rm,
            self.sin_rm,
            decode.pos,
            decode.first,
            decode.kv_row,
            self.kv_pages,
            decode.window_mask,
            self.sinks_dev,
            comp_pages=comp_pages,
            comp_mask=comp_mask,
            h_loc=self.H_loc,
            o_groups_loc=self.o_groups_loc,
            window_span=decode.span,
            c_pad=c_pad,
            scale=self.scale,
        )
        ttnn.deallocate(qb_flat); ttnn.deallocate(kv)
        write_row(self.kv_pages, self.kv_table, self.cache_shard, kv_rot, decode.kv_row)
        ttnn.deallocate(kv_rot)

        oa_outs = []
        for gl in range(self.o_groups_loc):
            oa_outs.append(tp4.local_linear(out_groups[gl], self.w_oa_groups[gl], fid))
            ttnn.deallocate(out_groups[gl])
        return self._project_output(oa_outs, fid, 1, reduce)

    def forward(self, x_dev, real_n: int, start_pos: int, shared: SharedKVState, *, decode=None, reduce: bool = True):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        t_pad = int(x_dev.shape[-2])
        qa_raw = tp4.local_linear(x_dev, self.w_qa, fid)
        qa = tp4.fast_rms_norm(qa_raw, self.q_norm_w, self.eps); ttnn.deallocate(qa_raw)
        qb_flat = tp4.local_linear(qa, self.w_qb, fid)
        kv_raw = tp4.local_linear(x_dev, self.w_kv, fid)
        kv = tp4.fast_rms_norm(kv_raw, self.kv_norm_w, self.eps); ttnn.deallocate(kv_raw)

        if (
            decode is not None
            and t_pad == 1
            and os.environ.get("STRATA_DS_FUSED_ATTN", "0") == "1"
            and self.D == 512
            and self.R == 64
            and self.H_loc % self.o_groups_loc == 0
        ):
            path_in_use("STRATA_DS_FUSED_ATTN")
            return self._forward_decode_fused(x_dev, qa, qb_flat, kv, real_n, start_pos, shared, decode, fid, reduce=reduce)

        qb_rm = ttnn.to_layout(qb_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(qb_flat)
        qb_4 = ttnn.permute(ttnn.reshape(qb_rm, (1, t_pad, self.H_loc, self.D)), (0, 2, 1, 3)); ttnn.deallocate(qb_rm)
        q_t = ttnn.to_layout(qb_4, ttnn.TILE_LAYOUT); ttnn.deallocate(qb_4)

        if decode is not None:
            cos_q, sin_q = rope_rows(self.cos_rm, self.sin_rm, decode.pos)
        elif t_pad == 1:
            pos_u = _to_dev_rep(self.dev, torch.tensor([[start_pos]], dtype=torch.int32).to(torch.uint32), self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            cos_q, sin_q = rope_rows(self.cos_rm, self.sin_rm, pos_u)
            ttnn.deallocate(pos_u)
        else:
            cos_q = ttnn.slice(self.cos_tile, [0, 0, start_pos, 0], [1, 1, start_pos + t_pad, self.R])
            sin_q = ttnn.slice(self.sin_tile, [0, 0, start_pos, 0], [1, 1, start_pos + t_pad, self.R])

        q_rot = _apply_trailing_rope_npu(q_t, cos_q, sin_q, self.j64); ttnn.deallocate(q_t)
        kv_rot = _apply_trailing_rope_npu(kv, cos_q, sin_q, self.j64); ttnn.deallocate(kv)

        if decode is not None:
            write_row(self.kv_pages, self.kv_table, self.cache_shard, kv_rot, decode.kv_row)
            ttnn.deallocate(kv_rot)
            if self.is_kv_src:
                self._compress_decode(x_dev, decode.groups[self.comp_ratio], shared)
            kv_all_tile = read_window(self, decode)
        else:
            # The cache holds position p in row p + lead; see window_span.
            first, span, lead = window_span(start_pos, t_pad, self.window)
            if t_pad == 1:
                self._update_paged_one(self.kv_pages, self.kv_table, self.cache_shard, kv_rot, start_pos + lead)
            else:
                table = pages_from(self, "window", self.n_kv_pages, start_pos + lead, self.dev, self.chips)
                ttnn.experimental.paged_fill_cache(self.kv_pages, kv_rot, table, batch_idx=0)
            ttnn.deallocate(kv_rot)
            self._seen = start_pos + real_n

            if self.is_kv_src:
                self._compress_and_index_k_npu(x_dev, real_n, start_pos, shared)

            # The window and a fixed step of compressed rows, whatever is filled: the mask hides the rest.
            kv_seq_t = ttnn.reshape(self.kv_pages, (1, 1, self.n_kv_pages * TILE, self.D))
            kv_all_tile = ttnn.slice(kv_seq_t, [0, 0, first, 0], [1, 1, first + span, self.D])
            del kv_seq_t

        n_comp, c_pad, group = shared.n_comp, 0, None
        if self.comp_ratio > 0 and shared.comp_pages is not None:
            if decode is not None:
                group = decode.groups[shared.comp_ratio]
                c_pad = group.capacity
            else:
                c_pad = groups_capacity(start_pos + t_pad, shared.comp_ratio, (shared.n_comp_pages - 1) * TILE)
            c_seq_t = ttnn.reshape(shared.comp_pages, (1, 1, shared.n_comp_pages * TILE, self.D))
            c_tile = ttnn.slice(c_seq_t, [0, 0, 0, 0], [1, 1, c_pad, self.D])
            del c_seq_t
            kv_both = ttnn.concat([kv_all_tile, c_tile], dim=2)
            ttnn.deallocate(kv_all_tile); ttnn.deallocate(c_tile); kv_all_tile = kv_both

        # Build sliding-window mask + optional compressed mask (or on-NPU top-512 Indexer mask when n_comp > 512!)
        if self.is_idx_src:
            if shared.comp_mask_dev is not None:
                ttnn.deallocate(shared.comp_mask_dev)
                shared.comp_mask_dev = None
            if c_pad > self.idx_topk:  # with fewer groups filled the threshold keeps them all
                shared.comp_mask_dev = self._compute_indexer_mask_npu(
                    x_dev, qa, cos_q, sin_q, real_n, start_pos, c_pad, shared, mask=group.mask if group is not None else None,
                )
        ttnn.deallocate(qa)

        if decode is not None:
            mask_dev = decode.window_mask
            if group is not None:
                cm = shared.comp_mask_dev if shared.comp_mask_dev is not None else group.mask
                mask_dev = ttnn.concat([mask_dev, cm], dim=3)
        else:
            sl_mask = window_mask(start_pos, real_n, t_pad, self.window)
            if c_pad and shared.comp_mask_dev is not None:
                sl_m_dev = _to_dev_rep(self.dev, sl_mask, self.chips)
                mask_dev = ttnn.concat([sl_m_dev, shared.comp_mask_dev], dim=3)
                ttnn.deallocate(sl_m_dev)
            else:
                if c_pad:
                    sl_mask = torch.cat([sl_mask, groups_mask(start_pos, real_n, t_pad, shared.comp_ratio, n_comp, c_pad)], dim=3)
                mask_dev = _to_dev_rep(self.dev, sl_mask.contiguous(), self.chips)

        ao = self._sink_attn_npu(q_rot, kv_all_tile, mask_dev)
        ttnn.deallocate(q_rot); ttnn.deallocate(kv_all_tile)
        if decode is None or group is not None:
            ttnn.deallocate(mask_dev)
        out = self._finish_output_npu(ao, cos_q, sin_q, t_pad, real_n, reduce=reduce)
        ttnn.deallocate(cos_q); ttnn.deallocate(sin_q)
        return out


class BlackholeDeepSeekV41MoE:
    """100% on-NPU `sqrtsoftplus` `noaux_tc` top-6 router + `CODEC_S15_5TRIT` (`G=128`) EP4 MoE + TP4 shared expert."""

    def __init__(self, dev, chips: int, store: DeepSeekV41Store, lid: int, h128):
        from tt_strata.kernels import strata_moe as sm
        from .bh_kda_mla import BlackholeSwiGLUClamped
        from . import bh_tp4_ops as tp4

        c = store.cfg
        self.dev = dev
        self.chips = chips
        self.lid = lid
        self.H = int(c["hidden_size"])
        self.I = int(c["moe_intermediate_size"])
        self.E = int(c["n_routed_experts"])
        self.k = int(c["num_experts_per_tok"])
        self.scale = float(c["routed_scaling_factor"])
        self.limit = float(c.get("swiglu_limit", 10.0))
        self.h128 = h128

        import ttnn
        fast_dense = _ds_fast_dense()
        fast_router = _ds_fast_router() and self.E <= 512 and self.E % TILE == 0 and self.k <= TILE
        b_f32 = store.get_layer(lid, "ffn.gate.bias").float()
        b_centered = (b_f32 - b_f32.mean()).reshape(1, 1, 1, self.E).contiguous()
        self.bias_dev = _to_dev_rep(dev, b_centered, chips, dtype=ttnn.float32)
        if fast_router:
            path_in_use("STRATA_DS_FAST_ROUTER")
            from tt_strata.kernels.bh_group_router import pack_dense_bias_f32

            # Single fast_linear weight copy in DRAM serves both decode and prefill via local_linear.
            self.w_gate = tp4.replicated_fl_router_matrix(dev, store.get_layer(lid, "ffn.gate.weight"), chips, fmt="bf16")
            self.bias_dense = pack_dense_bias_f32(dev, b_centered.reshape(-1), chips)
        else:
            self.w_gate = tp4.replicated_matrix(dev, store.get_layer(lid, "ffn.gate.weight"), "bf16", chips)
            self.bias_dense = None

        self.shared_mlp = BlackholeSwiGLUClamped(
            dev,
            store.get_layer(lid, "ffn.shared_experts.w1.weight"),
            store.get_layer(lid, "ffn.shared_experts.w3.weight"),
            store.get_layer(lid, "ffn.shared_experts.w2.weight"),
            fmt="bfp8",
            swiglu_limit=self.limit,
            chips=chips,
            force_fl=fast_dense,
        )
        self.P = sm.pack_layer_from_mixed_store(
            dev,
            store.expert_prefix(lid),
            H=self.H,
            I=self.I,
            E=self.E,
            chips=chips,
            gu_ps=3,
            dn_cpb=10,
            act_mode="swiglu",
            alloc_inv_sxd=False,
        )

    def _route_npu(self, x_dev, real_n: int):
        import ttnn
        from tt_strata.kernels.bh_group_router import sigmoid_group_router_batched
        from . import bh_tp4_ops as tp4

        if real_n == 1 and self.bias_dense is not None:
            from tt_strata.kernels.bh_group_router import sigmoid_group_router_from_logits

            logits = tp4.local_linear(x_dev, self.w_gate, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
            ids_rm, w_rm = sigmoid_group_router_from_logits(
                logits,
                self.bias_dense,
                E=self.E,
                top_k=self.k,
                n_group=1,
                topk_group=1,
                routed_scaling_factor=self.scale,
                score_mode="sqrt_softplus",
            )
            ttnn.deallocate(logits)
            return ids_rm, w_rm

        logits = tp4.local_linear(x_dev, self.w_gate, "hifi4", out32=True)  # FP32 [1, 1, t_pad, 384]
        sp = ttnn.softplus(logits); ttnn.deallocate(logits)
        scores = ttnn.sqrt(sp); ttnn.deallocate(sp)
        biased = ttnn.add(scores, self.bias_dev)
        mc = ttnn.L1_MEMORY_CONFIG if real_n == 1 else ttnn.DRAM_MEMORY_CONFIG
        ids_rm, w_rm = sigmoid_group_router_batched(
            scores,
            biased,
            T=real_n,
            E=self.E,
            top_k=self.k,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=self.scale,
            memory_config=mc,
        )
        ttnn.deallocate(scores); ttnn.deallocate(biased)
        return ids_rm, w_rm

    def decode(self, x_row, *, reduce: bool = True):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        ids_d, w_d = self._route_npu(x_row, 1)
        yr_loc = sm.moe_layer_ep(
            x_row, self.P, ids_d, w_d, self.k, self.h128,
            swiglu_limit=self.limit, act_mode="swiglu", reduce=False, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(ids_d); ttnn.deallocate(w_d)
        ys_loc = self.shared_mlp.forward_partial(x_row, rows=1, out_mc=ttnn.L1_MEMORY_CONFIG)
        if not reduce:
            y_loc = ttnn.add(yr_loc, ys_loc, memory_config=sm.ccl_mem_cfg())
            ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
            return y_loc
        packed_ccl = (self.chips == 4) and _ds_packed_ccl()
        if packed_ccl:
            y_mc = ttnn.L1_MEMORY_CONFIG if (os.environ.get("STRATA_CCL_L1", "").strip() or "1") == "1" else ttnn.DRAM_MEMORY_CONFIG
            y_loc = ttnn.add(yr_loc, ys_loc, memory_config=y_mc)
            ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
            y = sm.reduce_sum_mesh(y_loc, self.chips, pack_row=True, num_links=2)
        else:
            y_loc = ttnn.add(yr_loc, ys_loc, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
            y = sm.reduce_sum_mesh(y_loc, self.chips) if self.chips > 1 else y_loc
        ccl_mode = os.environ.get("STRATA_CCL_MODE", "").strip().lower()
        used_reduce4 = (self.chips == 4) and (ccl_mode == "ag_r4" or (packed_ccl and not ccl_mode))
        if self.shared_mlp.megatron and not used_reduce4:
            from . import bh_tp4_ops as tp4
            if isinstance(self.shared_mlp.impl.w_down, tp4._FLWeight):
                y_mc_out = y.memory_config()
                y_rm = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(y)
                y = ttnn.to_layout(y_rm, ttnn.TILE_LAYOUT, memory_config=y_mc_out); ttnn.deallocate(y_rm)
        return y

    def prefill(self, x_tile, real_n: int):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels import strata_moe_prefill as smp

        t_pad = int(x_tile.shape[-2])
        real_n = max(real_n, 4)  # one row alone would need kernels of its own
        ids_rm, w_rm = self._route_npu(x_tile, t_pad)
        yr_loc = smp.moe_prefill_mckp_ep(
            x_tile, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.h128,
            gu_exp_cpb=3, swiglu_limit=self.limit, act_mode="swiglu", reduce=False,
        )
        ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
        ys_loc = self.shared_mlp.forward_partial(x_tile, rows=t_pad)
        y_loc = ttnn.add(yr_loc, ys_loc); ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
        y = sm.reduce_sum_mesh(y_loc, self.chips) if self.chips > 1 else y_loc
        return ops.rows(y, t_pad)


class DeepSeekV41StrataHost:
    TRACE_NAME = "dsv41_strata"

    @checks_uploads
    def __init__(
        self,
        store: DeepSeekV41Store,
        dev,
        *,
        chips: int = 4,
        max_seq: int = 4096,
        attn_fmt: str = "bfp8",
        engram_provider: HostMmapEngramProvider | None = None,
        max_layers: int | None = None,
        use_trace: bool = False,
        use_packed_embedding: bool = True,
    ):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from . import bh_tp4_ops as tp4

        self.store = store
        self.dev = dev
        self.chips = chips
        self.max_seq = max_seq
        _check_prompt_piece()
        self.cfg = store.cfg
        self.use_trace = use_trace
        self.H = int(self.cfg["hidden_size"])
        self.hc_mult = int(self.cfg["hc_mult"])
        self.hc_eps = float(self.cfg["hc_eps"])
        self.eps = float(self.cfg["rms_norm_eps"])
        self.vocab = int(self.cfg["vocab_size"])
        self.n_layers = min(int(self.cfg["num_hidden_layers"]), max_layers) if max_layers else int(self.cfg["num_hidden_layers"])
        self.engram_provider = engram_provider
        self.engram_lids = set(int(x) for x in self.cfg.get("engram_layer_ids", []))
        self.engram_idx_map = {int(lid): idx for idx, lid in enumerate(self.cfg.get("engram_layer_ids", []))}

        t0 = time.perf_counter()
        pair = getattr(store, "packed_embedding", None) if use_packed_embedding and self.H % 128 == 0 else None
        if pair is not None:
            self.embed_sharded = chips > 1 and self.vocab % chips == 0
            self.embed_part_v = self.vocab // chips if self.embed_sharded else self.vocab
            self.packed_embedding = PackedEmbedding(dev, pair, chips=chips, shard_dim=0 if self.embed_sharded else None)
        else:
            self.packed_embedding = None
            ew_full = store.get_global("embed.weight").to(torch.bfloat16).contiguous()
            self.embed_sharded = chips > 1 and ew_full.shape[0] % chips == 0
            self.embed_part_v = ew_full.shape[0] // chips if self.embed_sharded else ew_full.shape[0]
            mapper = {"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=0)} if self.embed_sharded else tp4.rep_kw(dev, chips)
            self.embed_w = ttnn.as_tensor(
                ew_full, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, **mapper,
            )
            del ew_full
        self.pieces = PIECES if self.packed_embedding is not None else BF16_PIECES
        self.final_norm_w = ops.norm_weight(dev, store.get_global("norm.weight"), offset=0.0)
        hw = store.get_global("head.weight").to(torch.bfloat16)
        v_pad = ((self.vocab + chips * TILE - 1) // (chips * TILE)) * (chips * TILE)
        if hw.shape[0] < v_pad:
            hw = torch.cat([hw, torch.zeros((v_pad - hw.shape[0], hw.shape[1]), dtype=hw.dtype)], dim=0).contiguous()
        loc = v_pad // max(chips, 1)
        fl_lm = (
            tp4._pack_fl_ranks(
                dev,
                [hw[r * loc : (r + 1) * loc] for r in range(max(chips, 1))],
                "bfp8",
                chips,
                replicated=(chips <= 1),
                sharded_col=(chips > 1),
                force=True,
            )
            if tp4._use_fl()
            else None
        )
        self.lm_head = fl_lm if fl_lm is not None else tp4.sharded_col_lm_head(dev, hw, "bfp8", chips)
        self.v_loc = loc
        del hw

        # Constant identity pre_mix for decode [1,1,1,4] = [1,0,0,0]
        id_dec = torch.zeros((1, 1, 1, self.hc_mult), dtype=torch.bfloat16)
        id_dec[0, 0, 0, 0] = 1.0
        self.id_pre_dec = _to_dev_rep(dev, id_dec, chips)

        self.h128 = sm.fwht128_matrix(dev)
        self.j64 = _make_j64_dev(dev, chips, int(self.cfg["qk_rope_head_dim"]))
        self.rope_dev = _build_dsv41_rope_dev(dev, chips, self.cfg, max_seq)

        self.layers = []
        for lid in range(self.n_layers):
            eng = BlackholeEngram(dev, chips, store, lid, fmt=attn_fmt) if (lid in self.engram_lids and engram_provider is not None) else None
            mhc_attn = BlackholePipelinedMHC(
                dev, chips,
                store.get_layer(lid, "hc_attn_fn"),
                store.get_layer(lid, "hc_attn_base"),
                store.get_layer(lid, "hc_attn_scale"),
                hc_mult=self.hc_mult, iters=int(self.cfg["hc_sinkhorn_iters"]),
                hc_eps=self.hc_eps, rms_eps=self.eps,
            )
            mhc_ffn = BlackholePipelinedMHC(
                dev, chips,
                store.get_layer(lid, "hc_ffn_fn"),
                store.get_layer(lid, "hc_ffn_base"),
                store.get_layer(lid, "hc_ffn_scale"),
                hc_mult=self.hc_mult, iters=int(self.cfg["hc_sinkhorn_iters"]),
                hc_eps=self.hc_eps, rms_eps=self.eps,
            )
            attn_nw = ops.norm_weight(dev, store.get_layer(lid, "attn_norm.weight"), offset=0.0)
            ffn_nw = ops.norm_weight(dev, store.get_layer(lid, "ffn_norm.weight"), offset=0.0)
            attn = BlackholeDeepSeekV41Attention(
                dev, chips, store, lid, max_seq=max_seq, rope_dev=self.rope_dev, j64=self.j64,
                attn_fmt=attn_fmt, trace_decode=use_trace,
            )
            moe = BlackholeDeepSeekV41MoE(dev, chips, store, lid, self.h128)
            self.layers.append((eng, mhc_attn, attn_nw, attn, mhc_ffn, ffn_nw, moe))
            if (lid + 1) % 8 == 0 or (lid + 1) == self.n_layers:
                print(f"[dsv41_strata] Loaded L{lid+1:02d}/{self.n_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

        from tt_strata.kernels.v2.trit import report_model

        report_model("DeepSeek-V4.1-Flash", (moe.P for *_, moe in self.layers))

        rates = {attn.comp_ratio: attn.max_comp for _, _, _, attn, _, _, _ in self.layers if attn.is_kv_src}
        self._decode_trace = CompressedDecode(
            self, window=int(self.cfg["sliding_window"]), width=int(self.cfg["head_dim"]), rates=rates,
        )

    def _prepare_decode(self):
        for _, _, _, attn, _, _, _ in self.layers:
            prepare_tables(attn, attn.comp_ratio if attn.is_kv_src else 0, piece=self.pieces[-1])
            if attn.is_kv_src and attn.comp_ratio > 1:
                attn.decode_tail = CompressedTail(attn, attn.comp_ratio, attn.D)

    def _release_decode(self):
        for _, _, _, attn, _, _, _ in self.layers:
            if attn.decode_tail is not None:
                attn.decode_tail.release()
                attn.decode_tail = None

    def _write_decode_token(self, inputs, tok, pos):
        ids, mask = self._embedding_inputs([tok])
        inputs.ids = inputs.put("token", ids, sharded=self.embed_sharded)
        inputs.embed_mask = None if mask is None else inputs.put("embedding mask", mask, tiled=True, sharded=True)
        inputs.engrams = {}
        if self.engram_provider is not None:
            hashes = self.engram_provider.compute_hashes([tok], pos)
            for lid, (eng, *_) in enumerate(self.layers):
                if eng is not None:
                    rows = self.engram_provider.lookup_rows_bf16(lid, hashes[:, self.engram_idx_map[lid], :], 1)
                    inputs.engrams[lid] = inputs.put(("engram", lid), rows)

    def reset(self) -> None:
        for _, _, _, attn, _, _, _ in self.layers:
            attn.reset()

    def _head_output(self, h_last):
        import ttnn
        from . import bh_tp4_ops as tp4

        hn = tp4.fast_rms_norm(h_last, self.final_norm_w, self.eps); ttnn.deallocate(h_last)
        return head_output(self, hn)

    def _lm_head_argmax(self, h_last):
        output = self._head_output(h_last)
        try:
            return read_head(self, *output)
        finally:
            free_head(output)

    def _embedding_inputs(self, ids_pad):
        if not self.embed_sharded:
            return torch.tensor([ids_pad], dtype=torch.uint32), None
        t_pad, pv = len(ids_pad), self.embed_part_v
        ids_t = torch.tensor(ids_pad, dtype=torch.int64)
        loc_ids = torch.zeros((self.chips, t_pad), dtype=torch.int32)
        masks = torch.zeros((self.chips, 1, t_pad, 1), dtype=torch.bfloat16)
        for r in range(self.chips):
            lo, hi = r * pv, (r + 1) * pv
            ok = (ids_t >= lo) & (ids_t < hi)
            loc_ids[r] = torch.where(ok, ids_t - lo, torch.zeros_like(ids_t)).to(torch.int32)
            masks[r, 0, :, 0] = ok.to(torch.bfloat16)
        return loc_ids.to(torch.uint32), masks

    def _embedding(self, ids, mask):
        import ttnn
        from . import bh_tp4_ops as tp4

        if self.packed_embedding is not None:
            emb = self.packed_embedding.lookup(ids)
        else:
            emb = ttnn.unsqueeze_to_4D(ttnn.embedding(ids, self.embed_w, layout=ttnn.TILE_LAYOUT))
        if mask is None:
            return emb
        masked = ttnn.multiply(emb, mask); ttnn.deallocate(emb)
        return tp4.reduce_sum_mesh(masked, self.chips)

    def _embed_tokens_npu(self, ids_pad: list[int]):
        """Embedding lookup, row sharded across the mesh when the vocabulary divides evenly."""
        import ttnn

        ids, mask = self._embedding_inputs(ids_pad)
        if mask is None:
            tok = _to_dev_rep(self.dev, ids, self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            mask_dev = None
        else:
            kw = dict(device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0))
            tok = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, **kw)
            mask_dev = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, **kw)
        out = self._embedding(tok, mask_dev)
        ttnn.deallocate(tok)
        if mask_dev is not None:
            ttnn.deallocate(mask_dev)
        return out

    def warm_up_steps(self, *, record=True):
        if self._decode_trace.inputs:
            yield "releasing the previous decode traces", self._decode_trace.release
        rates = (rate for rate, _ in self._decode_trace.rates)
        starts = {p for rate in rates for p in groups_starts(rate, self.max_seq)}
        steps = warm_up_steps(
            reset=self.reset, prefill=self._prefill, decode=self._decode_eager, limit=self.max_seq, vocab=self.vocab,
            starts=sorted(starts | {self.pieces[-1]}), lengths=self.pieces,
        )
        yield from self._decode_trace.warm_eager(steps)
        if self.use_trace and not self._decode_trace._trace_failed:
            # Only the fixed step has the fused attention, and its rounding can turn a near tie. The trace is compared
            # with the same step run directly then.
            fused = os.environ.get("STRATA_DS_FUSED_ATTN", "0") == "1"
            yield "preparing the decode traces", lambda: self._decode_trace.warm(
                prefill=self._prefill, reset=self.reset, record=record,
                eager=self._decode_trace.run if fused else self._decode_eager,
            )

    def _prefill(self, token_ids: list[int]) -> int:
        self._decode_trace.begin_prompt()
        *earlier, (start, _, rows) = prompt_pieces(len(token_ids), self.max_seq, self.pieces)
        for first, count, piece_rows in earlier:
            self._prefill_step(token_ids[first:first + count], first, piece_rows, last=False)
        token = self._prefill_step(token_ids[start:], start, rows)
        for _, _, _, attn, _, _, _ in self.layers:
            if attn.decode_tail is not None:
                attn.decode_tail.seed(attn._tail_kv, attn._tail_g, len(token_ids))
        return token

    def _prefill_step(self, token_ids: list[int], start_pos: int, t_pad: int, *, last: bool = True) -> int | None:
        """Run one piece of a prompt through the layers. The caches carry over to the next piece."""
        import ttnn
        from . import bh_tp4_ops as tp4

        real_n = len(token_ids)
        hashes = self.engram_provider.compute_hashes(token_ids, start_pos) if self.engram_provider is not None else None

        ids_pad = list(token_ids) + [0] * (t_pad - real_n)
        h0 = self._embed_tokens_npu(ids_pad)
        streams = tuple(h0 if c == 0 else ttnn.clone(h0) for c in range(self.hc_mult))

        id_pre_b = torch.zeros((self.hc_mult, 1, t_pad, 1), dtype=torch.bfloat16)
        id_pre_b[0, :, :, :] = 1.0
        pre_mix = _to_dev_rep(self.dev, id_pre_b, self.chips)
        shared = SharedKVState()

        for lid, (eng, mhc_attn, attn_nw, attn, mhc_ffn, ffn_nw, moe) in enumerate(self.layers):
            if eng is not None and hashes is not None:
                e_rows = self.engram_provider.lookup_rows_bf16(lid, hashes[:, self.engram_idx_map[lid], :], t_pad)
                e_dev = _to_dev_rep(self.dev, e_rows, self.chips)
                streams = eng.forward_batch(streams, e_dev)
                ttnn.deallocate(e_dev)

            mhc_out_a = mhc_attn.compute_mixes_batch(streams)
            x_a = mhc_attn.collapse_with_batch(streams, pre_mix)
            ttnn.deallocate(pre_mix)
            x_an = tp4.fast_rms_norm(x_a, attn_nw, self.eps); ttnn.deallocate(x_a)
            ao = attn.forward(x_an, real_n, start_pos, shared); ttnn.deallocate(x_an)
            attn_pre = ttnn.slice(mhc_out_a, [0, 0, 0, 0], [self.hc_mult, 1, t_pad, 1])
            streams = mhc_attn.inject_batch(streams, ao, mhc_out_a)

            mhc_out_f = mhc_ffn.compute_mixes_batch(streams)
            x_f = mhc_ffn.collapse_with_batch(streams, attn_pre)
            ttnn.deallocate(attn_pre)
            x_fn = tp4.fast_rms_norm(x_f, ffn_nw, self.eps); ttnn.deallocate(x_f)
            fo = moe.prefill(x_fn, real_n); ttnn.deallocate(x_fn)
            pre_mix = ttnn.slice(mhc_out_f, [0, 0, 0, 0], [self.hc_mult, 1, t_pad, 1])
            streams = mhc_ffn.inject_batch(streams, fo, mhc_out_f)

        if shared.comp_mask_dev is not None:
            ttnn.deallocate(shared.comp_mask_dev)

        if not last:
            for t in (pre_mix, *streams):
                ttnn.deallocate(t)
            return None
        # Final pipelined collapse -> take last real token -> norm + lm_head
        h_fin = self.layers[-1][4].collapse_with_batch(streams, pre_mix)
        ttnn.deallocate(pre_mix)
        for s in streams:
            ttnn.deallocate(s)
        return self._lm_head_argmax(one_row(h_fin, real_n - 1))

    def _decode_layers(self, h0, pos, *, hashes=None, decode=None):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        h0_rm = ttnn.to_layout(h0, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(h0)
        h4_rm = ttnn.concat([h0_rm] * self.hc_mult, dim=2); ttnn.deallocate(h0_rm)
        hyper = ttnn.to_layout(h4_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(h4_rm)

        pre_mix = self.id_pre_dec
        own_pre = False
        shared = SharedKVState()
        fuse_r4 = (
            self.chips == 4
            and bool(self.layers)
            and self.layers[0][1].use_fast_aux
            and os.environ.get("STRATA_FUSED_MHC_R4", "1") == "1"
            and os.environ.get("STRATA_CCL_MODE", "").strip().lower() == "ag_r4"
        )

        for lid, (eng, mhc_attn, attn_nw, attn, mhc_ffn, ffn_nw, moe) in enumerate(self.layers):
            if eng is not None:
                if decode is not None:
                    e_dev = ttnn.to_layout(decode.engrams[lid], ttnn.TILE_LAYOUT)
                else:
                    e_rows = self.engram_provider.lookup_rows_bf16(lid, hashes[:, self.engram_idx_map[lid], :], 1)
                    e_dev = _to_dev_rep(self.dev, e_rows, self.chips)
                hyper = eng.forward_decode(hyper, e_dev)
                ttnn.deallocate(e_dev)

            attn_pre, post_a, comb_a = mhc_attn.compute_mixes_decode(hyper)
            x_a = mhc_attn.collapse_with_decode(hyper, pre_mix)
            if own_pre:
                ttnn.deallocate(pre_mix)
            x_an = tp4.fast_rms_norm(x_a, attn_nw, self.eps); ttnn.deallocate(x_a)
            ao = attn.forward(ops.rows(x_an, 1), 1, pos, shared, decode=decode, reduce=not fuse_r4); ttnn.deallocate(x_an)
            if fuse_r4:
                hyper = mhc_attn.gather_inject_reduce4_decode(hyper, ao, post_a, comb_a)
            else:
                hyper = mhc_attn.inject_decode(hyper, ao, post_a, comb_a)

            ffn_pre, post_f, comb_f = mhc_ffn.compute_mixes_decode(hyper)
            x_f = mhc_ffn.collapse_with_decode(hyper, attn_pre)
            ttnn.deallocate(attn_pre)
            x_fn = tp4.fast_rms_norm(x_f, ffn_nw, self.eps); ttnn.deallocate(x_f)
            fo = moe.decode(x_fn, reduce=not fuse_r4); ttnn.deallocate(x_fn)
            if fuse_r4:
                hyper = mhc_ffn.gather_inject_reduce4_decode(hyper, fo, post_f, comb_f)
            else:
                hyper = mhc_ffn.inject_decode(hyper, fo, post_f, comb_f)
            pre_mix = ffn_pre
            own_pre = True

        if shared.comp_mask_dev is not None:
            ttnn.deallocate(shared.comp_mask_dev)

        h_fin = self.layers[-1][4].collapse_with_decode(hyper, pre_mix)
        ttnn.deallocate(hyper)
        if own_pre:
            ttnn.deallocate(pre_mix)
        return h_fin

    def _decode_eager(self, tok_id, pos):
        hashes = self.engram_provider.compute_hashes([tok_id], pos) if self.engram_provider is not None else None
        return self._lm_head_argmax(self._decode_layers(self._embed_tokens_npu([tok_id]), pos, hashes=hashes))

    def _decode_body(self, inputs):
        h0 = self._embedding(inputs.ids, inputs.embed_mask)
        return self._head_output(self._decode_layers(h0, 0, decode=inputs))

    def _decode_step(self, tok_id: int, pos: int) -> int:
        return self._decode_trace.step(tok_id, pos, self._decode_eager)

    def generate(self, prompt_ids: list[int], *, max_new: int = 128, stop_ids: set[int] | None = None) -> tuple[list[int], dict]:
        import ttnn

        max_new = completion_budget(len(prompt_ids), self.max_seq, max_new)
        self.reset()
        t0 = time.perf_counter()
        nxt = self._prefill(prompt_ids)
        ttnn.synchronize_device(self.dev)
        t_pp = time.perf_counter() - t0

        out = [nxt]
        stops = stop_ids or set()
        before = self._decode_trace._trace_replays
        t_dec0 = time.perf_counter()
        pos = len(prompt_ids)
        while len(out) < max_new:
            if nxt in stops or pos >= self.max_seq or server_stop.requested():
                break
            nxt = self._decode_step(nxt, pos)
            out.append(nxt)
            pos += 1
        ttnn.synchronize_device(self.dev)
        t_dec = time.perf_counter() - t_dec0
        n_dec = max(0, len(out) - 1)
        return out, {
            "prompt_tokens": len(prompt_ids),
            "gen_tokens": len(out),
            "ttft_s": round(t_pp, 3),
            "pp_tok_s": round(len(prompt_ids) / max(t_pp, 1e-6), 2),
            "tg_tok_s": round(n_dec / max(t_dec, 1e-6), 2) if n_dec > 0 else 0.0,
            "dec_s": round(t_dec, 3),
            **self._decode_trace.stats(before),
        }


def _sample_hwmon_w() -> dict[int, float]:
    out = {}
    base = Path("/sys/class/hwmon")
    if not base.is_dir():
        return out
    idx = 0
    for d in sorted(base.iterdir()):
        nm = (d / "name").read_text().strip() if (d / "name").is_file() else ""
        if "tenstorrent" in nm.lower() or "blackhole" in nm.lower():
            pf = d / "power1_input"
            if pf.is_file():
                try:
                    out[idx] = int(pf.read_text().strip()) / 1e6
                    idx += 1
                except Exception:
                    pass
    return out


class _PowerSampler:
    def __init__(self, interval_s: float = 0.25):
        self.interval = interval_s
        self._stop = threading.Event()
        self._samples: list[dict[int, float]] = []
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            s = _sample_hwmon_w()
            if s:
                self._samples.append(s)
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._th.start()

    def stop(self, elapsed_s: float, n_tokens: int) -> dict:
        self._stop.set()
        self._th.join(timeout=2.0)
        if not self._samples:
            return {"samples": 0, "total_w": 0.0, "energy_j_per_tok": 0.0, "per_chip_w": {}}
        keys = sorted({k for s in self._samples for k in s})
        per = {k: round(sum(s.get(k, 0.0) for s in self._samples) / len(self._samples), 2) for k in keys}
        tot = round(sum(per.values()), 2)
        return {
            "samples": len(self._samples),
            "per_chip_w": per,
            "total_w": tot,
            "energy_j_per_tok": round((tot * elapsed_s) / max(n_tokens, 1), 3),
        }


def _serve_openai(host_runner: DeepSeekV41StrataHost, tok, model_name: str, host: str, port: int) -> None:
    from jinja2 import TemplateError

    lock = threading.Lock()
    stop_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    reply = NativeChatReply(tok)
    request_errors = (*REQUEST_ERRORS, AttributeError, IndexError, TemplateError)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, obj: dict):
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok", "model": model_name})
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            try:
                req = read_request(self.rfile, self.headers.get("Content-Length"))
                msgs = request_messages(req, default_prompt="Hello")
                max_new = request_max_tokens(req, 128)
                tools = req.get("tools")
                functions = validate_tools(tools)
                options = template_options(req)
                effort = request_effort(req, options, ("none", "minimal", "low", "medium", "high", "xhigh", "max"), numeric=True)
                thinking = request_thinking(req, options, default=effort not in (None, "none"))
                pids = _encode_chat(tok, msgs, tools=tools, enable_thinking=thinking, reasoning_effort=effort)
                max_new = completion_budget(len(pids), host_runner.max_seq, max_new)
            except request_errors as exc:
                return self._send(400, {"error": str(exc)})
            with self.server.trace_request(lock, DecodeTraceError, release=host_runner._decode_trace.forget) as ready:
                if ready:
                    out_ids, stats = host_runner.generate(pids, max_new=max_new, stop_ids=stop_ids)
            if not ready:
                return self._send(503, {"error": "decoder unavailable"})
            message, finish = reply.parse(out_ids, stop_ids, functions, thinking_open=pids[-1] == reply.think_start)
            return self._send(200, {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "model": model_name,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": stats["prompt_tokens"], "completion_tokens": stats["gen_tokens"], "total_tokens": stats["prompt_tokens"] + stats["gen_tokens"]},
                "x_tt_stats": stats,
            })

    srv = server_stop.TraceThreadingHTTPServer((host, port), Handler)
    print(f"[dsv41_strata] Serving {model_name} on http://{host}:{port}", flush=True)
    server_stop.serve(srv, lock)


def main() -> None:
    os.environ.setdefault("STRATA_FAST_LINEAR", "1")
    os.environ.setdefault("STRATA_FAST_RMSNORM", "1")
    os.environ.setdefault("STRATA_FAST_HEAD", "1")
    os.environ.setdefault("STRATA_CCL_MODE", "ag_r4")
    os.environ.setdefault("STRATA_CCL_L1", "1")
    if _ds_packed_ccl():
        os.environ.setdefault("STRATA_PACK_DECODE_CCL", "1")
    from . import bh_tp4_ops as tp4

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--engram-dir", type=Path, default=None)
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--bf16-embedding", action="store_true")
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-out", type=Path, default=None)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--model-name", default="DeepSeek-V4.1-Flash-1214-Strata")
    args = ap.parse_args()
    try:
        _check_prompt_piece()
    except ValueError as exc:
        ap.error(str(exc))

    from jinja2 import TemplateError

    try:
        tok = _load_chat_tokenizer(args.store)
    except (OSError, TypeError, ValueError, TemplateError) as exc:
        ap.error(f"Cannot load the DeepSeek-V4.1 tokenizer or chat template from {args.store}: {exc}")
    store = DeepSeekV41Store(args.store)
    if not args.bf16_embedding:
        _ = store.packed_embedding
    stop_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    engram_prov = HostMmapEngramProvider(store.cfg, tok, args.engram_dir, max_seq=args.max_seq) if args.engram_dir else None

    server_stop.exit_on_sigterm()

    def load(dev, trace):
        return DeepSeekV41StrataHost(
            store, dev, chips=args.chips, max_seq=args.max_seq, engram_provider=engram_prov,
            max_layers=args.max_layers, use_trace=trace, use_packed_embedding=not args.bf16_embedding,
        )

    def open_device(region):
        return tp4.open_mesh(chips=args.chips, trace_region_size=region)

    with ExitStack() as stack:
        if engram_prov is not None:
            stack.callback(engram_prov.close)
        runner = stack.enter_context(warmed_model(
            load, open_device, chips=args.chips, trace_region=96 << 20, requested=not args.no_trace, warm=args.serve,
        ))
        if args.serve:
            _serve_openai(runner, tok, args.model_name, args.host, args.port)
            return
        if args.prompt is not None:
            pids = _encode_chat(tok, [{"role": "user", "content": args.prompt}])
            out_ids, stats = runner.generate(pids, max_new=args.max_new, stop_ids=stop_ids)
            print("=== OUTPUT ===\n" + tok.decode(out_ids, skip_special_tokens=True))
            print("=== STATS ===\n" + json.dumps(stats, indent=2), flush=True)
            return
        if args.bench:
            # 1. Warmup short + pp512
            t_w0 = time.perf_counter()
            runner.generate(_encode_chat(tok, [{"role": "user", "content": "Hi"}]), max_new=4, stop_ids=stop_ids)
            print(f"[dsv41_strata] Warmup 4-tok done ({time.perf_counter()-t_w0:.1f}s)", flush=True)
            filler = _encode_chat(tok, [{"role": "user", "content": ("Explain the history of computing. " * 120)}])[:512]
            t_w1 = time.perf_counter()
            runner.generate(filler, max_new=2, stop_ids=set())
            print(f"[dsv41_strata] Warmup pp512 done ({time.perf_counter()-t_w1:.1f}s)", flush=True)

            # 2. Measured pp512 + tg128 with 4 Hz hwmon power
            ps = _PowerSampler(0.25)
            ps.start()
            t_b0 = time.perf_counter()
            _, st = runner.generate(filler, max_new=128, stop_ids=set())
            pwr = ps.stop(time.perf_counter() - t_b0, 128)
            print(f"[dsv41_strata] Bench pp512+tg128 done: {st} | {pwr}", flush=True)

            # 3. DRAM usage
            import ttnn
            dram = {}
            try:
                view = ttnn.get_memory_view(runner.dev, ttnn.BufferType.DRAM)
                banks = int(runner.dev.dram_grid_size().x * runner.dev.dram_grid_size().y)
                dram = {
                    "banks": banks,
                    "allocated_gib": round((view.total_bytes_allocated_per_bank * banks) / (1024 ** 3), 3),
                    "free_gib": round((view.total_bytes_free_per_bank * banks) / (1024 ** 3), 3),
                }
            except Exception as e:
                dram = {"error": str(e)}

            # 4. ans7 greedy checks
            checks = []
            for name, q, expects in ANS7:
                oids, _ = runner.generate(_encode_chat(tok, [{"role": "user", "content": q}], enable_thinking=False), max_new=64, stop_ids=stop_ids)
                rep = tok.decode(oids, skip_special_tokens=True).strip()
                ok = any(e in rep.lower() for e in expects)
                checks.append({"name": name, "pass": ok, "reply": rep[:160]})
                print(f"[dsv41_strata] ans7 {name}: {'PASS' if ok else 'FAIL'} -> {rep[:80]!r}", flush=True)

            rec = {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "revision": "1589ebaad349",
                "codec": store.codec,
                "chips": args.chips,
                "engram_enabled": engram_prov is not None,
                "bench_pp512_tg128": st,
                "power": pwr,
                "dram": dram,
                "ans7": f"{sum(1 for c in checks if c['pass'])}/{len(checks)}",
                "checks": checks,
            }
            print(json.dumps(rec, indent=2), flush=True)
            if args.bench_out:
                args.bench_out.parent.mkdir(parents=True, exist_ok=True)
                args.bench_out.write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
