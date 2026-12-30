#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 52-block 4-chip Blackhole TP4+EP4 / TP4_I Strata runner for Mistral Large 5 (NemoChonk-Flash-422B).

100% on-NPU compute across 4x Tenstorrent Blackhole p300c (`1x4 FABRIC_1D_RING`):
  - Embedding lookup (row-parallel/sharded dim=-1 + all_gather)
  - 3-stream WideResidualConnection (static learned read/write/retention, max_forget=0.1)
  - 40x Gated DeltaProduct (GDP: 40H -> 10H/chip, U=3 Householder, Dk=128, Dv=64, k=4 conv1d+silu)
  - 12x NoPE Sparse MQA (DSA: 32H -> 8H/chip, 1 KV head, hd=256) + Lightning Indexer (topk=2048)
  - 4x Dense ClampedReLU^2 FFN + 36x Shortcut Latent MoE (512 experts, top-10, logit-bias router,
    1 x I_loc=1792 Strata S2_K/S3_K TP4_I width-sharded slice per chip or 4 x I_sub=1792 EP4 slices, act_mode="clamped_relu2", limit=16.0)
  - WideResidualReadout + final RMSNorm + sharded LM head (262,144 vocab) + argmax
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import groupby
import json
import math
import os
from pathlib import Path
import statistics
import struct
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tt_strata.kernels.upload_check import checks_uploads
from tt_strata.kernels import ccl, mckp_dispatch
from ..kernels.host_memory import WeightsFile
from . import paths as _paths, server_stop, server_warmup
from .chat_requests import (
    REQUEST_ERRORS, TEXT_PARTS, completion_budget, developer_as_system, order_tool_results, read_request,
    request_effort, request_max_tokens, request_messages, template_options, tool_arguments, validate_tools,
)
from .decode_options import enable_measured
from .nemochonk_memory import (
    ContextLimitError,
    check_ep1_context,
    ep1_layout_paths,
    validate_decode_position,
    validate_expert_sharding,
    validate_max_seq,
    validate_prompt_length,
    validate_prompt_piece,
    validate_strata_profile,
)
from .openai_chat import openai_tool_call
from .prompt_pieces import later_piece_mask, one_row, prompt_lengths, prompt_pieces, warm_up_steps
from .trace_inputs import cached_decode_inputs
from .trace_stats import trace_stats

_paths.ensure_kernels_on_path()

from .bh_nemochonk import (
    BlackholeClampedReLU2MLP,
    BlackholeDSAMQA,
    BlackholeFlashStrataMoE,
    BlackholeGDP,
    BlackholeNanoLosslessMoE,
    BlackholeWideReadout,
    BlackholeWideResidual,
    TILE,
    _rep_kw,
)
from tt_strata.packers.pack_nemochonk_flash import parse_blocks
from tt_strata.packers.pack_nemochonk_nano import load_nano_ep4_layer


class TekkenV15Tokenizer:
    """Mistral Tekken v15 tokenizer that reads `tekken.json` directly. Needs the `regex` package."""

    def __init__(self, tekken_path: str | Path):
        data = json.loads(Path(tekken_path).read_text())
        cfg = data["config"]
        self.num_special = int(cfg["default_num_special_tokens"])
        self.vocab_size = int(cfg["default_vocab_size"])
        self.pattern_str = cfg["pattern"]
        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        for sp in data["special_tokens"]:
            rk = int(sp["rank"])
            s = str(sp["token_str"])
            self.special_id_to_str[rk] = s
            self.special_str_to_id[s] = rk

        self.id_to_bytes: dict[int, bytes] = {}
        self.bytes_to_rank: dict[bytes, int] = {}
        for entry in data["vocab"]:
            rk = int(entry["rank"])
            b = base64.b64decode(entry["token_bytes"])
            self.id_to_bytes[self.num_special + rk] = b
            self.bytes_to_rank[b] = rk

        self.bos_id = self.special_str_to_id.get("<s>", 1)
        self.eos_id = self.special_str_to_id.get("</s>", 2)
        self.inst_start = self.special_str_to_id.get("[INST]", 3)
        self.inst_end = self.special_str_to_id.get("[/INST]", 4)
        self.sys_start = self.special_str_to_id.get("[SYSTEM_PROMPT]", 17)
        self.sys_end = self.special_str_to_id.get("[/SYSTEM_PROMPT]", 18)
        self.think_start = self.special_str_to_id.get("[THINK]")
        self.think_end = self.special_str_to_id.get("[/THINK]")
        self.tool_calls_start = self.special_str_to_id.get("[TOOL_CALLS]")
        self.tool_args_start = self.special_str_to_id.get("[ARGS]")
        self.reasoning_settings = data.get("model_settings_builder", {}).get("reasoning_effort", {})

        # The standard `re` module cannot read this pattern (\p{L} classes), and any other split gives wrong tokens.
        try:
            import regex
        except ImportError as err:
            raise RuntimeError("the NemoChonk tokenizer needs the regex package: pip install regex") from err
        self._re = regex.compile(self.pattern_str)

    def _bpe_piece(self, piece: bytes) -> list[int]:
        if piece in self.bytes_to_rank:
            return [self.num_special + self.bytes_to_rank[piece]]
        parts = [bytes([b]) for b in piece]
        ranks_map = self.bytes_to_rank
        while len(parts) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                pair = parts[i] + parts[i + 1]
                rk = ranks_map.get(pair)
                if rk is not None and (best_rank is None or rk < best_rank):
                    best_rank = rk
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [self.num_special + ranks_map[p] for p in parts]

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for m in self._re.finditer(text):
            ids.extend(self._bpe_piece(m.group(0).encode("utf-8")))
        return ids

    def encode_chat(self, user_prompt: str, system_prompt: str | None = None) -> list[int]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.encode_messages(messages)

    @staticmethod
    def _message_chunks(message: dict) -> list[tuple[str, str, bool]]:
        content = message.get("content")
        role = message["role"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        elif content is None:
            content = []
        if not isinstance(content, list):
            raise ValueError("NemoChonk chat in this runner supports text messages")

        chunks = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("NemoChonk content must contain text or assistant thinking parts")
            kind = part.get("type")
            if kind in TEXT_PARTS and isinstance(part.get("text"), str):
                chunks.append(("text", part["text"], True))
            elif role == "assistant" and kind == "thinking" and isinstance(part.get("thinking"), str):
                closed = part.get("closed", True)
                if not isinstance(closed, bool):
                    raise ValueError("A thinking part's closed field must be a boolean")
                chunks.append((kind, part["thinking"], closed))
            else:
                raise ValueError("NemoChonk content must contain text or assistant thinking parts")
        if role == "assistant":
            thought = message.get("reasoning_content")
            alias = message.get("reasoning")
            if thought is not None and alias is not None and thought != alias:
                raise ValueError("reasoning_content and reasoning must match when both are supplied")
            thought = alias if thought is None else thought
            if thought is None and not message.get("content") and not message.get("tool_calls"):
                raise ValueError("NemoChonk assistant history needs text or thinking or tool calls")
            if thought is not None:
                if any(kind == "thinking" for kind, _, _ in chunks):
                    raise ValueError("Use either reasoning_content or thinking parts for an assistant message")
                chunks.insert(0, ("thinking", thought, True))
        return chunks

    def _encode_chat_group(self, messages, *, prefix: bool = False) -> list[int]:
        ids, pending = [], []

        def flush_text(*, strip_spaces=False):
            text = "".join(pending)
            ids.extend(self.encode(text.rstrip(" ") if strip_spaces else text))
            pending.clear()

        for message in messages:
            separator = "\n\n"
            for kind, value, closed in self._message_chunks(message):
                if kind == "thinking":
                    flush_text()
                    if self.think_start is None or self.think_end is None:
                        raise ValueError("The Tekken tokenizer is missing its thinking tokens")
                    ids.extend([self.think_start, *self.encode(value)])
                    if closed:
                        ids.append(self.think_end)
                elif value:
                    pending.append((separator if pending else "") + value)
                    separator = ""
        flush_text(strip_spaces=prefix and not ids)
        return ids

    @staticmethod
    def _validate_roles(messages: list[dict]) -> None:
        if not any(m.get("role") == "user" for m in messages):
            raise ValueError("NemoChonk chat needs a user message")
        final = messages[-1]
        if final.get("role") not in ("user", "tool") and not (final.get("role") == "assistant" and final.get("prefix")):
            raise ValueError("NemoChonk chat must end with a user message, tool result or assistant prefix")
        previous_role = None
        for index, message in enumerate(messages):
            role = message.get("role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported NemoChonk chat role {role!r}")
            if role == "system" and previous_role in ("assistant", "tool"):
                raise ValueError(f"A NemoChonk system message cannot follow an {previous_role} message")
            if role == "tool" and previous_role not in ("assistant", "tool"):
                raise ValueError("NemoChonk tool results must follow an assistant tool call")
            if role != "assistant" and message.get("tool_calls"):
                raise ValueError("Only a NemoChonk assistant message can contain tool calls")
            prefix = message.get("prefix")
            if prefix is not None and type(prefix) is not bool:
                raise ValueError("NemoChonk prefix must be a boolean")
            if prefix and (role != "assistant" or index != len(messages) - 1):
                raise ValueError("Only the final NemoChonk assistant message can be a prefix")
            previous_role = role

    def _tool_definitions(self, functions: dict[str, dict]) -> list[int]:
        if not functions:
            return []
        definitions = [
            {"type": "function", "function": {
                "name": name, "description": function.get("description") or "",
                "parameters": function.get("parameters") or {},
            }}
            for name, function in functions.items()
        ]
        return [self.special_str_to_id["[AVAILABLE_TOOLS]"],
                *self.encode(json.dumps(definitions, ensure_ascii=False)),
                self.special_str_to_id["[/AVAILABLE_TOOLS]"]]

    def _encode_tool_calls(self, messages: list[dict]) -> tuple[list[int], list[str]]:
        ids, call_ids = [], []
        for message in messages:
            for call in message.get("tool_calls") or []:
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id or call_id == "null" or call_id in call_ids:
                    raise ValueError("NemoChonk tool calls need distinct nonempty IDs")
                function = call.get("function", call)
                arguments = tool_arguments(function.get("arguments"), f"NemoChonk tool call {call_id!r} arguments")
                ids.extend([self.special_str_to_id["[TOOL_CALLS]"], *self.encode(function["name"]),
                            self.special_str_to_id["[ARGS]"], *self.encode(json.dumps(arguments, ensure_ascii=False))])
                call_ids.append(call_id)
        return ids, call_ids

    def _encode_tool_results(self, messages: list[dict], call_ids: list[str]) -> list[int]:
        result_ids = [message["tool_call_id"] for message in messages if message.get("tool_call_id") is not None]
        if len(messages) != len(call_ids) or len(set(result_ids)) != len(result_ids):
            raise ValueError("NemoChonk requires one tool result for each preceding tool call ID")
        ids = []
        for message in messages:
            ids.extend([self.special_str_to_id["[TOOL_RESULTS]"], *self._encode_chat_group([message]),
                        self.special_str_to_id["[/TOOL_RESULTS]"]])
        return ids

    def encode_messages(
        self, messages: list[dict], *, reasoning_effort: str | None = None, tools: list[dict] | None = None,
    ) -> list[int]:
        settings = self.reasoning_settings
        effort = settings.get("default") if reasoning_effort is None else reasoning_effort
        if effort is not None and effort not in settings.get("values", ()):
            raise ValueError(f"Unsupported NemoChonk reasoning_effort {effort!r}")
        functions = validate_tools(tools)
        messages = developer_as_system(messages)
        self._validate_roles(messages)
        messages = order_tool_results(messages, group_assistants=True)
        ids = [self.bos_id]
        first_user = True
        pending_calls = []
        for role, items in groupby(messages, key=lambda message: message.get("role")):
            group = list(items)
            if role == "tool":
                ids.extend(self._encode_tool_results(group, pending_calls))
                pending_calls = []
                continue
            if pending_calls:
                raise ValueError("NemoChonk tool calls must be followed by their results")
            if role == "system":
                for message in group:
                    ids.extend([self.sys_start, *self._encode_chat_group([message]), self.sys_end])
                continue
            if role == "user":
                if first_user:
                    ids.extend(self._tool_definitions(functions))
                    if effort is not None:
                        ids.extend([self.special_str_to_id["[MODEL_SETTINGS]"],
                                    *self.encode(json.dumps({"reasoning_effort": effort})),
                                    self.special_str_to_id["[/MODEL_SETTINGS]"]])
                ids.extend([self.inst_start, *self._encode_chat_group(group), self.inst_end])
                first_user = False
            else:
                prefix = group[-1].get("prefix") is True
                ids.extend(self._encode_chat_group(group, prefix=prefix))
                calls, pending_calls = self._encode_tool_calls(group)
                ids.extend(calls)
                if not prefix:
                    ids.append(self.eos_id)
        if pending_calls:
            raise ValueError("NemoChonk tool calls must be followed by their results")
        return ids

    def _decode_tool_calls(self, ids: list[int], functions: dict[str, dict]) -> tuple[list[dict], str]:
        offsets = [i for i, token in enumerate(ids) if token == self.tool_calls_start] + [len(ids)]
        calls, unregistered = [], []
        for start, stop in zip(offsets, offsets[1:]):
            block = ids[start + 1:stop]
            if self.tool_args_start not in block:
                if not functions:
                    unregistered.extend(ids[start:stop])
                continue
            separator = block.index(self.tool_args_start)
            name = self.decode(block[:separator])
            if name not in functions:
                unregistered.extend(ids[start:stop])
                continue
            raw = self.decode(block[separator + 1:])
            if not raw.strip():
                continue
            try:
                args = tool_arguments(raw, "NemoChonk tool arguments")
            except REQUEST_ERRORS:
                continue
            calls.append(openai_tool_call(name, args))
        return calls, self.decode(unregistered)

    def parse_chat(self, ids: list[int], *, functions: dict[str, dict] | None = None, thinking_open: bool = False) -> dict:
        reasoning, content = [], []
        target = reasoning if thinking_open else content
        calls = []
        unregistered = ""
        end = ids.index(self.eos_id) if self.eos_id in ids else len(ids)
        for i, token in enumerate(ids[:end]):
            if token == self.think_start:
                target = reasoning
            elif token == self.think_end:
                target = content
            elif token == self.tool_calls_start and target is content:
                calls, unregistered = self._decode_tool_calls(ids[i:end], functions or {})
                break
            else:
                target.append(token)
        message = {"role": "assistant", "content": self.decode(content, skip_special=True) + unregistered,
                   "reasoning_content": self.decode(reasoning, skip_special=True) or None}
        if calls:
            message["tool_calls"] = calls
        return message

    def decode(self, ids: list[int], *, skip_special: bool = False) -> str:
        out = bytearray()
        parts: list[str] = []
        for tid in ids:
            tid = int(tid)
            if tid < self.num_special:
                if out:
                    parts.append(out.decode("utf-8", errors="replace"))
                    out.clear()
                if not skip_special:
                    parts.append(self.special_id_to_str.get(tid, f"<SPECIAL_{tid}>"))
            else:
                b = self.id_to_bytes.get(tid)
                if b is not None:
                    out.extend(b)
        if out:
            parts.append(out.decode("utf-8", errors="replace"))
        return "".join(parts)


class NemoChonkStore:
    def __init__(self, store_dir: str | Path):
        self.root = Path(store_dir)
        self.params = json.loads((self.root / "params.json").read_text())
        self.blocks = parse_blocks(self.params)
        self._handles: dict[str, Any] = {}

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = WeightsFile(sp)
        return self._handles[sp]

    def get_global(self, key: str) -> torch.Tensor:
        return self._open(self.root / "dense/global.safetensors").get_tensor(key)

    def get_block(self, block_idx: int, key: str) -> torch.Tensor:
        return self._open(self.root / f"dense/block_{block_idx:02d}.safetensors").get_tensor(key)

    def expert_slice_prefix(self, sublayer: int, slice_idx: int) -> Path:
        return self.root / f"experts/layer_{sublayer:02d}_s{slice_idx}.mckp"

    def expert_tp4i_prefix(self, sublayer: int) -> Path:
        return self.root / f"experts/layer_{sublayer:02d}.mckp"

    def has_tp4i(self, sublayer: int) -> bool:
        pref = self.expert_tp4i_prefix(sublayer)
        return Path(f"{pref}.bh_tp4i.json").is_file() and Path(f"{pref}.bh_tp4i.bin").is_file()

    def has_nano_ep4(self, sublayer: int) -> bool:
        return (self.root / f"experts/layer_{sublayer:02d}_bfp8_ep4.json").is_file()


def _resolve_moe_mode(store: NemoChonkStore, moe_mode: str) -> str:
    if moe_mode != "auto":
        return moe_mode
    first_moe = next((b["mixer_idx"] for b in store.blocks if b["ffn_type"] == "moe"), None)
    return "nano_bfp8" if first_moe is not None and store.has_nano_ep4(first_moe) else "strata"


def _resolve_expert_sharding(expert_sharding: str | None, *, moe_mode: str = "", chips: int = 0) -> str:
    """The caller's choice, else STRATA_MOE_SHARDING, else tp4_i on four chips with Strata experts and ep everywhere else."""
    default = "tp4_i" if moe_mode == "strata" and chips == 4 else "ep"
    return expert_sharding or os.environ.get("STRATA_MOE_SHARDING", "").strip().lower() or default


class NemoChonkDecoderBlock:
    """One MistralLarge5 decoder block: WideResidual + (GDP or DSA) + optional (Dense or Shortcut Latent MoE)."""

    def __init__(self, host: "NemoChonkHost", spec: dict[str, Any]):
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

        st, dev, p = host.store, host.device, host.params
        bi = spec["block_idx"]
        mi = spec["mixer_idx"]
        fi = spec["ffn_idx"]
        self.block_idx = bi
        self.mixer_idx = mi
        self.mixer_type = spec["mixer_type"]
        self.ffn_type = spec["ffn_type"]
        self.eps = host.eps
        self.chips = host.chips
        self.flash_decode = host.flash_decode
        max_forget = float(p["residual"]["wide_residual"]["retention"]["max_forget"])

        def g(k: str) -> torch.Tensor:
            return st.get_block(bi, k)

        mp = f"layers.{mi}."
        self.attn_wr = BlackholeWideResidual(
            g(mp + "attention_connection.reader.read_logit"),
            g(mp + "attention_connection.writer.write_logit"),
            g(mp + "attention_connection.writer.discount.retention_logit"),
            max_forget=max_forget,
        )
        self.attn_norm = ops.norm_weight(dev, g(mp + "attention_norm.weight"), offset=0.0)

        # Precision policy per block (highest accuracy fitting 31.8 GiB/chip!)
        gdp_fmt = "bfp8" if (bi in host.bfp8_gdp_blocks) else host.gdp_default_fmt
        dsa_fmt = host.dsa_fmt
        dense_fmt = host.dense_fmt
        shared_fmt = "bfp8" if (bi in host.bfp8_shared_blocks) else host.shared_default_fmt
        latent_fmt = host.latent_fmt

        ap = mp + "attention."
        if self.mixer_type == "gdp":
            ga = p.get("gdp") or p["gated_delta_product"]
            self.mixer = BlackholeGDP(
                dev,
                self.chips,
                n_heads=int(ga["n_qk_heads"]),
                qk_hd=int(ga["qk_head_dim"]),
                v_hd=int(ga["v_head_dim"]),
                n_u=int(ga["num_householder"]),
                conv_k=int(ga["conv_kernel_size"]),
                decay_lower_bound=ga.get("decay", {}).get("lower_bound", -20.0),
                eps=self.eps,
                wq=g(ap + "wq.weight"),
                wk=g(ap + "wk.weight"),
                wv=g(ap + "wv.weight"),
                wo_gate=g(ap + "wo_gate.weight"),
                wo=g(ap + "wo.weight"),
                w_decay=g(ap + "w_decay.weight"),
                w_beta=g(ap + "w_beta.weight"),
                q_conv1d=g(ap + "q_conv1d.weight"),
                k_conv1d=g(ap + "k_conv1d.weight"),
                v_conv1d=g(ap + "v_conv1d.weight"),
                a_log=g(ap + "decay.A_log"),
                dt_bias=g(ap + "decay.dt_bias"),
                o_norm=g(ap + "o_norm.weight"),
                fmt=gdp_fmt,
            )
        else:
            dsa = p["dsa"]
            idx_kw = {}
            if spec["has_indexer"]:
                ip = ap + "indexer."
                idx_kw = {
                    "idx_heads": int(dsa["n_heads"]),
                    "idx_hd": int(dsa["head_dim"]),
                    "idx_eps": float(dsa.get("norm_eps", 1e-6)),
                    "idx_q_norm_w": g(ip + "q_input_norm.weight"),
                    "idx_q_norm_b": g(ip + "q_input_norm.bias"),
                    "idx_wq_b": g(ip + "wq_b.weight"),
                    "idx_wk": g(ip + "wk.weight"),
                    "idx_k_norm_w": g(ip + "k_norm.weight"),
                    "idx_k_norm_b": g(ip + "k_norm.bias"),
                    "idx_w_proj": g(ip + "weights_proj.weight"),
                }
            self.mixer = BlackholeDSAMQA(
                dev,
                self.chips,
                n_heads=int(p["n_heads"]),
                head_dim=int(p["head_dim"]),
                max_seq=host.max_seq,
                topk=int(dsa["topk"]),
                wq=g(ap + "wq.weight"),
                wk=g(ap + "wk.weight"),
                wv=g(ap + "wv.weight"),
                wo=g(ap + "wo.weight"),
                fmt=dsa_fmt,
                **idx_kw,
            )

        self.ffn_wr = None
        self.ffn_norm = None
        self.sc_readout = None
        self.sc_norm = None
        self.ffn = None

        if self.ffn_type == "dense":
            fp = f"layers.{fi}."
            self.ffn_wr = BlackholeWideResidual(
                g(fp + "ffn_connection.reader.read_logit"),
                g(fp + "ffn_connection.writer.write_logit"),
                g(fp + "ffn_connection.writer.discount.retention_logit"),
                max_forget=max_forget,
            )
            self.ffn_norm = ops.norm_weight(dev, g(fp + "ffn_norm.weight"), offset=0.0)
            self.ffn = BlackholeClampedReLU2MLP(
                dev,
                g(fp + "ffn.ffn.w1.weight"),
                g(fp + "ffn.ffn.w2.weight"),
                fmt=dense_fmt,
                clamp_scale=host.clamp_scale,
                chips=self.chips,
            )
        elif self.ffn_type == "moe":
            # Shortcut Latent MoE weights all live under layers.{mi}.*
            self.ffn_wr = BlackholeWideResidual(
                g(mp + "ffn_connection.reader.read_logit"),
                g(mp + "ffn_connection.writer.write_logit"),
                g(mp + "ffn_connection.writer.discount.retention_logit"),
                max_forget=max_forget,
            )
            self.ffn_norm = ops.norm_weight(dev, g(mp + "ffn_norm.weight"), offset=0.0)
            self.sc_readout = BlackholeWideReadout(g(mp + "shortcut_moe_reader.read_logit"))
            self.sc_norm = ops.norm_weight(dev, g(mp + "shortcut_moe_pre_norm.weight"), offset=0.0)

            moe_cfg = p["moe"]
            if host.moe_mode == "nano_bfp8":
                p_moe = load_nano_ep4_layer(dev, st.root, mi, chips=self.chips)
                self.ffn = BlackholeNanoLosslessMoE(
                    dev,
                    self.chips,
                    p_moe=p_moe,
                    rank_t=host.rank_t,
                    w_gate=g(mp + "gate.weight"),
                    router_biases=g(mp + "router_biases"),
                    w_routed_down=g(mp + "routed_expert_down_proj.weight"),
                    routed_norm_w=g(mp + "routed_expert_norm.weight"),
                    w_routed_up=g(mp + "routed_expert_up_proj.weight"),
                    w_shared_w1=g(mp + "shared_experts.w1.weight"),
                    w_shared_w2=g(mp + "shared_experts.w2.weight"),
                    top_k=int(moe_cfg["num_experts_per_tok"]),
                    routed_scale=float(moe_cfg.get("routed_scale", 3.16)),
                    bias_space=str(moe_cfg.get("router_bias_space", "score")),
                    clamp_scale=host.clamp_scale,
                    eps=self.eps,
                    trunk_fmt=latent_fmt,
                )
            else:
                H_lat = int(moe_cfg.get("expert_latent_dim", moe_cfg.get("latent_dim")))
                I_full = int(moe_cfg["expert_hidden_dim"])
                E_tot = int(moe_cfg["num_experts"])
                k = int(moe_cfg["num_experts_per_tok"])
                n_slices = 4
                I_sub = I_full // n_slices
                if host.expert_sharding == "tp4_i":
                    p_slices = [
                        sm.pack_layer_tp4i_from_mixed_store(
                            dev,
                            st.expert_tp4i_prefix(mi),
                            ep4_slice_prefixes=[st.expert_slice_prefix(mi, s) for s in range(n_slices)],
                            H=H_lat,
                            I_full=I_full,
                            E=E_tot,
                            chips=self.chips,
                            dn_cpb=6,
                            act_mode="clamped_relu2",
                            alloc_inv_sxd=False,
                        )
                    ]
                    if self.chips == 4 and (H_lat, I_full, E_tot, k) == (1536, 7168, 512, 10):
                        mckp_dispatch.configure(p_slices[0], "nemochonk_flash", selector=host._mckp_selector)
                else:
                    p_slices = [
                        sm.pack_layer_from_mixed_store(
                            dev,
                            st.expert_slice_prefix(mi, s),
                            H=H_lat,
                            I=I_sub,
                            E=E_tot,
                            chips=self.chips,
                            dn_cpb=6,
                            act_mode="clamped_relu2",
                            alloc_inv_sxd=False,
                        )
                        for s in range(n_slices)
                    ]
                self.ffn = BlackholeFlashStrataMoE(
                    dev,
                    self.chips,
                    h128=host.h128,
                    p_slices=p_slices,
                    w_gate=g(mp + "gate.weight"),
                    router_biases=g(mp + "router_biases"),
                    w_routed_down=g(mp + "routed_expert_down_proj.weight"),
                    routed_norm_w=g(mp + "routed_expert_norm.weight"),
                    w_routed_up=g(mp + "routed_expert_up_proj.weight"),
                    w_shared_w1=g(mp + "shared_experts.w1.weight"),
                    w_shared_w2=g(mp + "shared_experts.w2.weight"),
                    top_k=k,
                    routed_scale=float(moe_cfg.get("routed_scale", 3.16)),
                    bias_space=str(moe_cfg.get("router_bias_space", "logit")),
                    clamp_scale=host.clamp_scale,
                    eps=self.eps,
                    latent_fmt=latent_fmt,
                    shared_fmt=shared_fmt,
                    gu_exp_cpb=5,
                    sharding=host.expert_sharding,
                )

    def reset_state(self):
        if self.mixer_type == "gdp":
            self.mixer.reset_state()
        else:
            self.mixer.reset_cache()

    def prefill(self, streams: list, real_n: int, *, pos_start: int = 0, mask=None) -> list:
        import ttnn

        t_pad = int(streams[0].shape[-2])
        x_attn = self.attn_wr.read_normed(streams, self.attn_norm, self.eps)
        shortcut = self.sc_readout.read_normed(streams, self.sc_norm, self.eps) if self.ffn_type == "moe" else None

        if self.mixer_type == "gdp":
            y_attn = self.mixer.prefill(x_attn, real_n)  # its state carries over from the piece before
        else:
            y_attn = self.mixer.prefill(x_attn, real_n, pos_start=pos_start, mask=mask)
        ttnn.deallocate(x_attn)
        streams = self.attn_wr.write(streams, y_attn, dealloc_old=True)
        ttnn.deallocate(y_attn)

        if self.ffn_type == "dense":
            x_ffn = self.ffn_wr.read_normed(streams, self.ffn_norm, self.eps)
            y_ffn = self.ffn(x_ffn, rows=t_pad)
            ttnn.deallocate(x_ffn)
            streams = self.ffn_wr.write(streams, y_ffn, dealloc_old=True)
            ttnn.deallocate(y_ffn)
        elif self.ffn_type == "moe":
            x_ffn = self.ffn_wr.read_normed(streams, self.ffn_norm, self.eps)
            y_ffn = self.ffn.prefill(x_ffn, shortcut, real_n)
            ttnn.deallocate(x_ffn)
            ttnn.deallocate(shortcut)
            streams = self.ffn_wr.write(streams, y_ffn, dealloc_old=True)
            ttnn.deallocate(y_ffn)
        return streams

    def decode(self, streams: list, cur_pos, *, use_sparse_dsa: bool = False) -> list:
        import ttnn

        if self.ffn_type == "moe":
            x_attn, shortcut = self.attn_wr.read_normed_pair(
                streams, self.attn_norm, self.sc_readout, self.sc_norm, self.eps,
                flash_decode=self.flash_decode,
            )
        else:
            x_attn = self.attn_wr.read_normed(streams, self.attn_norm, self.eps, flash_decode=self.flash_decode)
            shortcut = None

        if self.mixer_type == "gdp":
            y_attn = self.mixer.decode(x_attn, flash_decode=self.flash_decode)
        else:
            y_attn = self.mixer.decode(
                x_attn, cur_pos, use_sparse=use_sparse_dsa, flash_decode=self.flash_decode,
            )
        ttnn.deallocate(x_attn)
        streams = self.attn_wr.write(streams, y_attn, dealloc_old=True)
        ttnn.deallocate(y_attn)

        if self.ffn_type == "dense":
            x_ffn = self.ffn_wr.read_normed(streams, self.ffn_norm, self.eps, flash_decode=self.flash_decode)
            y_ffn = self.ffn(x_ffn, rows=1, flash_decode=self.flash_decode)
            ttnn.deallocate(x_ffn)
            streams = self.ffn_wr.write(streams, y_ffn, dealloc_old=True)
            ttnn.deallocate(y_ffn)
        elif self.ffn_type == "moe":
            x_ffn = self.ffn_wr.read_normed(streams, self.ffn_norm, self.eps, flash_decode=self.flash_decode)
            if self.flash_decode:
                y_ffn = self.ffn.decode(x_ffn, shortcut, flash_decode=True)
            else:
                y_ffn = self.ffn.decode(x_ffn, shortcut)
            ttnn.deallocate(x_ffn)
            ttnn.deallocate(shortcut)
            streams = self.ffn_wr.write(streams, y_ffn, dealloc_old=True)
            ttnn.deallocate(y_ffn)
        return streams


class NemoChonkHost:
    @checks_uploads
    def __init__(
        self,
        store: NemoChonkStore,
        dev,
        *,
        chips: int = 4,
        max_seq: int = 4224,
        use_trace: bool = True,
        trunk_profile: str | None = None,
        moe_mode: str = "auto",
        expert_sharding: str | None = None,
        lm_head_fmt: str = "bfp8",
        bfp8_gdp_blocks: set[int] | None = None,
        bfp8_shared_blocks: set[int] | None = None,
        force_sparse_dsa: bool = False,
    ):
        self.store = store
        self.device = dev
        self.chips = int(chips)
        self.params = p = store.params
        self.dim = int(p["dim"])
        self.vocab = int(p["vocab_size"])
        self.eps = float(p["norm_eps"])
        self.clamp_scale = float(p.get("squared_relu_tanh_clamp_scale", 16.0))
        self.num_streams = int(p["residual"]["wide_residual"]["num_residuals"])
        self.dsa_topk = int(p["dsa"]["topk"])
        self.max_seq = int(max_seq)
        self.use_trace = bool(use_trace)
        self.force_sparse_dsa = bool(force_sparse_dsa)
        validate_max_seq(store, self.max_seq, force_sparse=self.force_sparse_dsa)

        self.moe_mode = _resolve_moe_mode(store, moe_mode)
        self.expert_sharding = _resolve_expert_sharding(expert_sharding, moe_mode=self.moe_mode, chips=self.chips)
        if self.moe_mode == "strata":
            validate_strata_profile(store, self.chips, self.max_seq, trunk_profile)
            self._mckp_selector = mckp_dispatch.ModeSelector("nemochonk_flash", self.expert_sharding, self.chips)
        validate_expert_sharding(store, self.chips, self.expert_sharding, self.moe_mode)
        validate_prompt_piece(store, self.chips, self.max_seq, trunk_profile, self.expert_sharding, self.moe_mode)
        moe = p.get("moe", {})
        latent_dim = moe.get("expert_latent_dim", moe.get("latent_dim", 0))
        self.flash_decode = (self.chips == 4 and self.moe_mode == "strata"
                             and self.dim == 5632 and int(latent_dim) == 1536)
        if self.flash_decode:
            enable_measured("nemochonk_flash", chips=self.chips)

        if trunk_profile is None:
            # EP1 Nano fits BFP8 shared experts. The BFP4 shared projections
            # in the smaller profiles accumulate enough error to fail logit parity.
            trunk_profile = "bfp8" if self.chips == 1 and self.moe_mode == "strata" else "balanced"

        if trunk_profile == "balanced":
            # ~3.33 GiB/chip trunk (dense FFNs, DSA, latent projs, lm_head all BFP8; embed & routers BF16)
            self.gdp_default_fmt = "bfp4"
            self.shared_default_fmt = "bfp4"
            self.dsa_fmt = "bfp8"
            self.dense_fmt = "bfp8"
            self.latent_fmt = "bfp8"
        elif trunk_profile == "gdp_bfp8":
            # ~4.20 GiB/chip trunk (ALL GDP, DSA, dense FFNs, latent projs, lm_head in BFP8; shared experts BFP4)
            self.gdp_default_fmt = "bfp8"
            self.shared_default_fmt = "bfp4"
            self.dsa_fmt = "bfp8"
            self.dense_fmt = "bfp8"
            self.latent_fmt = "bfp8"
        elif trunk_profile == "bf16":
            self.gdp_default_fmt = "bf16"
            self.shared_default_fmt = "bf16"
            self.dsa_fmt = "bf16"
            self.dense_fmt = "bf16"
            self.latent_fmt = "bf16"
        elif trunk_profile == "bfp8":
            self.gdp_default_fmt = "bfp8"
            self.shared_default_fmt = "bfp8"
            self.dsa_fmt = "bfp8"
            self.dense_fmt = "bfp8"
            self.latent_fmt = "bfp8"
        elif trunk_profile == "bfp4":
            self.gdp_default_fmt = "bfp4"
            self.shared_default_fmt = "bfp4"
            self.dsa_fmt = "bfp4"
            self.dense_fmt = "bfp4"
            self.latent_fmt = "bfp4"
        else:
            raise ValueError(f"Unknown trunk_profile={trunk_profile!r}")

        self.bfp8_gdp_blocks = set(bfp8_gdp_blocks or ())
        self.bfp8_shared_blocks = set(bfp8_shared_blocks or ())
        if self.chips == 1 and self.moe_mode == "strata":
            check_ep1_context(self, lm_head_fmt)

        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels.bh_ep_remap_ids import make_rank_tensor
        from . import bh_tp4_ops as tp4
        from .ling32_runner import dram_usage_summary

        self._traces: dict[bool, tuple[Any, list, Any]] = {}
        self._trace_failed = False
        self._trace_replays = 0
        self._fast_head_vloc = 0

        t0 = time.time()
        self.h128 = sm.fwht128_matrix(dev) if self.moe_mode == "strata" else None
        self.rank_t = make_rank_tensor(dev, chips) if (self.moe_mode == "nano_bfp8" and chips > 1) else None
        ew = store.get_global("tok_embeddings.weight").to(torch.bfloat16)
        self.embedding = ttnn.as_tensor(
            ew,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **({"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)} if chips > 1 else {}),
        )
        del ew
        self.final_readout = BlackholeWideReadout(store.get_global("wide_residual_readout.read_logit"))
        self.final_norm = ops.norm_weight(dev, store.get_global("norm.weight"), offset=0.0)
        lm_w = store.get_global("output.weight")
        self.lm_head = tp4.sharded_col_lm_head(dev, lm_w, lm_head_fmt, chips)
        del lm_w
        ttnn.synchronize_device(dev)
        print(
            f"  [NemoChonk globals moe={self.moe_mode} trunk={trunk_profile} lm_head={lm_head_fmt}] "
            f"loaded in {time.time() - t0:.1f}s | dram={dram_usage_summary(dev)}",
            flush=True,
        )

        self.blocks: list[NemoChonkDecoderBlock] = []
        for idx_b, spec in enumerate(store.blocks):
            blk = NemoChonkDecoderBlock(self, spec)
            self.blocks.append(blk)
            ttnn.synchronize_device(dev)
            if (idx_b + 1) % 6 == 0 or idx_b == len(store.blocks) - 1:
                print(
                    f"  [NemoChonk B{idx_b:02d}/{len(store.blocks) - 1:02d} {spec['mixer_type']}+{spec['ffn_type']}] "
                    f"({time.time() - t0:.1f}s) | dram={dram_usage_summary(dev)}",
                    flush=True,
                )
        self.load_seconds = time.time() - t0
        self.dram_summary = dram_usage_summary(dev)
        print(f"[NemoChonk READY] {len(self.blocks)} blocks loaded in {self.load_seconds:.1f}s | dram={self.dram_summary}", flush=True)

    def release_traces(self):
        import ttnn
        for key, (tid, ins, out) in list(self._traces.items()):
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
            for t in ins:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            if out is not None:
                try:
                    ttnn.deallocate(out)
                except Exception:
                    pass
        self._traces.clear()

    def reset_states(self):
        self.release_traces()
        for b in self.blocks:
            b.reset_state()

    def _make_ids(self, tokens: list[int], *, device: bool, rows: int = TILE):
        import ttnn
        pad_to = ((max(rows, len(tokens)) + TILE - 1) // TILE) * TILE
        t = torch.zeros((1, pad_to), dtype=torch.int32)
        t[0, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        return ttnn.from_torch(
            t,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **_rep_kw(self.device, self.chips),
        )

    def _make_pos(self, pos: int, *, device: bool):
        import ttnn
        p = torch.tensor([pos], dtype=torch.int32)
        return ttnn.from_torch(
            p,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **_rep_kw(self.device, self.chips),
        )

    def _embed_streams(self, tok_t, rows: int) -> list:
        import ttnn
        from tensix_runner import ops
        e = ttnn.embedding(tok_t, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        e4 = ttnn.reshape(e, (1, 1, e.shape[-2], e.shape[-1]))
        if self.chips > 1:
            ef = ccl.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4)
            e4 = ef
        e_r = ops.rows(e4, rows)
        return [e_r] + [ttnn.clone(e_r) for _ in range(self.num_streams - 1)]

    def _to_host_f32(self, t) -> torch.Tensor:
        import ttnn
        if self.chips > 1:
            t = ttnn.get_device_tensors(t)[0]
        return ttnn.to_torch(t).float()

    def _prefill_piece(self, tokens: list[int], start: int, t_pad: int, dump_blocks=None, dumps=None) -> list:
        """Run one piece of a prompt through all blocks. States and caches carry over to the next piece."""
        import ttnn

        n = len(tokens)
        tok_t = self._make_ids(tokens, device=True, rows=t_pad)
        streams = self._embed_streams(tok_t, t_pad)
        ttnn.deallocate(tok_t)
        mask = later_piece_mask(self.device, self.chips, start, t_pad, self.max_seq) if start else None
        for blk in self.blocks:
            streams = blk.prefill(streams, n, pos_start=start, mask=mask)
            if dump_blocks and blk.block_idx in dump_blocks:
                dumps[f"B{blk.block_idx:02d}"] = torch.stack(
                    [self._to_host_f32(streams[s]).reshape(t_pad, self.dim)[n - 1] for s in range(self.num_streams)],
                    dim=0,
                ).to(torch.bfloat16).contiguous()
        if mask is not None:
            ttnn.deallocate(mask)
        return streams

    def prefill(
        self,
        tokens: list[int],
        *,
        dump_blocks: set[int] | None = None,
        return_logits: bool = False,
        return_all_logits: bool = False,
        logits_start: int = 0,
        logits_end: int | None = None,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        n = len(tokens)
        validate_prompt_length(self.store, self.max_seq, n)

        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        self.release_traces()
        dumps: dict[str, torch.Tensor] = {}
        *earlier, (start, n, t_pad) = prompt_pieces(n, self.max_seq)
        if earlier and return_all_logits:
            raise ContextLimitError(f"All logits need a prompt of at most {prompt_lengths()[-1]} tokens")
        for first, count, rows in earlier:
            for s in self._prefill_piece(tokens[first:first + count], first, rows):
                ttnn.deallocate(s)
        streams = self._prefill_piece(tokens[start:], start, t_pad, dump_blocks, dumps)

        head_fid = os.environ.get("STRATA_LM_HEAD_FID", "hifi4")
        if return_all_logits:
            mix_all = self.final_readout.read(streams)
            for s in streams:
                ttnn.deallocate(s)
            norm_all = ops.rms_norm(mix_all, self.final_norm, self.eps)
            ttnn.deallocate(mix_all)
            # Compute logits row-by-row over [logits_start, logits_end) to avoid [T, 262144] DRAM spike!
            r_lo = max(0, int(logits_start))
            r_hi = n if logits_end is None else min(n, int(logits_end))
            all_log = []
            norm_rm = ttnn.to_layout(norm_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(norm_all)
            for r in range(r_lo, r_hi):
                nr = ttnn.to_layout(ttnn.slice(norm_rm, [0, 0, r, 0], [1, 1, r + 1, self.dim]), ttnn.TILE_LAYOUT)
                lr = tp4.lm_head_linear(nr, self.lm_head, self.chips, head_fid)
                ttnn.deallocate(nr)
                all_log.append(self._to_host_f32(lr).reshape(-1)[: self.vocab].contiguous())
                ttnn.deallocate(lr)
            ttnn.deallocate(norm_rm)
            dumps["all_logits"] = torch.stack(all_log, dim=0)
            tok_id = int(torch.argmax(dumps["all_logits"][-1]).item())
            return tok_id, dumps

        # Extract last token row across the 3 streams
        last_streams = [one_row(s, n - 1) for s in streams]
        normed = self.final_readout.read_normed(last_streams, self.final_norm, self.eps)
        for ls in last_streams:
            ttnn.deallocate(ls)
        logits = tp4.lm_head_linear(ops.rows(normed, 1), self.lm_head, self.chips, head_fid)
        ttnn.deallocate(normed)
        if return_logits:
            dumps["logits"] = self._to_host_f32(logits).reshape(-1)[: self.vocab].contiguous()
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
        tok_id = int(self._to_host_f32(top).reshape(-1)[0].item()); ttnn.deallocate(top)
        return tok_id, dumps

    def _decode_body(
        self,
        tok_t,
        cur_pos,
        *,
        use_sparse_dsa: bool = False,
        dump_blocks: set[int] | None = None,
        dumps_out: dict | None = None,
        ret_logits: bool = False,
    ):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        streams = self._embed_streams(tok_t, 1)
        for blk in self.blocks:
            streams = blk.decode(streams, cur_pos, use_sparse_dsa=use_sparse_dsa)
            if dump_blocks and blk.block_idx in dump_blocks and dumps_out is not None:
                dumps_out[f"B{blk.block_idx:02d}"] = torch.stack(
                    [self._to_host_f32(streams[s]).reshape(self.dim) for s in range(self.num_streams)],
                    dim=0,
                ).to(torch.bfloat16).contiguous()

        normed = self.final_readout.read_normed(streams, self.final_norm, self.eps, flash_decode=self.flash_decode)
        for s in streams:
            ttnn.deallocate(s)

        head_fid = os.environ.get("STRATA_LM_HEAD_FID", "hifi4")
        if (not ret_logits) and os.environ.get("STRATA_FAST_HEAD", "1") == "1" and self.chips > 1:
            top_m16, v_loc = tp4.lm_head_fast_top1(ops.rows(normed, 1), self.lm_head, self.chips, head_fid)
            if top_m16 is not None:
                ttnn.deallocate(normed)
                self._fast_head_vloc = v_loc
                return top_m16
        self._fast_head_vloc = 0
        logits = tp4.lm_head_linear(ops.rows(normed, 1), self.lm_head, self.chips, head_fid)
        ttnn.deallocate(normed)
        if ret_logits and dumps_out is not None:
            dumps_out["logits"] = self._to_host_f32(logits).reshape(-1)[: self.vocab].contiguous()
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
        return top

    def _read_tok(self, out_dev) -> int:
        if self._fast_head_vloc > 0:
            from . import bh_tp4_ops as tp4
            return tp4.read_picked_token(out_dev, self.chips)
        return int(self._to_host_f32(out_dev).reshape(-1)[0].item())

    def step(
        self,
        token: int,
        pos: int,
        *,
        dump_blocks: set[int] | None = None,
        ret_logits: bool = False,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        validate_decode_position(self.max_seq, pos)

        import ttnn

        # The current row counts. At pos == topk (2048 on Flash) discard the
        # dense trace, keeping all three caches, and record the sparse body.
        use_sparse = self.force_sparse_dsa or (pos >= self.dsa_topk)
        if dump_blocks or ret_logits:
            dumps: dict[str, torch.Tensor] = {}
            tok_t = self._make_ids([token], device=True)
            cur_pos = self._make_pos(pos, device=True)
            od = self._decode_body(tok_t, cur_pos, use_sparse_dsa=use_sparse, dump_blocks=dump_blocks, dumps_out=dumps, ret_logits=ret_logits)
            res = self._read_tok(od)
            ttnn.deallocate(od); ttnn.deallocate(tok_t); ttnn.deallocate(cur_pos)
            return res, dumps

        if self.use_trace and not self._trace_failed:
            if use_sparse not in self._traces:
                try:
                    # Release any previous mode's trace to keep trace memory clean
                    self.release_traces()
                    ins = [self._make_ids([token], device=True), self._make_pos(pos, device=True)]
                    oe = self._decode_body(ins[0], ins[1], use_sparse_dsa=use_sparse)
                    res = self._read_tok(oe); ttnn.deallocate(oe)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    self._traces[use_sparse] = (tid, ins, None)
                    try:
                        out_t = self._decode_body(ins[0], ins[1], use_sparse_dsa=use_sparse)
                    finally:
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    self._traces[use_sparse] = (tid, ins, out_t)
                    return res, {}
                except mckp_dispatch.RetryMckpTrace:
                    if ttnn.is_trace_capture_active(self.device) or "res" not in locals():
                        raise
                    self.release_traces()
                    return res, {}  # Warm the fallback in the next eager step before recapturing.
                except Exception as exc:
                    print(f"  [NemoChonk TRACE FALLBACK -> EAGER] sparse={use_sparse}: {exc}", flush=True)
                    self.release_traces()
                    self._trace_failed = True
                    if "res" in locals():
                        return res, {}
                    raise  # A partial eager step may already have updated the cache.
            else:
                tid, ins, out_t = self._traces[use_sparse]
                host = cached_decode_inputs(self, token, pos, index=False)
                if host is None:
                    host = (self._make_ids([token], device=False), self._make_pos(pos, device=False))
                for src, dst in zip(host, ins):
                    ttnn.copy_host_to_device_tensor(src, dst)
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                self._trace_replays += 1
                return self._read_tok(out_t), {}

        tok_t = self._make_ids([token], device=True)
        cur_pos = self._make_pos(pos, device=True)
        od = self._decode_body(tok_t, cur_pos, use_sparse_dsa=use_sparse)
        res = self._read_tok(od)
        ttnn.deallocate(od); ttnn.deallocate(tok_t); ttnn.deallocate(cur_pos)
        return res, {}

    def warm_up_steps(self):
        far = self.dsa_topk if self.max_seq >= self.dsa_topk + 3 and any(b.mixer_type == "dsa" for b in self.blocks) else None
        return warm_up_steps(
            reset=self.reset_states, prefill=lambda ids: self.prefill(ids)[0], decode=lambda tok, pos: self.step(tok, pos)[0],
            limit=min(self.max_seq, self.dsa_topk), far=far,
        )

    def generate(self, prompt_ids: list[int], *, max_new_tokens: int = 128, stop_ids: set[int] | None = None) -> tuple[list[int], dict[str, float]]:
        validate_prompt_length(self.store, self.max_seq, len(prompt_ids))
        max_new_tokens = completion_budget(len(prompt_ids), self.max_seq, max_new_tokens)
        self.reset_states()
        t0 = time.perf_counter()
        nxt, _ = self.prefill(prompt_ids)
        ttft = time.perf_counter() - t0
        gen = [nxt]
        stops = stop_ids if stop_ids is not None else {2}
        pos = len(prompt_ids)
        t_dec0 = time.perf_counter()
        step_times: list[float] = []
        for _ in range(max_new_tokens - 1):
            if nxt in stops or pos >= self.max_seq - 1 or server_stop.requested():
                break
            ts = time.perf_counter()
            nxt, _ = self.step(nxt, pos)
            step_times.append(time.perf_counter() - ts)
            gen.append(nxt)
            pos += 1
        t_dec = time.perf_counter() - t_dec0
        warm_times = step_times[2:] if len(step_times) > 3 else step_times
        tps = (1.0 / statistics.median(warm_times)) if warm_times else 0.0
        sust_tps = (len(step_times) / t_dec) if t_dec > 0 and step_times else 0.0
        return gen, {
            "prompt_tokens": len(prompt_ids),
            "gen_tokens": len(gen),
            "ttft_s": round(ttft, 4),
            "pp_tps": round(len(prompt_ids) / max(ttft, 1e-6), 2),
            "decode_med_tps": round(tps, 2),
            "decode_sust_tps": round(sust_tps, 2),
        }


BENCH_PREFILL = 512
BENCH_DECODE_DEPTH = 4096
BENCH_DECODE_TOKENS = 128


def _validate_benchmark_context(store: NemoChonkStore, max_seq: int) -> None:
    validate_prompt_length(store, max_seq, BENCH_PREFILL)
    validate_decode_position(max_seq, BENCH_DECODE_DEPTH + BENCH_DECODE_TOKENS - 1)


def run_benchmark(host: NemoChonkHost, tok: TekkenV15Tokenizer, out_json: Path | None) -> dict[str, Any]:
    _validate_benchmark_context(host.store, host.max_seq)

    from .ling32_runner import PowerSampler
    import ttnn

    # 1) pp512 + tg128 d0
    prompt_base = tok.encode_chat("Write a clear, concise summary of how hybrid linear and sparse attention models work in 2026.")
    p512 = (prompt_base * ((BENCH_PREFILL // len(prompt_base)) + 2))[:BENCH_PREFILL]
    # Warmup full 512-token prefill so JIT kernels for nc=16 compile before timing pp512!
    host.reset_states()
    host.prefill(p512)
    ttnn.synchronize_device(host.device)
    host.reset_states()
    ps_pp = PowerSampler(4.0)
    ps_pp.start()
    t0 = time.perf_counter()
    nxt, _ = host.prefill(p512)
    ttnn.synchronize_device(host.device)
    t1 = time.perf_counter()
    t_pp512 = t1 - t0
    pwr_pp512 = ps_pp.stop_and_summarize(t0, t1, BENCH_PREFILL)
    w_pp512 = pwr_pp512["total_w"]
    print(f"[bench] pp512: {BENCH_PREFILL / t_pp512:.2f} tok/s ({t_pp512:.3f}s, {w_pp512:.1f}W)", flush=True)

    # Start a new sequence so pp512 does not become part of the d0 context.
    host.reset_states()
    nxt, _ = host.prefill(p512[:1])
    pos = 1
    for _ in range(3):
        nxt, _ = host.step(nxt, pos)
        pos += 1
    first_d0 = pos
    replays_before = host._trace_replays
    ps_d0 = PowerSampler(4.0)
    ps_d0.start()
    t0 = time.perf_counter()
    step_d0 = []
    for _ in range(BENCH_DECODE_TOKENS):
        ts = time.perf_counter()
        nxt, _ = host.step(nxt, pos)
        step_d0.append(time.perf_counter() - ts)
        pos += 1
    t1 = time.perf_counter()
    t_d0 = t1 - t0
    pwr_d0 = ps_d0.stop_and_summarize(t0, t1, len(step_d0))
    w_d0 = pwr_d0["total_w"]
    d0_sust = len(step_d0) / t_d0
    d0_med = 1.0 / statistics.median(step_d0)
    replays_d0 = host._trace_replays - replays_before

    # The sparse benchmark advances the position after a 512-token prompt.
    # Leave room for all 128 timed tokens with max_seq=4224.
    host.reset_states()
    nxt, _ = host.prefill(p512)
    pos4k = BENCH_DECODE_DEPTH - 3
    for _ in range(3):
        nxt, _ = host.step(nxt, pos4k)
        pos4k += 1
    first_d4k = pos4k
    replays_before = host._trace_replays
    ps_d4k = PowerSampler(4.0)
    ps_d4k.start()
    t0 = time.perf_counter()
    step_d4k = []
    for _ in range(BENCH_DECODE_TOKENS):
        ts = time.perf_counter()
        nxt, _ = host.step(nxt, pos4k)
        step_d4k.append(time.perf_counter() - ts)
        pos4k += 1
    t1 = time.perf_counter()
    t_d4k = t1 - t0
    pwr_d4k = ps_d4k.stop_and_summarize(t0, t1, len(step_d4k))
    w_d4k = pwr_d4k["total_w"]
    d4k_sust = len(step_d4k) / t_d4k
    d4k_med = 1.0 / statistics.median(step_d4k)
    replays_d4k = host._trace_replays - replays_before
    trace = trace_stats(host, host.use_trace)
    trace["trace_replays"] = replays_d0 + replays_d4k
    trace["trace"] = replays_d0 == len(step_d0) and replays_d4k == len(step_d4k)

    # 3) Qualitative sanity prompts
    sanity = []
    for pr in (
        "What is the capital of France? Answer in one short sentence.",
        "Compute 17 * 23 step by step and give the final integer.",
        "Write a Python function `is_prime(n: int) -> bool` with docstring.",
    ):
        pids = tok.encode_chat(pr)
        gids, stats = host.generate(pids, max_new_tokens=96)
        sanity.append({"prompt": pr, "text": tok.decode(gids, skip_special=True), "stats": stats})

    res = {
        **trace,
        "decode_windows": {
            "d0": {"prefix": 1, "start": first_d0, "tokens": len(step_d0), "replays": replays_d0},
            "d4096": {"prefix": len(p512), "start": first_d4k, "tokens": len(step_d4k),
                      "replays": replays_d4k, "synthetic_position": True},
        },
        "load_s": round(host.load_seconds, 2),
        "dram": host.dram_summary,
        "pp512_s": round(t_pp512, 4),
        "pp512_tps": round(BENCH_PREFILL / t_pp512, 2),
        "pp512_w": round(w_pp512, 1) if w_pp512 else None,
        "pp512_power": pwr_pp512,
        "d0_sust_tps": round(d0_sust, 2),
        "d0_med_tps": round(d0_med, 2),
        "d0_w": round(w_d0, 1) if w_d0 else None,
        "d0_j_per_tok": round(w_d0 / d0_sust, 2) if w_d0 else None,
        "d0_power": pwr_d0,
        "d4096_sust_tps": round(d4k_sust, 2),
        "d4096_med_tps": round(d4k_med, 2),
        "d4096_w": round(w_d4k, 1) if w_d4k else None,
        "d4096_j_per_tok": round(w_d4k / d4k_sust, 2) if w_d4k else None,
        "d4096_power": pwr_d4k,
        "sanity": sanity,
    }
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    return res


def run_server(host: NemoChonkHost, tok: TekkenV15Tokenizer, model_name: str, bind_host: str, port: int) -> None:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": model_name})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            is_chat = self.path == "/v1/chat/completions"
            if not is_chat and self.path != "/v1/completions":
                return self._send(404, {"error": "not found"})
            try:
                body = read_request(self.rfile, self.headers.get("Content-Length"))
                max_toks = request_max_tokens(body, 128)
                options = template_options(body)
                tools = body.get("tools")
                functions = validate_tools(tools)
                effort = request_effort(body, options, ("low", "high", "max"))
                if is_chat:
                    messages = request_messages(body, thinking_parts=True)
                    continue_final = body.get("continue_final_message")
                    if continue_final is not None and type(continue_final) is not bool:
                        raise ValueError("continue_final_message must be a boolean")
                    if continue_final:
                        if messages[-1]["role"] != "assistant":
                            raise ValueError("continue_final_message requires a final assistant message")
                        prefix = messages[-1].get("prefix")
                        if prefix is not None and type(prefix) is not bool:
                            raise ValueError("NemoChonk prefix must be a boolean")
                        messages = [*messages[:-1], {**messages[-1], "prefix": True}]
                    pids = tok.encode_messages(messages, reasoning_effort=effort, tools=tools)
                else:
                    if effort is not None:
                        raise ValueError("reasoning_effort requires /v1/chat/completions")
                    if functions:
                        raise ValueError("tools requires /v1/chat/completions")
                    pids = tok.encode(body.get("prompt") or "", add_bos=True)
                max_toks = completion_budget(len(pids), host.max_seq, max_toks)
            except REQUEST_ERRORS as exc:
                return self._send(400, {"error": str(exc)})
            try:
                with lock:
                    gids, stats = host.generate(pids, max_new_tokens=max_toks, stop_ids={tok.eos_id})
            except ContextLimitError as exc:
                self._send(400, {"error": str(exc)})
                return
            ended = tok.eos_id in gids
            if is_chat:
                last_boundary = next(
                    (token for token in reversed(pids) if token in (tok.eos_id, tok.think_start, tok.think_end)),
                    tok.eos_id,
                )
                message = tok.parse_chat(gids, functions=functions, thinking_open=last_boundary == tok.think_start)
                finish = "length" if not ended else "tool_calls" if message.get("tool_calls") else "stop"
                choice = {"index": 0, "message": message, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": tok.decode(gids, skip_special=True),
                          "finish_reason": "stop" if ended else "length"}
            self._send(
                200,
                {
                    "id": f"{'chatcmpl' if is_chat else 'cmpl'}-{int(time.time())}",
                    "object": "chat.completion" if is_chat else "text_completion",
                    "model": model_name,
                    "choices": [choice],
                    "usage": {"prompt_tokens": len(pids), "completion_tokens": len(gids), "total_tokens": len(pids) + len(gids)},
                    "timings": stats,
                },
            )

    srv = ThreadingHTTPServer((bind_host, port), Handler)
    print(f"[NemoChonk Server] listening on http://{bind_host}:{port} (model={model_name})", flush=True)
    server_stop.serve(srv, lock)


def _read_bar_header(file, path: Path) -> tuple[int, int, int]:
    if file.read(8) != b"_logits_":
        raise ContextLimitError(f"Bad KLD magic in {path}")
    data = file.read(12)
    if len(data) != 12:
        raise ContextLimitError(f"Incomplete KLD header in {path}")
    return struct.unpack("<Iii", data)


def _bar_references(ref_kl_dir: Path, store: NemoChonkStore, max_seq: int) -> list[tuple[str, Path]]:
    refs = []
    for name in ("wiki", "chat", "held"):
        path = ref_kl_dir / f"bar-{name}-ref.kld"
        if path.is_file():
            with path.open("rb") as file:
                n_ctx, _, _ = _read_bar_header(file, path)
            validate_prompt_length(store, max_seq, n_ctx)
            refs.append((name, path))
    return refs


def run_bar_kl(host: NemoChonkHost, ref_kl_dir: Path, out_json: Path | None, *, max_chunks: int = 0) -> dict[str, Any]:
    """Stream exact 3-text BAR KL / top-1 / top-5 / PPL against reference `.kld` files on Blackhole NPU."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    for name, kld_path in _bar_references(ref_kl_dir, host.store, host.max_seq):
        with kld_path.open("rb") as f:
            n_ctx, n_vocab, n_chunk = _read_bar_header(f, kld_path)
            tokens = np.frombuffer(f.read(n_chunk * n_ctx * 4), dtype=np.int32).reshape(n_chunk, n_ctx).copy()
            n_pos = n_ctx - 1 - n_ctx // 2
            nv = 2 * ((n_vocab + 1) // 2) + 4
            use_chunks = n_chunk if max_chunks <= 0 else min(n_chunk, max_chunks)
            sum_kld = 0.0
            sum_nll = 0.0
            sum_nll_base = 0.0
            n_top1 = 0
            n_top5 = 0
            total = 0
            pcc_vals = []
            for ci in range(use_chunks):
                raw = np.frombuffer(f.read(n_pos * nv * 2), dtype=np.uint16).reshape(n_pos, nv)
                hdr = raw[:, :4].copy().view(np.float32)
                scale = torch.from_numpy(hdr[:, 0])
                min_lp = torch.from_numpy(hdr[:, 1])
                q_base = torch.from_numpy(raw[:, 4 : 4 + n_vocab].copy().astype(np.int32))
                lp_base = min_lp.unsqueeze(-1) + q_base.float() * scale.unsqueeze(-1)
                p_base = torch.where(q_base > 0, torch.exp(lp_base), torch.zeros_like(lp_base))
                p_base = p_base / p_base.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                host.reset_states()
                _, dumps = host.prefill(
                    tokens[ci].tolist(),
                    return_all_logits=True,
                    logits_start=n_ctx // 2,
                    logits_end=n_ctx - 1,
                )
                lg = dumps["all_logits"].float()
                lp_q = F.log_softmax(lg, dim=-1)
                kld_tok = (p_base * (lp_base - lp_q)).sum(dim=-1).clamp(min=0.0)
                sum_kld += float(kld_tok.double().sum().item())

                tgt = torch.from_numpy(tokens[ci, n_ctx // 2 + 1 : n_ctx].copy()).long()
                sum_nll += float((-lp_q.gather(1, tgt.unsqueeze(1)).squeeze(1)).double().sum().item())
                sum_nll_base += float((-lp_base.gather(1, tgt.unsqueeze(1)).squeeze(1)).double().sum().item())

                top1_base = lp_base.argmax(dim=-1)
                top1_q = lp_q.argmax(dim=-1)
                top5_q = lp_q.topk(5, dim=-1).indices
                n_top1 += int((top1_base == top1_q).sum().item())
                n_top5 += int((top5_q == top1_base.unsqueeze(-1)).any(dim=-1).sum().item())
                total += n_pos

                # Logit PCC on last position (active support where q_base > 0)
                mask = q_base[-1] > 0
                if int(mask.sum().item()) > 10:
                    a = lp_base[-1][mask].float()
                    b = lp_q[-1][mask].float()
                    a = a - a.mean()
                    b = b - b.mean()
                    pcc_vals.append(float(((a * b).sum() / (a.norm() * b.norm() + 1e-12)).item()))

                print(
                    f"[bar-kl:{name}] chunk {ci + 1}/{use_chunks} | running_kl={sum_kld / total:.6f} "
                    f"top1={100.0 * n_top1 / total:.2f}% top5={100.0 * n_top5 / total:.2f}%",
                    flush=True,
                )

        results[name] = {
            "chunks": use_chunks,
            "tokens": total,
            "mean_kl": round(sum_kld / max(total, 1), 6),
            "top1_pct": round(100.0 * n_top1 / max(total, 1), 3),
            "top5_pct": round(100.0 * n_top5 / max(total, 1), 3),
            "ppl": round(math.exp(sum_nll / max(total, 1)), 5),
            "ppl_base": round(math.exp(sum_nll_base / max(total, 1)), 5),
            "active_lp_pcc": round(float(statistics.mean(pcc_vals)), 6) if pcc_vals else None,
        }
    present = [results[k]["mean_kl"] for k in ("wiki", "chat", "held") if k in results]
    results["mean_kl"] = round(sum(present) / len(present), 6) if present else None
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(results, indent=2), flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="4-chip Blackhole Strata/Lossless runner for Mistral Large 5 (NemoChonk).")
    ap.add_argument("--store", type=Path, required=True, help="Packed Strata/Lossless store directory")
    ap.add_argument("--chips", type=int, default=4, choices=(1, 2, 4))
    ap.add_argument("--max-seq", type=int, default=4224)
    ap.add_argument(
        "--trunk-profile", choices=("balanced", "gdp_bfp8", "bf16", "bfp8", "bfp4"),
        help="Defaults to bfp8 on single-chip Strata and balanced otherwise.",
    )
    ap.add_argument("--moe-mode", type=str, default="auto", choices=("auto", "strata", "nano_bfp8"))
    ap.add_argument(
        "--expert-sharding", type=str, default=None, choices=("ep", "tp4_i"),
        help="tp4_i spreads every expert over the four chips (default for Strata experts on four chips), ep puts whole experts "
             "on one chip each. STRATA_MOE_SHARDING sets it too.",
    )
    ap.add_argument("--lm-head-fmt", type=str, default="bfp8", choices=("bfp8", "bf16"))
    ap.add_argument("--bfp8-gdp-blocks", type=str, default="", help="Comma-separated block indices to keep GDP in BFP8")
    ap.add_argument("--bfp8-shared-blocks", type=str, default="", help="Comma-separated block indices to keep Shared in BFP8")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--mode", type=str, default="bench", choices=("bench", "generate", "dump-logits", "bar-kl", "serve"))
    ap.add_argument("--prompt", type=str, default="What is the capital of France? Answer concisely.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--tokens", type=str, default="", help="Comma-separated token IDs for dump-logits")
    ap.add_argument("--dump-blocks", type=str, default="0,3,25,51")
    ap.add_argument("--all-logits", action="store_true")
    ap.add_argument("--ref-kl-dir", type=Path, default=None, help="Directory containing bar-{wiki,chat,held}-ref.kld")
    ap.add_argument("--max-chunks", type=int, default=0, help="Limit chunks per BAR split (0 = all)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-name", type=str, default="Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Strata-tt-model")
    args = ap.parse_args()

    os.environ.setdefault("TENSIX_DECODE_PROGRAM", "fast")
    os.environ.setdefault("STRATA_FABRIC", "FABRIC_1D_RING")
    os.environ.setdefault("STRATA_FABRIC_PKT", "8192")
    os.environ.setdefault("STRATA_FAST_LINEAR", "1")
    os.environ.setdefault("STRATA_FAST_RMSNORM", "1")
    os.environ.setdefault("STRATA_CCL_MODE", "ag_r4")
    os.environ.setdefault("STRATA_CCL_L1", "1")
    if args.chips == 4:
        # The collective settings of the published four-chip runs.
        os.environ.setdefault("STRATA_CCL_LINKS", "2")
        os.environ.setdefault("STRATA_CCL_TOPO", "linear")
    enable_measured("nemochonk", chips=args.chips)

    store = NemoChonkStore(args.store)
    try:
        validate_max_seq(store, args.max_seq)
        moe_mode = _resolve_moe_mode(store, args.moe_mode)
        if moe_mode == "strata":
            validate_strata_profile(store, args.chips, args.max_seq, args.trunk_profile)
            if args.chips == 1:
                ep1_layout_paths(store)
        expert_sharding = _resolve_expert_sharding(args.expert_sharding, moe_mode=moe_mode, chips=args.chips)
        validate_expert_sharding(store, args.chips, expert_sharding, moe_mode)
        validate_prompt_piece(store, args.chips, args.max_seq, args.trunk_profile, expert_sharding, moe_mode)
        if args.mode == "bench":
            _validate_benchmark_context(store, args.max_seq)
        elif args.mode == "bar-kl":
            if args.ref_kl_dir is None:
                ap.error("--ref-kl-dir is required for --mode bar-kl")
            _bar_references(args.ref_kl_dir, store, args.max_seq)

        tok = TekkenV15Tokenizer(args.store / "tekken.json")
        if args.mode in ("generate", "dump-logits"):
            if args.mode == "dump-logits" and args.tokens:
                pids = [int(x) for x in args.tokens.split(",") if x.strip()]
            else:
                pids = tok.encode_chat(args.prompt)
            validate_prompt_length(store, args.max_seq, len(pids))
    except ContextLimitError as exc:
        ap.error(str(exc))

    import ttnn
    from . import bh_tp4_ops as tp4

    bfp8_gdp = {int(x) for x in args.bfp8_gdp_blocks.split(",") if x.strip()}
    bfp8_sh = {int(x) for x in args.bfp8_shared_blocks.split(",") if x.strip()}

    server_stop.exit_on_sigterm()
    dev = tp4.open_mesh(chips=args.chips, trace_region_size=(96 << 20 if not args.no_trace else 0))
    host = None
    try:
        host = NemoChonkHost(
            store,
            dev,
            chips=args.chips,
            max_seq=args.max_seq,
            use_trace=not args.no_trace,
            trunk_profile=args.trunk_profile,
            moe_mode=moe_mode,
            expert_sharding=expert_sharding,
            lm_head_fmt=args.lm_head_fmt,
            bfp8_gdp_blocks=bfp8_gdp,
            bfp8_shared_blocks=bfp8_sh,
        )
        if args.mode == "bench":
            run_benchmark(host, tok, args.out)
        elif args.mode == "generate":
            gids, stats = host.generate(pids, max_new_tokens=args.max_new_tokens)
            print("=== OUTPUT ===\n" + tok.decode(gids, skip_special=True), flush=True)
            print("=== STATS ===\n" + json.dumps(stats, indent=2), flush=True)
        elif args.mode == "dump-logits":
            dset = {int(x) for x in args.dump_blocks.split(",") if x.strip()}
            host.reset_states()
            nxt, dumps = host.prefill(pids, dump_blocks=dset, return_logits=True, return_all_logits=args.all_logits)
            dumps["tokens"] = torch.tensor(pids, dtype=torch.int64)
            dumps["next_token"] = torch.tensor([nxt], dtype=torch.int64)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dumps, str(args.out))
                print(f"[dump-logits] saved {list(dumps.keys())} -> {args.out} (next={nxt} {tok.decode([nxt])!r})", flush=True)
        elif args.mode == "bar-kl":
            run_bar_kl(host, args.ref_kl_dir, args.out, max_chunks=args.max_chunks)
        elif args.mode == "serve":
            server_warmup.warm_up(host.warm_up_steps())
            run_server(host, tok, args.model_name, args.host, args.port)
    except ContextLimitError as exc:
        ap.error(str(exc))
    finally:
        if host is not None:
            host.release_traces()
        if args.chips > 1:
            ttnn.close_mesh_device(dev)
        else:
            ttnn.close_device(dev)


if __name__ == "__main__":
    main()
