# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Solar-Open2 KDA: TP4 projections and an in-place fp32 vector-decay recurrence.

Solar uses beta = 2 * sigmoid(b) (when kda_allow_neg_eigval is true) and
log_decay = -exp(A_log) * softplus(f + dt_bias) (optionally clamped from below
at kda_gate_lower_bound). On Blackhole hardware this module uses the native
multicore gdn_conv + gdn_verify KDA kernels with precomputed per-shard FP32
log_decay and exact 2*sigmoid(b) scaling so both prefill (CHUNK=28) and traced
decode (R=1) run on Tensix FPU/SFPU without per-token Python loops.
"""

from __future__ import annotations

from contextlib import contextmanager


_BETA_ANCHOR = """    if (raw) {
        sigmoid_tile_init();
        if constexpr (ITEM_ITER == 0) {
            sigmoid_tile(0);
        } else {
            gdn::sigmoid_rows<2>(0);
        }
    }"""

_DECAY_ANCHOR = """        add_binary_tile_init();
        gdn::add_binary_rows<2>(0, 1, 0);  // f + dt_bias, rows 0-3
        binop_with_scalar_tile_init();
        mul_unary_tile(0, a_bits);  // * exp(A_log[h])
        sigmoid_tile_init();
        gdn::sigmoid_rows<2>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, KDA_LB);  // g
        exp_tile_init();
        gdn::exp_rows<2>(0);  // d = exp(g), fp32"""


def _transform_verify_compute(text: str, beta_scale: float) -> str:
    """Adapt gdn_verify_compute.cpp for Solar-Open2 KDA (precomputed log_decay + beta_scale)."""
    import struct

    if _DECAY_ANCHOR not in text:
        raise ValueError("SolarKDA gdn_verify_compute decay anchor changed upstream")
    text = text.replace(
        _DECAY_ANCHOR,
        "        // cb_gd already holds exact per-channel log_decay computed per TP4 shard.\n"
        "        exp_tile_init();\n"
        "        gdn::exp_rows<2>(0);  // d = exp(log_decay), fp32",
        1,
    )
    if beta_scale != 1.0:
        if _BETA_ANCHOR not in text:
            raise ValueError("SolarKDA gdn_verify_compute beta anchor changed upstream")
        scale_bits = struct.unpack("<I", struct.pack("<f", float(beta_scale)))[0]
        replacement = (
            _BETA_ANCHOR[:-5]
            + f"        binop_with_scalar_tile_init();\n"
            + f"        mul_unary_tile(0, 0x{scale_bits:08x}u);\n"
            + "    }"
        )
        text = text.replace(_BETA_ANCHOR, replacement, 1)
    return text


@contextmanager
def _solar_kda_verify_kernel(beta_scale: float):
    import gdn_verify

    orig_source = gdn_verify.source
    cache: dict[tuple[str, float], str] = getattr(
        _solar_kda_verify_kernel, "_cache", {}
    )
    _solar_kda_verify_kernel._cache = cache

    def wrapped(name: str) -> str:
        if name == "gdn_verify_compute.cpp":
            key = (name, float(beta_scale))
            if key not in cache:
                cache[key] = _transform_verify_compute(orig_source(name), beta_scale)
            return cache[key]
        return orig_source(name)

    gdn_verify.source = wrapped
    try:
        yield
    finally:
        gdn_verify.source = orig_source


def _concat_chunked(tensors: list, dim: int = 2, chunk: int = 16):
    import ttnn

    if len(tensors) == 1:
        return tensors[0]
    cur = list(tensors)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), chunk):
            grp = cur[i : i + chunk]
            if len(grp) == 1:
                nxt.append(grp[0])
            else:
                merged = ttnn.concat(grp, dim=dim)
                for g in grp:
                    ttnn.deallocate(g)
                nxt.append(merged)
        cur = nxt
    return cur[0]


class SolarKDA:
    def __init__(self, host, layer):
        import torch
        import ttnn
        from tt_strata.runners import bh_tp4_ops as tp
        from tt_strata.runners import paths as _paths

        self.host = host
        c, st, dev = host.store.text_config, host.store, host.device
        lc = c["linear_attn_config"]
        self.heads, self.dim = lc["num_heads"] // 4, lc["head_dim"]
        self.width = self.heads * self.dim
        self.conv_k = lc["short_conv_kernel_size"]
        self.beta_scale = 2.0 if c["kda_allow_neg_eigval"] else 1.0
        # Configuration default in Upstage's SolarOpen2Config.
        self.lower_bound = c.get("kda_gate_lower_bound", -5.0)
        p = f"{host.spec.prefix}layers.{layer}.self_attn."
        self.qkv, _ = tp.sharded_col_fused_matrix(
            dev, [st.get(p + k + "_proj.weight") for k in "qkv"], "bfp8", 4
        )
        self.fa = tp.replicated_matrix(dev, st.get(p + "f_a_proj.weight"), "bfp8", 4)
        self.ga = tp.replicated_matrix(dev, st.get(p + "g_a_proj.weight"), "bfp8", 4)
        self.fb = tp.sharded_col_matrix(dev, st.get(p + "f_b_proj.weight"), "bfp8", 4)
        self.gb = tp.sharded_col_matrix(dev, st.get(p + "g_b_proj.weight"), "bfp8", 4)
        self.beta = tp.sharded_col_padded_matrix(
            dev, st.get(p + "b_proj.weight"), "bf16", 4
        )
        self.out = tp.sharded_row_matrix(dev, st.get(p + "o_proj.weight"), "bfp8", 4)

        def sharded(rows, dtype):
            return ttnn.from_torch(
                torch.cat(rows, dim=-1).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )

        convs = [
            st.get(p + k + "_conv1d.weight").reshape(-1, self.conv_k) for k in "qkv"
        ]
        dt = st.get_fp32(p + "dt_bias").reshape(-1)
        a = st.get_fp32(p + "A_log").reshape(-1).exp().repeat_interleave(self.dim)
        self.dt = sharded(
            [
                dt[r * self.width : (r + 1) * self.width].reshape(1, 1, 1, -1)
                for r in range(4)
            ],
            ttnn.float32,
        )
        self.a = sharded(
            [
                a[r * self.width : (r + 1) * self.width].reshape(1, 1, 1, -1)
                for r in range(4)
            ],
            ttnn.float32,
        )
        o_norm_w = st.get(p + "o_norm.weight")
        self.state = ttnn.zeros(
            (1, self.heads, self.dim, self.dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Native multicore gdn_conv + gdn_verify(kda) path (handles conv_k == 4, dim == 128).
        self.use_fused_kda = self.conv_k == 4 and self.dim % 32 == 0
        if self.use_fused_kda:
            _paths.ensure_kernels_on_path("gated_delta")
            cw_ranks = [
                torch.cat(
                    [w[r * self.width : (r + 1) * self.width] for w in convs], dim=0
                ).contiguous()
                for r in range(4)
            ]
            self.conv_state_3d = ttnn.zeros(
                (1, 3, 3 * self.width),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.conv_taps_3d = [
                ttnn.as_tensor(
                    torch.cat([cwr[:, j] for cwr in cw_ranks], dim=0)
                    .to(torch.bfloat16)
                    .reshape(1, 1, 4 * 3 * self.width)
                    .contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
                )
                for j in range(self.conv_k)
            ]
            tp.register_sharded_gdn_conv_taps(
                dev, self.conv_taps_3d, cw_ranks, 3 * self.width
            )
            self.o_norm_w_3d = ttnn.as_tensor(
                o_norm_w.float()
                .to(torch.bfloat16)
                .reshape(1, 1, self.dim)
                .expand(1, 32, self.dim)
                .contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            )
            self.dt_bias_zeros = torch.zeros(self.width, dtype=torch.float32)
            self.a_ones = [1.0] * self.heads
            self.history = None
            self.taps = None
            self.norm = None
        else:
            self.taps = []
            for j in range(self.conv_k):
                ranks = [
                    torch.cat(
                        [
                            w[rank * self.width : (rank + 1) * self.width, j]
                            for w in convs
                        ]
                    ).reshape(1, 1, 1, -1)
                    for rank in range(4)
                ]
                self.taps.append(sharded(ranks, ttnn.bfloat16))
            self.norm = ttnn.from_torch(
                o_norm_w.reshape(1, 1, 1, self.dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.history = ttnn.zeros(
                (1, 1, self.conv_k - 1, 3 * self.width),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.conv_state_3d = None

    def reset(self):
        import ttnn

        tensors = [self.state]
        if getattr(self, "conv_state_3d", None) is not None:
            tensors.append(self.conv_state_3d)
        if getattr(self, "history", None) is not None:
            tensors.append(self.history)
        for tensor in tensors:
            z = ttnn.zeros_like(tensor)
            ttnn.copy(z, tensor)
            ttnn.deallocate(z)

    def _log_decay_bf16(self, f_raw):
        import ttnn

        f32 = ttnn.typecast(f_raw, ttnn.float32)
        f_add = ttnn.add(f32, self.dt)
        ttnn.deallocate(f32)
        f_sp = ttnn.softplus(f_add)
        ttnn.deallocate(f_add)
        f_mul = ttnn.multiply(self.a, f_sp)
        ttnn.deallocate(f_sp)
        log_dec = ttnn.neg(f_mul)
        ttnn.deallocate(f_mul)
        if self.lower_bound is not None:
            clamped = ttnn.clamp(log_dec, min=self.lower_bound)
            ttnn.deallocate(log_dec)
            log_dec = clamped
        out = ttnn.typecast(log_dec, ttnn.bfloat16)
        ttnn.deallocate(log_dec)
        return out

    def _run_fused_chunk(self, qkv_c, f_c, g_c, b_c, rows: int, *, is_prefill: bool):
        import ttnn
        from tt_strata.runners import paths as _paths

        _paths.ensure_kernels_on_path("gated_delta")
        import gdn_conv
        import gdn_verify

        w = self.width
        hl = self.heads
        b_w = int(b_c.shape[-1])
        qkv_3d = ttnn.reshape(qkv_c, (1, rows, 3 * w))
        conv_3d = gdn_conv.gated_conv_step(
            qkv_3d, self.conv_state_3d, self.conv_taps_3d, None, channels=3 * w
        )
        f_3d = ttnn.reshape(f_c, (1, rows, w))
        x_kda = ttnn.concat([conv_3d, f_3d], dim=2)
        ttnn.deallocate(conv_3d)
        b_3d = ttnn.reshape(b_c, (1, rows, b_w))
        g_3d = ttnn.reshape(g_c, (1, rows, w))
        with _solar_kda_verify_kernel(self.beta_scale):
            o_3d = gdn_verify.gated_delta_verify(
                x_kda,
                b_3d,
                b_3d,
                self.state,
                None if is_prefill else [],
                num_heads=hl,
                num_v_heads=hl,
                head_k_dim=self.dim,
                head_v_dim=self.dim,
                cols=(0, w // 32, 2 * w // 32),
                a_col=0,
                b_col=0,
                raw_gates=([0.0] * hl, [0.0] * hl),
                gate=g_3d,
                gate_col=0,
                norm_weight=self.o_norm_w_3d,
                norm_eps=self.host.spec.eps,
                out_dtype=ttnn.bfloat16,
                kda={
                    "f_col": 3 * w,
                    "dt_bias": self.dt_bias_zeros,
                    "a": self.a_ones,
                },
            )
        ttnn.deallocate(x_kda)
        return o_3d

    def _step(self, raw, decay_raw, gate, beta):
        import ttnn

        window = ttnn.concat([self.history, raw], dim=2)
        next_history = window[..., 1 : self.conv_k, :]
        ttnn.copy(next_history, self.history)
        conv = None
        for j, tap in enumerate(self.taps):
            term = ttnn.multiply(window[..., j : j + 1, :], tap, dtype=ttnn.float32)
            conv = term if conv is None else ttnn.add(conv, term)
        conv = ttnn.silu(conv)
        q, k, v = [
            ttnn.reshape(
                conv[..., j * self.width : (j + 1) * self.width],
                (1, self.heads, 1, self.dim),
            )
            for j in range(3)
        ]

        def l2(z):
            norm = ttnn.rsqrt(
                ttnn.add(ttnn.sum(ttnn.square(z), dim=-1, keepdim=True), 1e-6)
            )
            return ttnn.multiply(z, norm)

        q, k = ttnn.multiply(l2(q), self.dim**-0.5), l2(k)
        log_decay = ttnn.neg(
            ttnn.multiply(self.a, ttnn.softplus(ttnn.add(decay_raw, self.dt)))
        )
        if self.lower_bound is not None:
            log_decay = ttnn.clamp(log_decay, min=self.lower_bound)
        decay = ttnn.reshape(ttnn.exp(log_decay), (1, self.heads, self.dim, 1))
        state = ttnn.multiply(self.state, decay)
        key_col = ttnn.transpose(k, -1, -2)
        memory = ttnn.sum(ttnn.multiply(state, key_col), dim=-2, keepdim=True)
        beta = beta[..., : self.heads]
        beta = ttnn.reshape(
            ttnn.multiply(ttnn.sigmoid(beta), self.beta_scale), (1, self.heads, 1, 1)
        )
        delta = ttnn.multiply(ttnn.subtract(v, memory), beta)
        updated = ttnn.add(state, ttnn.multiply(key_col, delta))
        ttnn.copy(updated, self.state)
        out = ttnn.sum(
            ttnn.multiply(self.state, ttnn.transpose(q, -1, -2)), dim=-2, keepdim=True
        )
        out = ttnn.rms_norm(out, epsilon=self.host.spec.eps, weight=self.norm)
        out = ttnn.reshape(out, (1, 1, 1, self.width))
        return ttnn.multiply(out, ttnn.sigmoid(gate))

    def __call__(self, x, *, n=None):
        import ttnn
        from tt_strata.runners import bh_tp4_ops as tp

        count = n or 1
        raw = tp.local_linear(x, self.qkv)
        fa = tp.local_linear(x, self.fa)
        f_raw = tp.local_linear(fa, self.fb)
        ttnn.deallocate(fa)
        ga = tp.local_linear(x, self.ga)
        g = tp.local_linear(ga, self.gb)
        ttnn.deallocate(ga)
        b = tp.local_linear(x, self.beta)

        if getattr(self, "use_fused_kda", False):
            f_log = self._log_decay_bf16(f_raw)
            ttnn.deallocate(f_raw)
            if n is None:
                o_3d = self._run_fused_chunk(raw, f_log, g, b, 1, is_prefill=False)
                ttnn.deallocate(raw)
                ttnn.deallocate(f_log)
                ttnn.deallocate(g)
                ttnn.deallocate(b)
                out = ttnn.reshape(o_3d, (1, 1, 1, self.width))
                y = tp.reduce_sum_mesh(tp.local_linear(out, self.out), 4)
                ttnn.deallocate(o_3d)
                return y

            # Chunked R=28 native multicore KDA prefill (19 launches for pp512, 147 for d4096).
            w = self.width
            b_w = int(b.shape[-1])
            qkv_rm = ttnn.to_layout(raw, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(raw)
            f_rm = ttnn.to_layout(f_log, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(f_log)
            g_rm = ttnn.to_layout(g, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(g)
            b_rm = ttnn.to_layout(b, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(b)
            chunks = []
            chunk_size = 28
            for s0 in range(0, count, chunk_size):
                s1 = min(count, s0 + chunk_size)
                rows = s1 - s0
                qc_rm = ttnn.slice(qkv_rm, [0, 0, s0, 0], [1, 1, s1, 3 * w])
                qc = ttnn.to_layout(qc_rm, ttnn.TILE_LAYOUT)
                ttnn.deallocate(qc_rm)
                fc_rm = ttnn.slice(f_rm, [0, 0, s0, 0], [1, 1, s1, w])
                fc = ttnn.to_layout(fc_rm, ttnn.TILE_LAYOUT)
                ttnn.deallocate(fc_rm)
                gc_rm = ttnn.slice(g_rm, [0, 0, s0, 0], [1, 1, s1, w])
                gc = ttnn.to_layout(gc_rm, ttnn.TILE_LAYOUT)
                ttnn.deallocate(gc_rm)
                bc_rm = ttnn.slice(b_rm, [0, 0, s0, 0], [1, 1, s1, b_w])
                bc = ttnn.to_layout(bc_rm, ttnn.TILE_LAYOUT)
                ttnn.deallocate(bc_rm)
                o_3d = self._run_fused_chunk(qc, fc, gc, bc, rows, is_prefill=True)
                ttnn.deallocate(qc)
                ttnn.deallocate(fc)
                ttnn.deallocate(gc)
                ttnn.deallocate(bc)
                o_rm = ttnn.to_layout(
                    ttnn.reshape(o_3d, (1, 1, rows, w)), ttnn.ROW_MAJOR_LAYOUT
                )
                ttnn.deallocate(o_3d)
                chunks.append(o_rm)
            ttnn.deallocate(qkv_rm)
            ttnn.deallocate(f_rm)
            ttnn.deallocate(g_rm)
            ttnn.deallocate(b_rm)
            out_rm = _concat_chunked(chunks, dim=2, chunk=16)
            if count < x.shape[-2]:
                padded = ttnn.pad(
                    out_rm,
                    [(0, 0), (0, 0), (0, x.shape[-2] - count), (0, 0)],
                    0,
                )
                ttnn.deallocate(out_rm)
                out_rm = padded
            out = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(out_rm)
            y = tp.reduce_sum_mesh(tp.local_linear(out, self.out), 4)
            ttnn.deallocate(out)
            return y

        rows = [
            self._step(
                raw[..., j : j + 1, :],
                f_raw[..., j : j + 1, :],
                g[..., j : j + 1, :],
                b[..., j : j + 1, :],
            )
            for j in range(count)
        ]
        out = _concat_chunked(rows, dim=2, chunk=16) if count > 1 else rows[0]
        if out.shape[-2] < x.shape[-2]:
            out_rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(out)
            padded = ttnn.pad(
                out_rm,
                [(0, 0), (0, 0), (0, x.shape[-2] - count), (0, 0)],
                0,
            )
            ttnn.deallocate(out_rm)
            out = ttnn.to_layout(padded, ttnn.TILE_LAYOUT)
            ttnn.deallocate(padded)
        y = tp.reduce_sum_mesh(tp.local_linear(out, self.out), 4)
        ttnn.deallocate(out)
        return y
