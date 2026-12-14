# Origins

## Classes

- **ours**: written for this repository (or synced from Xylolabs' public Apache-2.0 repositories `XylolabsInc/tensix-kernels` and `XylolabsInc/tensix-runner`).
- **ours, follows tt-metal**: its structure follows a named upstream `tt-metal` file (https://github.com/tenstorrent/tt-metal, Apache-2.0), carries Tenstorrent's SPDX lines above ours, and is credited in [NOTICE](NOTICE).

## Files

One row per tracked file, except `LICENSE`, `NOTICE`, and this file; `tests/test_origins.py` checks that every tracked file appears once. "Lines compared" counts whitespace-normalized lines of 30 or more characters; "Lines in tt-metal" counts those found in upstream `tenstorrent/tt-metal` v0.81.1.

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---|---|---|
| `.gitignore` | ours |  | 0 | 0 | repository file (.gitignore) |
| `DEVELOPMENT.md` | ours |  | 15 | 0 | repository file (DEVELOPMENT.md) |
| `README.md` | ours |  | 76 | 0 | repository file (README.md) |
| `pyproject.toml` | ours |  | 22 | 0 | repository file (pyproject.toml) |
| `tests/test_kernels_host.py` | ours |  | 81 | 3 | host unit test (test_kernels_host.py) |
| `tests/test_mckp_plan.py` | ours |  | 32 | 2 | host unit test (test_mckp_plan.py) |
| `tests/test_origins.py` | ours |  | 18 | 4 | host unit test (test_origins.py) |
| `tests/test_runners_packers.py` | ours |  | 50 | 2 | host unit test (test_runners_packers.py) |
| `tests/test_strata_codecs.py` | ours |  | 57 | 1 | host unit test (test_strata_codecs.py) |
| `tests/test_strata_generic_cpu.py` | ours |  | 151 | 0 | host unit test (test_strata_generic_cpu.py) |
| `tests/test_wave2_cpu.py` | ours |  | 586 | 0 | host unit test (test_wave2_cpu.py) |
| `tt_strata/__init__.py` | ours |  | 2 | 1 | repository file (tt_strata/__init__.py) |
| `tt_strata/format/__init__.py` | ours |  | 4 | 1 | Strata format module (__init__.py) |
| `tt_strata/format/strata_core.py` | ours |  | 332 | 2 | Strata format module (strata_core.py) |
| `tt_strata/format/tensix_format.py` | ours |  | 105 | 5 | Strata format module (tensix_format.py) |
| `tt_strata/generic/__init__.py` | ours |  | 3 | 0 | generic Strata adapter and packer (__init__.py) |
| `tt_strata/generic/arch_adapters.py` | ours |  | 364 | 0 | generic Strata adapter and packer (arch_adapters.py) |
| `tt_strata/generic/codecs.py` | ours |  | 134 | 0 | generic Strata adapter and packer (codecs.py) |
| `tt_strata/generic/layout.py` | ours |  | 118 | 0 | generic Strata adapter and packer (layout.py) |
| `tt_strata/generic/stream_pack_strata_ep4.py` | ours |  | 253 | 0 | generic Strata adapter and packer (stream_pack_strata_ep4.py) |
| `tt_strata/kernels/__init__.py` | ours |  | 2 | 1 | Tensix kernel launcher (__init__.py) |
| `tt_strata/kernels/_source.py` | ours |  | 13 | 1 | Tensix kernel launcher (_source.py) |
| `tt_strata/kernels/bh_fast_aux.py` | ours |  | 818 | 108 | Tensix kernel launcher (bh_fast_aux.py) |
| `tt_strata/kernels/bh_group_router.py` | ours |  | 96 | 15 | Tensix kernel launcher (bh_group_router.py) |
| `tt_strata/kernels/bh_kda_fast.py` | ours |  | 236 | 20 | Tensix kernel launcher (bh_kda_fast.py) |
| `tt_strata/kernels/bh_sinkhorn_mhc.py` | ours |  | 135 | 12 | Tensix kernel launcher (bh_sinkhorn_mhc.py) |
| `tt_strata/kernels/cpp/bh_clamped_swiglu_compute.cpp` | ours |  | 21 | 8 | Tensix device kernel (bh_clamped_swiglu_compute.cpp) |
| `tt_strata/kernels/cpp/bh_clamped_swiglu_reader.cpp` | ours |  | 11 | 2 | Tensix device kernel (bh_clamped_swiglu_reader.cpp) |
| `tt_strata/kernels/cpp/bh_clamped_swiglu_writer.cpp` | ours |  | 9 | 4 | Tensix device kernel (bh_clamped_swiglu_writer.cpp) |
| `tt_strata/kernels/cpp/bh_gated_add.cpp` | ours |  | 72 | 7 | Tensix device kernel (bh_gated_add.cpp) |
| `tt_strata/kernels/cpp/bh_gdn_gates.cpp` | ours |  | 95 | 2 | Tensix device kernel (bh_gdn_gates.cpp) |
| `tt_strata/kernels/cpp/bh_gdn_gates_sfpu_compute.cpp` | ours |  | 20 | 6 | Tensix device kernel (bh_gdn_gates_sfpu_compute.cpp) |
| `tt_strata/kernels/cpp/bh_gdn_gates_sfpu_reader.cpp` | ours |  | 18 | 2 | Tensix device kernel (bh_gdn_gates_sfpu_reader.cpp) |
| `tt_strata/kernels/cpp/bh_gdn_gates_sfpu_writer.cpp` | ours |  | 12 | 2 | Tensix device kernel (bh_gdn_gates_sfpu_writer.cpp) |
| `tt_strata/kernels/cpp/bh_glm53_mhc_collapse.cpp` | ours |  | 204 | 17 | Tensix device kernel (bh_glm53_mhc_collapse.cpp) |
| `tt_strata/kernels/cpp/bh_glm53_mhc_inject.cpp` | ours |  | 73 | 5 | Tensix device kernel (bh_glm53_mhc_inject.cpp) |
| `tt_strata/kernels/cpp/bh_group_router.cpp` | ours |  | 96 | 9 | Tensix device kernel (bh_group_router.cpp) |
| `tt_strata/kernels/cpp/bh_group_router_logits.cpp` | ours |  | 134 | 15 | Tensix device kernel (bh_group_router_logits.cpp) |
| `tt_strata/kernels/cpp/bh_kda_1pass_compute.cpp` | ours |  | 170 | 30 | Tensix device kernel (bh_kda_1pass_compute.cpp) |
| `tt_strata/kernels/cpp/bh_kda_1pass_reader.cpp` | ours |  | 127 | 3 | Tensix device kernel (bh_kda_1pass_reader.cpp) |
| `tt_strata/kernels/cpp/bh_kda_1pass_writer.cpp` | ours |  | 30 | 2 | Tensix device kernel (bh_kda_1pass_writer.cpp) |
| `tt_strata/kernels/cpp/bh_kda_fscale_concat.cpp` | ours |  | 70 | 5 | Tensix device kernel (bh_kda_fscale_concat.cpp) |
| `tt_strata/kernels/cpp/bh_kda_gnorm_compute.cpp` | ours |  | 59 | 16 | Tensix device kernel (bh_kda_gnorm_compute.cpp) |
| `tt_strata/kernels/cpp/bh_kda_gnorm_reader.cpp` | ours |  | 44 | 3 | Tensix device kernel (bh_kda_gnorm_reader.cpp) |
| `tt_strata/kernels/cpp/bh_kda_gnorm_writer.cpp` | ours |  | 11 | 3 | Tensix device kernel (bh_kda_gnorm_writer.cpp) |
| `tt_strata/kernels/cpp/bh_kda_step_compute.cpp` | ours |  | 147 | 22 | Tensix device kernel (bh_kda_step_compute.cpp) |
| `tt_strata/kernels/cpp/bh_kda_step_reader.cpp` | ours |  | 116 | 3 | Tensix device kernel (bh_kda_step_reader.cpp) |
| `tt_strata/kernels/cpp/bh_kda_step_writer.cpp` | ours |  | 20 | 3 | Tensix device kernel (bh_kda_step_writer.cpp) |
| `tt_strata/kernels/cpp/bh_local_max16.cpp` | ours |  | 63 | 5 | Tensix device kernel (bh_local_max16.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_mix_compute.cpp` | ours |  | 16 | 3 | Tensix device kernel (bh_mhc_mix_compute.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_mix_reader.cpp` | ours |  | 38 | 3 | Tensix device kernel (bh_mhc_mix_reader.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_mix_writer.cpp` | ours |  | 12 | 4 | Tensix device kernel (bh_mhc_mix_writer.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_proj_partial_compute.cpp` | ours |  | 25 | 5 | Tensix device kernel (bh_mhc_proj_partial_compute.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_proj_partial_reader.cpp` | ours |  | 61 | 2 | Tensix device kernel (bh_mhc_proj_partial_reader.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_proj_partial_writer.cpp` | ours |  | 17 | 5 | Tensix device kernel (bh_mhc_proj_partial_writer.cpp) |
| `tt_strata/kernels/cpp/bh_mhc_rms_flat_reader.cpp` | ours |  | 55 | 3 | Tensix device kernel (bh_mhc_rms_flat_reader.cpp) |
| `tt_strata/kernels/cpp/bh_mla_prep_pack.cpp` | ours |  | 218 | 29 | Tensix device kernel (bh_mla_prep_pack.cpp) |
| `tt_strata/kernels/cpp/bh_moe_bucket.cpp` | ours |  | 92 | 6 | Tensix device kernel (bh_moe_bucket.cpp) |
| `tt_strata/kernels/cpp/bh_moe_scatter.cpp` | ours |  | 94 | 3 | Tensix device kernel (bh_moe_scatter.cpp) |
| `tt_strata/kernels/cpp/bh_rar_v2_compute.cpp` | ours |  | 42 | 7 | Tensix device kernel (bh_rar_v2_compute.cpp) |
| `tt_strata/kernels/cpp/bh_rar_v2_reader.cpp` | ours |  | 39 | 4 | Tensix device kernel (bh_rar_v2_reader.cpp) |
| `tt_strata/kernels/cpp/bh_rar_v2_writer.cpp` | ours |  | 97 | 9 | Tensix device kernel (bh_rar_v2_writer.cpp) |
| `tt_strata/kernels/cpp/bh_reduce_add_rmsnorm_compute.cpp` | ours |  | 77 | 7 | Tensix device kernel (bh_reduce_add_rmsnorm_compute.cpp) |
| `tt_strata/kernels/cpp/bh_reduce_add_rmsnorm_reader.cpp` | ours |  | 116 | 8 | Tensix device kernel (bh_reduce_add_rmsnorm_reader.cpp) |
| `tt_strata/kernels/cpp/bh_reduce_add_rmsnorm_writer.cpp` | ours |  | 41 | 4 | Tensix device kernel (bh_reduce_add_rmsnorm_writer.cpp) |
| `tt_strata/kernels/cpp/bh_sinkhorn_fpu_compute.cpp` | ours |  | 26 | 12 | Tensix device kernel (bh_sinkhorn_fpu_compute.cpp) |
| `tt_strata/kernels/cpp/bh_sinkhorn_fpu_reader.cpp` | ours |  | 60 | 3 | Tensix device kernel (bh_sinkhorn_fpu_reader.cpp) |
| `tt_strata/kernels/cpp/bh_sinkhorn_fpu_writer.cpp` | ours |  | 98 | 6 | Tensix device kernel (bh_sinkhorn_fpu_writer.cpp) |
| `tt_strata/kernels/cpp/bh_sinkhorn_mhc.cpp` | ours |  | 106 | 14 | Tensix device kernel (bh_sinkhorn_mhc.cpp) |
| `tt_strata/kernels/cpp/bh_sinkhorn_mhc_batch.cpp` | ours |  | 98 | 7 | Tensix device kernel (bh_sinkhorn_mhc_batch.cpp) |
| `tt_strata/kernels/cpp/bh_sinkhorn_reduce_4x4.cpp` | ours |  | 147 | 8 | Tensix device kernel (bh_sinkhorn_reduce_4x4.cpp) |
| `tt_strata/kernels/cpp/bh_softmax_topk.cpp` | ours |  | 199 | 6 | Tensix device kernel (bh_softmax_topk.cpp) |
| `tt_strata/kernels/cpp/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | compute kernel helpers from XylolabsInc/tensix-kernels |
| `tt_strata/kernels/cpp/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | Tensix device kernel (fast_rmsnorm_compute.cpp) |
| `tt_strata/kernels/cpp/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | Tensix device kernel (fast_rmsnorm_reader.cpp) |
| `tt_strata/kernels/cpp/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | Tensix device kernel (fast_rmsnorm_writer.cpp) |
| `tt_strata/kernels/cpp/ple_gather_160.cpp` | ours |  | 203 | 5 | Tensix device kernel (ple_gather_160.cpp) |
| `tt_strata/kernels/cpp/strata_compat.h` | ours |  | 28 | 11 | Tensix device kernel (strata_compat.h) |
| `tt_strata/kernels/cpp/strata_fwht128.cpp` | ours |  | 120 | 13 | Tensix device kernel (strata_fwht128.cpp) |
| `tt_strata/kernels/cpp/strata_moe_dn.cpp` | ours |  | 545 | 28 | Tensix device kernel (strata_moe_dn.cpp) |
| `tt_strata/kernels/cpp/strata_moe_dn_bfp4_batch.cpp` | ours |  | 112 | 14 | Tensix device kernel (strata_moe_dn_bfp4_batch.cpp) |
| `tt_strata/kernels/cpp/strata_moe_dn_mckp_batch.cpp` | ours |  | 187 | 18 | Tensix device kernel (strata_moe_dn_mckp_batch.cpp) |
| `tt_strata/kernels/cpp/strata_moe_gu.cpp` | ours |  | 623 | 35 | Tensix device kernel (strata_moe_gu.cpp) |
| `tt_strata/kernels/cpp/strata_moe_gu_bfp4_batch.cpp` | ours |  | 247 | 17 | Tensix device kernel (strata_moe_gu_bfp4_batch.cpp) |
| `tt_strata/kernels/cpp/strata_moe_gu_mckp_batch.cpp` | ours |  | 333 | 20 | Tensix device kernel (strata_moe_gu_mckp_batch.cpp) |
| `tt_strata/kernels/ple_gather_160.py` | ours |  | 134 | 9 | Tensix kernel launcher (ple_gather_160.py) |
| `tt_strata/kernels/strata_format.py` | ours |  | 3 | 1 | Tensix kernel launcher (strata_format.py) |
| `tt_strata/kernels/strata_moe.py` | ours |  | 884 | 45 | Tensix kernel launcher (strata_moe.py) |
| `tt_strata/kernels/strata_moe_prefill.py` | ours |  | 287 | 23 | Tensix kernel launcher (strata_moe_prefill.py) |
| `tt_strata/packers/__init__.py` | ours |  | 2 | 1 | Blackhole Strata weight packer (__init__.py) |
| `tt_strata/packers/pack_glm53_mckp.py` | ours |  | 184 | 11 | Blackhole Strata weight packer (pack_glm53_mckp.py) |
| `tt_strata/packers/pack_qwen38_full.py` | ours |  | 192 | 8 | Blackhole Strata weight packer (pack_qwen38_full.py) |
| `tt_strata/packers/prepack_bfp4_bh_ep4.py` | ours |  | 96 | 4 | Blackhole Strata weight packer (prepack_bfp4_bh_ep4.py) |
| `tt_strata/packers/prepack_glm53_bh_ep4.py` | ours |  | 111 | 4 | Blackhole Strata weight packer (prepack_glm53_bh_ep4.py) |
| `tt_strata/packers/transcode_ling32_strata.py` | ours |  | 231 | 9 | Blackhole Strata weight packer (transcode_ling32_strata.py) |
| `tt_strata/quant/__init__.py` | ours |  | 2 | 1 | Strata quantization and MCKP tool (__init__.py) |
| `tt_strata/quant/build_strata.py` | ours |  | 277 | 4 | Strata quantization and MCKP tool (build_strata.py) |
| `tt_strata/quant/eval_strata.py` | ours |  | 102 | 2 | Strata quantization and MCKP tool (eval_strata.py) |
| `tt_strata/quant/mckp_plan.py` | ours |  | 123 | 2 | Strata quantization and MCKP tool (mckp_plan.py) |
| `tt_strata/quant/pack_sidecars.py` | ours |  | 138 | 3 | Strata quantization and MCKP tool (pack_sidecars.py) |
| `tt_strata/quant/shard_strata.py` | ours |  | 140 | 3 | Strata quantization and MCKP tool (shard_strata.py) |
| `tt_strata/runners/__init__.py` | ours |  | 2 | 1 | 4-chip Blackhole Strata runner (__init__.py) |
| `tt_strata/runners/bh_kda_mla.py` | ours |  | 1088 | 21 | 4-chip Blackhole Strata runner (bh_kda_mla.py) |
| `tt_strata/runners/bh_tp4_ops.py` | ours |  | 365 | 14 | 4-chip Blackhole Strata runner (bh_tp4_ops.py) |
| `tt_strata/runners/glm53_runner.py` | ours |  | 465 | 10 | 4-chip Blackhole Strata runner (glm53_runner.py) |
| `tt_strata/runners/ling32_runner.py` | ours |  | 449 | 11 | 4-chip Blackhole Strata runner (ling32_runner.py) |
| `tt_strata/runners/paths.py` | ours |  | 34 | 2 | 4-chip Blackhole Strata runner (paths.py) |
| `tt_strata/runners/qwen38_runner.py` | ours |  | 1080 | 15 | 4-chip Blackhole Strata runner (qwen38_runner.py) |
| `tt_strata/verify/__init__.py` | ours |  | 2 | 1 | CPU FP32 parity verifier (__init__.py) |
| `tt_strata/verify/verify_glm53_cpu_ref.py` | ours |  | 87 | 5 | CPU FP32 parity verifier (verify_glm53_cpu_ref.py) |
| `tt_strata/verify/verify_ling32_cpu_ref.py` | ours |  | 86 | 5 | CPU FP32 parity verifier (verify_ling32_cpu_ref.py) |
| `tt_strata/verify/verify_qwen38_cpu_ref.py` | ours |  | 210 | 8 | CPU FP32 parity verifier (verify_qwen38_cpu_ref.py) |
| `tt_strata/wave2/__init__.py` | ours |  | 4 | 0 | Wave 2 4-chip Blackhole packer and runner (__init__.py) |
| `tt_strata/wave2/bh_store.py` | ours |  | 208 | 0 | Wave 2 4-chip Blackhole packer and runner (bh_store.py) |
| `tt_strata/wave2/cpu_reference.py` | ours |  | 163 | 0 | Wave 2 4-chip Blackhole packer and runner (cpu_reference.py) |
| `tt_strata/wave2/device_runtime.py` | ours |  | 476 | 0 | Wave 2 4-chip Blackhole packer and runner (device_runtime.py) |
| `tt_strata/wave2/kernels/mixed_down.cpp` | ours |  | 214 | 0 | Wave 2 Tensix device kernel (mixed_down.cpp) |
| `tt_strata/wave2/kernels/mixed_layout.h` | ours |  | 18 | 0 | Wave 2 Tensix device kernel (mixed_layout.h) |
| `tt_strata/wave2/mixed_prefill.py` | ours |  | 60 | 0 | Wave 2 4-chip Blackhole packer and runner (mixed_prefill.py) |
| `tt_strata/wave2/model_specs.py` | ours |  | 130 | 0 | Wave 2 4-chip Blackhole packer and runner (model_specs.py) |
| `tt_strata/wave2/nemotron_super_120b_4chip.py` | ours |  | 7 | 0 | Wave 2 4-chip Blackhole packer and runner (nemotron_super_120b_4chip.py) |
| `tt_strata/wave2/qwen35_122b_4chip.py` | ours |  | 6 | 0 | Wave 2 4-chip Blackhole packer and runner (qwen35_122b_4chip.py) |
| `tt_strata/wave2/run_stream_pack.py` | ours |  | 278 | 0 | Wave 2 4-chip Blackhole packer and runner (run_stream_pack.py) |
| `tt_strata/wave2/runner_common.py` | ours |  | 183 | 0 | Wave 2 4-chip Blackhole packer and runner (runner_common.py) |
| `tt_strata/wave2/solar_kda.py` | ours |  | 187 | 0 | Wave 2 4-chip Blackhole packer and runner (solar_kda.py) |
| `tt_strata/wave2/strata_moe_4chip_runner.py` | ours |  | 6 | 0 | Wave 2 4-chip Blackhole packer and runner (strata_moe_4chip_runner.py) |
