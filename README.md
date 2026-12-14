<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tt-strata</h1>

<p align="center"><b>Large MoE models on four Tenstorrent Blackhole chips</b></p>

<p align="center">
  <img alt="Strata v1.2: supported" src="https://img.shields.io/badge/Strata%20v1.2-supported-41B9B9">
  <img alt="Ling-3.2-air: runs on 4 chips" src="https://img.shields.io/badge/Ling--3.2--air-runs%20on%204%20chips-41B9B9">
  <img alt="Qwen3.8-Flash-Next: runs on 4 chips" src="https://img.shields.io/badge/Qwen3.8--Flash--Next-runs%20on%204%20chips-41B9B9">
  <img alt="GLM-5.3-Flash: runs on 4 chips" src="https://img.shields.io/badge/GLM--5.3--Flash-runs%20on%204%20chips-41B9B9">
  <br>
  <img alt="Tenstorrent Blackhole p300c" src="https://img.shields.io/badge/Tenstorrent-Blackhole%20p300c-6C3BAA">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="ttnn 0.83.0" src="https://img.shields.io/badge/ttnn-0.83.0-6C3BAA">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

[Hugging Face](https://huggingface.co/Xylolabs)

Strata v1.2 mixed-precision quantization, zero-semaphore Tenstorrent Blackhole device kernels, and 4-chip `TP4+EP4`
inference runners for large Mixture-of-Experts models on stock `tt-metal` and `ttnn`.

## Measured results on TT-QuietBox 2

Measured on a TT-QuietBox 2 (4 x Blackhole `p300c`, `1x4 FABRIC_1D_RING`, stock clocks, traced plain decode,
batch 1, MTP off, `ttnn` 0.83.0, 4 Hz board `hwmon` telemetry). Each model is compared layer by layer against its
full-model pure-PyTorch CPU FP32 reference in [`tt_strata/verify/`](tt_strata/verify/).

| Model | Params | Expert Codec | Decode d0 (tok/s) | Decode d4096 (tok/s) | Prefill pp512 (tok/s) | Power at d0 (W) | Energy at d0 (J/tok) | DRAM (GiB/chip) | Final-layer PCC | Top-5 Overlap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `inclusionAI/Ling-3.2-air` | 100B+ (42L) | `BFP4_R` | 86.45 | 84.52 | 578.46 | 189.6 | 2.193 | 17.50 | 0.9908 | 5/5 |
| `Qwen/Qwen3.8-Flash-Next` | 185B (48L) | `BFP4_R` + INT4 PLE | 61.34 | 60.07 | 444.76 | 196.4 | 3.202 | 25.39 | 0.9990 | 5/5 |
| `zai-org/GLM-5.3-Flash` | 320B (45L) | MCKP `S3_K`/`S2_K` | 27.18 | 26.64 | 220.23 | 196.4 | 7.224 | 28.19 | 0.9925 | 5/5 |

All three runs match top-1 greedy prediction against their CPU FP32 reference (`Qwen3.8-Flash-Next` matches all 5
of the top-5 token IDs in rank order across the 248,320-token vocabulary with logits PCC `0.9935`;
`GLM-5.3-Flash` reaches logits PCC `0.9950`; `Ling-3.2-air` reaches logits PCC `0.9796`).

### Wave 2: 100B-250B models on four chips

Measured on the same TT-QuietBox 2 (`1x4 FABRIC_1D_RING`, traced plain decode, batch 1, MTP off, `max_seq=8192`,
zero host activation hops, 4-chip `hwmon` power). Every row passes `32/32` eager-vs-traced token parity and `8/8`
prompt checks across English, Korean, arithmetic, and Python.

| Model | Params | Mode | Decode d0 (tok/s) | Decode d4096 (tok/s) | Prefill pp512 (tok/s) | Power at d0 (W) | Energy at d0 (J/tok) | DRAM (GiB/chip) | Eager vs Traced | Quality |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-122B-A10B` | 122B (48L) | `BFP4_R` | 34.89 | 34.66 | 457.86 | 172.7 | 4.95 | 17.12 | 32/32 | 8/8 |
| `upstage/Solar-Open-100B` | 100B (48L) | `BFP4_R` | 32.35 | 31.12 | 419.29 | 177.0 | 5.47 | 14.68 | 32/32 | 8/8 |
| `zai-org/GLM-4.5-Air` | 106B (46L) | `BFP4_R` | 31.84 | 30.36 | 464.80 | 174.8 | 5.49 | 15.29 | 32/32 | 8/8 |
| `stepfun-ai/Step-3.7-Flash` | 196B (45L) | MCKP `3.25` | 18.72 | 18.71 | 280.87 | 171.6 | 9.16 | 20.00 | 32/32 | 8/8 |
| `upstage/Solar-Open2-250B` | 250B (48L) | MCKP `3.10` | 17.00 | 16.94 | 221.35 | 173.0 | 10.17 | 24.50 | 32/32 | 8/8 |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | 120B (88L) | `BFP4_R` | 14.65 | 14.57 | 328.51 | 175.4 | 11.98 | 17.70 | 32/32 | 8/8 |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | 120B (88L) | `BFP4_R` | 14.62 | 14.58 | 325.02 | 170.1 | 11.63 | 17.70 | 32/32 | 8/8 |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | 235B (94L) | MCKP `3.25` | 10.96 | 10.65 | 140.80 | 168.4 | 15.36 | 24.11 | 32/32 | 8/8 |
| `mistralai/Devstral-2-123B-Instruct-2512` | 123B (88L) | `BFP4` TP4 | 8.92 | 8.69 | 288.30 | 220.9 | 24.75 | 17.61 | 32/32 | 8/8 |
| `LGAI-EXAONE/K-EXAONE-236B-A23B` | 236B (48L) | MCKP `3.25` | 7.01 | 7.05 | 197.73 | 170.5 | 24.33 | 23.99 | 32/32 | 8/8 |

## Architecture

| Subpackage | Contents |
|---|---|
| `tt_strata/format/` | `.strata` v1.2 superblock codecs (`S1.5`, `S2_K`, `S3_K`, `S4_K`, `S5_K`, `S6_K`, `S2_E8P`, `S8_K`), 256x8 E8P lattice codebook, FWHT-128 rotation, Hessian-guided quantization with alternating scale refinement, 16 KiB-aligned container writer and SHA-256 reader (`strata_core.py`), plus Tensix tile packing and CPU reference MoE (`tensix_format.py`) |
| `tt_strata/quant/` | Generic Tensix DRAM-budget Lagrangian MCKP codec planner (`mckp_plan.py`), single-GPU and sharded multi-GPU `.strata` v1.2 builders (`build_strata.py`, `shard_strata.py`), tokenizer / vision / PLE GGUF sidecar packer (`pack_sidecars.py`), and teacher-forced KL evaluator (`eval_strata.py`) |
| `tt_strata/kernels/` | Self-contained zero-semaphore Blackhole device kernels (`cpp/*.cpp`) and Python launchers: mixed-precision Strata MoE decode and batched prefill (`strata_moe.py`, `strata_moe_prefill.py`), hardware-FPU 1-pass and 2-pass KDA recurrence (`bh_kda_fast.py`), 4-stream Sinkhorn-Knopp mHC (`bh_sinkhorn_mhc.py`), dual-NOC reduce-add-RMSNorm, MLA prep/pack, clamped SwiGLU, gated add, shard argmax, GDN gates (`bh_fast_aux.py`), group-limited sigmoid routing (`bh_group_router.py`), and 160-dim PLE gather (`ple_gather_160.py`) |
| `tt_strata/runners/` | 4-chip `TP4+EP4`, `TP2+PP2`, and `PP4` runners for `Qwen/Qwen3.8-Flash-Next` (`qwen38_runner.py`), `inclusionAI/Ling-3.2-air` (`ling32_runner.py`), and `zai-org/GLM-5.3-Flash` (`glm53_runner.py`), shared Megatron TP4+EP4 mesh ops (`bh_tp4_ops.py`), KDA/MLA/mHC blocks (`bh_kda_mla.py`), and configurable paths (`paths.py`) |
| `tt_strata/packers/` | Streaming FP8/BF16 to Blackhole store packers (`pack_qwen38_full.py`, `transcode_ling32_strata.py`, `pack_glm53_mckp.py`) and offline EP4 bank prepackers with `gu_ps` paired splitting (`prepack_bfp4_bh_ep4.py`, `prepack_glm53_bh_ep4.py`) |
| `tt_strata/verify/` | Pure-PyTorch CPU FP32 layer-by-layer parity verifiers (`verify_ling32_cpu_ref.py`, `verify_qwen38_cpu_ref.py`, `verify_glm53_cpu_ref.py`) |
| `tt_strata/generic/` | Architecture adapters (`arch_adapters.py`), generic Strata codecs (`codecs.py`), EP4 placement planner (`layout.py`), and shard-by-shard rank store builder (`stream_pack_strata_ep4.py`) |
| `tt_strata/wave2/` | Streaming 100B-250B EP4 packer (`run_stream_pack.py`, `bh_store.py`), unified 4-chip `TP4+EP4` runtime (`device_runtime.py`, `runner_common.py`, `model_specs.py`), multicore `SolarKDA` (`solar_kda.py`), and batched `IT=40/48/64` mixed-codec down-projection kernel (`mixed_prefill.py`, `kernels/mixed_down.cpp`, `kernels/mixed_layout.h`) |

## Quickstart

### Install

```bash
pip install -e ".[dev]"          # host format, MCKP planner, and unit tests
pip install -e ".[quant]"        # .strata v1.2 quantization and container packing
pip install -e ".[tensix]"       # Tenstorrent Blackhole runners (Linux x86_64, Python 3.12, ttnn==0.83.0)
```

### Plan a Tensix DRAM budget with MCKP

```bash
tt-strata-mckp   --dram-budget-gib 28.0   --backbone-gib 10.0   --layers 40 --experts 256 --hidden-dim 2048 --inter-dim 512   --family all_strata   --out mckp_plan.json
```

### Run 4-chip Blackhole `TP4+EP4` inference

Set `TENSIX_KERNELS` (optional external `tensix-kernels` checkout for `dense_reader` / `gated_delta` / `attention`)
and point each runner at its packed store, compile cache, and `1x4` mesh graph descriptor:

```bash
python -m tt_strata.runners.ling32_runner   --store /path/to/ling32_store   --cache-dir /path/to/ttnn-cache   --mgd /path/to/p300_x2_1x4_mesh_graph_descriptor.textproto   --mode tp4ep4 --fabric FABRIC_1D_RING --trace --bench
```

Replace `ling32_runner` with `qwen38_runner` or `glm53_runner` for `Qwen3.8-Flash-Next` or `GLM-5.3-Flash`.
For the ten Wave 2 models (`100B`-`250B`), stream-pack one raw shard at a time and launch the 4-chip runner:

```bash
tt-strata-wave2-pack --model solar_open2_250b --out /path/to/store --delete-raw-shards
tt-strata-wave2-run --model solar_open2_250b --store /path/to/store \
  --mgd /path/to/p300_x2_1x4_mesh_graph_descriptor.textproto \
  --kernels /path/to/tensix-kernels --max-seq 8192 --trace --check-trace --quality --bench
```

Compare dumped silicon checkpoints against CPU FP32 with:

```bash
python -m tt_strata.verify.verify_ling32_cpu_ref   --store /path/to/ling32_store   --checkpoints /path/to/bh_ling32_checkpoints.pt   --out-json ling32_parity.json
```

### Run host tests

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q
```

## Related releases

- **Hugging Face Strata models**: [Xylolabs/Qwen4-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-Strata), [Xylolabs/Qwen3.6-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Strata)
- **Hugging Face Kernel Hub**: [Xylolabs/strata-moe](https://huggingface.co/kernels/Xylolabs/strata-moe), [Xylolabs/sinkhorn-mhc](https://huggingface.co/kernels/Xylolabs/sinkhorn-mhc), [Xylolabs/gdn-gates-sfpu](https://huggingface.co/kernels/Xylolabs/gdn-gates-sfpu)
- **Companion repositories**: [XylolabsInc/tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), [XylolabsInc/tensix-runner](https://github.com/XylolabsInc/tensix-runner)

## Development & License

See [DEVELOPMENT.md](DEVELOPMENT.md) for testing and contribution conventions.

Apache License, Version 2.0 ([LICENSE](LICENSE)). Attribution and per-file provenance are recorded in
[NOTICE](NOTICE) and [ORIGINS.md](ORIGINS.md).
