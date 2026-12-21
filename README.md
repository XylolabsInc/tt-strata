<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tt-strata</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/strata-quants-6b13c94c33d79537dc9e2c7d"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Strata packs MoE weights in mixed precision and runs them across four Tenstorrent Blackhole chips. [Prepare the model store and mesh descriptor](#quick-start), then benchmark Ling.

```sh
python -m tt_strata.runners.ling32_runner --store /path/to/ling32_store \
  --cache-dir /path/to/ttnn-cache --mgd /path/to/p300_x2_1x4_mesh_graph_descriptor.textproto \
  --mode tp4ep4 --fabric FABRIC_1D_RING --trace --bench
```

Ling-3.2-air decoded [86.45 tokens/s](#measured-results-on-tt-quietbox-2) from an empty context on four Blackhole p300c chips, with BFP4_R experts, batch 1, traced decode and MTP off.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/strata-quants-6b13c94c33d79537dc9e2c7d) · [Xylolabs](https://xylolabs.com)

## Measured results on TT-QuietBox 2

TT-QuietBox 2 (4 x Blackhole `p300c`, `1x4 FABRIC_1D_RING`, stock clocks, traced plain decode, batch 1, MTP off, `ttnn` 0.83.0, 4 Hz board `hwmon` telemetry), compared layer by layer against full-model PyTorch CPU FP32 references in [`tt_strata/verify/`](tt_strata/verify/). All three Wave 1 models match top-1 greedy CPU FP32 predictions (logits PCC: `0.9935` for `Qwen3.8-Flash-Next` with exact top-5 rank order, `0.9950` for `GLM-5.3-Flash`, `0.9796` for `Ling-3.2-air`).

| Model | Params | Expert Codec | Decode d0 (tok/s) | Decode d4096 (tok/s) | Prefill pp512 (tok/s) | Power d0 (W) | Energy d0 (J/tok) | DRAM (GiB/chip) | Final PCC | Top-5 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `inclusionAI/Ling-3.2-air` | 100B+ (42L) | `BFP4_R` | 86.45 | 84.52 | 578.46 | 189.6 | 2.193 | 17.50 | 0.9908 | 5/5 |
| `Qwen/Qwen3.8-Flash-Next` | 185B (48L) | `BFP4_R` + INT4 PLE | 61.34 | 60.07 | 444.76 | 196.4 | 3.202 | 25.39 | 0.9990 | 5/5 |
| `zai-org/GLM-5.3-Flash` | 320B (45L) | MCKP `S3_K`/`S2_K` | 27.18 | 26.64 | 220.23 | 196.4 | 7.224 | 28.19 | 0.9925 | 5/5 |

Wave 2 (`max_seq=8192`, same QuietBox 2 setup; every row matches `32/32` eager-vs-traced tokens and passes `8/8` EN/KO/math/Python prompts):

| Model | Params | Mode | Decode d0 (tok/s) | Decode d4096 (tok/s) | Prefill pp512 (tok/s) | Power d0 (W) | Energy d0 (J/tok) | DRAM (GiB/chip) | Eager/Traced | Quality |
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

## Package layout

| Subpackage | Contents |
|---|---|
| `tt_strata/format/` | `.strata` v1.2 codecs (`S1.5` to `S8_K`, `S2_E8P`), FWHT-128 rotation, 16 KiB-aligned container (`strata_core.py`), Tensix tile packing |
| `tt_strata/quant/` | DRAM-budget MCKP codec planner (`mckp_plan.py`), single-GPU and sharded `.strata` v1.2 builders, sidecar packer, KL evaluator |
| `tt_strata/kernels/` | Zero-semaphore Blackhole C++ kernels (Strata MoE decode/prefill, FPU KDA recurrence, Sinkhorn mHC, reduce-add-RMSNorm, routing, PLE gather) |
| `tt_strata/runners/` | 4-chip `TP4+EP4`, `TP2+PP2`, and `PP4` runners for `Ling-3.2-air`, `Qwen3.8-Flash-Next`, and `GLM-5.3-Flash`, plus Megatron mesh ops |
| `tt_strata/packers/` | Streaming FP8/BF16-to-Blackhole store packers and offline EP4 bank prepackers |
| `tt_strata/verify/` | Pure-PyTorch CPU FP32 layer-by-layer parity checks |
| `tt_strata/generic/` | Architecture adapters, generic Strata codecs, EP4 placement planner, shard-by-shard store builder |
| `tt_strata/wave2/` | Streaming 100B-250B EP4 packer, unified 4-chip `TP4+EP4` runtime, multicore `SolarKDA`, batched mixed-codec down-projection kernel |

## Quick start

```bash
pip install -e ".[dev]"          # host format, MCKP planner, unit tests
pip install -e ".[quant]"        # .strata v1.2 quantization and container packing
pip install -e ".[tensix]"       # Blackhole runners (Linux x86_64, Python 3.12, ttnn==0.83.0)

# Plan a DRAM budget with MCKP
tt-strata-mckp --dram-budget-gib 28.0 --backbone-gib 10.0 \
  --layers 40 --experts 256 --hidden-dim 2048 --inter-dim 512 --family all_strata --out mckp_plan.json

# Run 4-chip TP4+EP4 (swap ling32_runner for qwen38_runner or glm53_runner; set TENSIX_KERNELS if using tensix-kernels)
python -m tt_strata.runners.ling32_runner \
  --store /path/to/ling32_store --cache-dir /path/to/ttnn-cache \
  --mgd /path/to/p300_x2_1x4_mesh_graph_descriptor.textproto \
  --mode tp4ep4 --fabric FABRIC_1D_RING --trace --bench

# Stream-pack and run a Wave 2 model (100B-250B)
tt-strata-wave2-pack --model solar_open2_250b --out /path/to/store --delete-raw-shards
tt-strata-wave2-run --model solar_open2_250b --store /path/to/store \
  --mgd /path/to/p300_x2_1x4_mesh_graph_descriptor.textproto \
  --kernels /path/to/tensix-kernels --max-seq 8192 --trace --check-trace --quality --bench

# Compare silicon checkpoints to CPU FP32, or run host unit tests
python -m tt_strata.verify.verify_ling32_cpu_ref --store /path/to/ling32_store \
  --checkpoints /path/to/bh_ling32_checkpoints.pt --out-json ling32_parity.json
PYTHONDONTWRITEBYTECODE=1 pytest -q
```

HF Strata releases: [Qwen4-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-Strata), [Qwen3.6-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Strata). Kernel Hub: [strata-moe-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/strata-moe-Tenstorrent-Tensix), [sinkhorn-mhc-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/sinkhorn-mhc-Tenstorrent-Tensix), [gdn-gates-sfpu-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/gdn-gates-sfpu-Tenstorrent-Tensix).

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
