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
  <a href="#quickstart-for-agents"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

tt-strata runs large language models, most of them mixture-of-experts models above 100B parameters, on the four Blackhole p300c chips of a TT-QuietBox 2. Routed experts are packed with mixed-precision Strata codecs to fit the chips' DRAM; attention is split across the chips and each chip holds a quarter of the experts (TP4+EP4).

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tt-strata for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names: use the CPU environment without ttnn.
4. Run the smoke test. It should end with:
   0edfb3191a52101818055cf9f5edd907d119324944d0c5019e6a1ee22f6debe1  plan.json
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Plan expert codecs for my model's layer and expert counts under a 100 GiB budget."
- "Pack NemoChonk-Nano-95B and benchmark it on my QuietBox 2."

Planning, packing and the host tests run on a CPU. The runners need all four chips of a TT-QuietBox 2 and large downloads, and the agent asks before either. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Speedup over the first build

Our first build (2026-12-12) ran each p300c board as a separate 2-chip mesh, passed activations between the boards through host shared memory and prefilled the MoE layers one token at a time. Since 2026-12-14 the runtime puts all four chips on one `1x4` ring, keeps activations on the device and batches prefill. Both builds use the same expert codecs on the same machine: 125 W per chip, traced decode, batch 1, MTP off.

| Model | Decode, empty context (tok/s) | Decode at 4,096 tokens (tok/s) | Prefill, 512 tokens (tok/s) | Decode energy, empty context (J/token) |
|---|---:|---:|---:|---:|
| Ling-3.2-air | 13.63 → 86.45 (6.34×) | 13.63 → 84.52 (6.20×) | 5.27 → 578.46 (110×) | 11.86 → 2.19 |
| GLM-5.3-Flash | 6.29 → 27.18 (4.32×) | 6.26 → 26.64 (4.26×) | not measured → 220.23 | 26.28 → 7.22 |
| Qwen3.8-Flash-Next | 30.40 → 61.34 (2.02×) | 30.01 → 60.07 (2.00×) | 6.73 → 444.76 (66×) | 5.64 → 3.20 |

The other models below have no baseline measured: their first runs already used the current runtime.

## Results

TT-QuietBox 2, four Blackhole p300c chips on one `1x4` mesh (`FABRIC_1D_RING`), `ttnn` 0.83.0, traced decode, batch 1, MTP off. Decode generates 128 tokens near the start of the context (d0) or at positions 4,096 to 4,223 (d4096). For d4096 the first six rows prefill a short prompt and move the position forward; the last ten prefill all 4,096 tokens. Energy comes from the chips' `hwmon` power sensors, read at 4 Hz and summed over all four, at the stock 125 W per-chip limit.

| Model | Params | Experts | GiB/chip | Prefill pp512 (tok/s) | Decode d0 (tok/s) | Decode d4096 (tok/s) | J/token d0 |
|---|---:|---|---:|---:|---:|---:|---:|
| Ling-3.2-air | 100B+ | BFP4_R | 17.50 | 578.46 | 86.45 | 84.52 | 2.19 |
| Qwen3.8-Flash-Next | 185B | BFP4_R, INT4 PLE | 25.39 | 444.76 | 61.34 | 60.07 | 3.20 |
| GLM-5.3-Flash | 320B | MCKP 2.60 | 28.19 | 220.23 | 27.18 | 26.64 | 7.22 |
| hydra-1-flash | 321B | MCKP 2.87 | 30.25 | 216.26 | 25.65 | 25.51 | 7.78 |
| NemoChonk-Nano-95B-A7B-Preview | 95B | BFP8, lossless from MXFP4 | 24.96 | 552.17 | 33.33 | 28.06 | 5.06 |
| NemoChonk-Flash-422B-A24B-Preview | 422B | S2_K | 31.40 | 168.37 | 14.12 | 12.68 | 12.50 |
| Qwen3.5-122B-A10B | 122B | BFP4_R | 17.12 | 457.86 | 34.89 | 34.66 | 4.95 |
| Solar-Open-100B | 100B | BFP4_R | 14.68 | 419.29 | 32.35 | 31.12 | 5.47 |
| GLM-4.5-Air | 106B | BFP4_R | 15.29 | 464.80 | 31.84 | 30.36 | 5.49 |
| Step-3.7-Flash | 196B | MCKP 3.25 | 20.00 | 280.87 | 18.72 | 18.71 | 9.16 |
| Solar-Open2-250B | 250B | MCKP 3.10 | 24.50 | 221.35 | 17.00 | 16.94 | 10.17 |
| NVIDIA-Nemotron-3-Super-120B-A12B | 120B | BFP4_R | 17.70 | 328.51 | 14.65 | 14.57 | 11.98 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B (text) | 120B | BFP4_R | 17.70 | 325.02 | 14.62 | 14.58 | 11.63 |
| Qwen3-235B-A22B-Instruct-2507 | 235B | MCKP 3.25 | 24.11 | 140.80 | 10.96 | 10.65 | 15.36 |
| Devstral-2-123B-Instruct-2512 (dense, TP4) | 123B | BFP4 | 17.61 | 288.30 | 8.92 | 8.69 | 24.75 |
| K-EXAONE-236B-A23B | 236B | MCKP 3.25 | 23.99 | 197.73 | 7.01 | 7.05 | 24.33 |

In MCKP rows each expert gets its own codec (S3_K, S2_K or BFP4_R), chosen to fit a DRAM budget; the number is the average expert bit width. The last ten rows use the generic runner with `max_seq` 8192.

### Decode options

These options shorten a decode step without changing its output. We ran each model with them off, on, on and off again in one process at 125 W per chip. All four runs produced the same 128 tokens at each depth, and layer outputs and logits for a short fixed prompt matched bit for bit.

| Model | Decode d0, off → on (tok/s) | Decode d4096, off → on (tok/s) | J/token d0, off → on |
|---|---:|---:|---:|
| NemoChonk-Nano-95B-A7B-Preview | 26.36 → 33.33 (+26.5%) | 21.57 → 28.06 (+30.1%) | 6.32 → 5.06 |
| NemoChonk-Flash-422B-A24B-Preview | 11.78 → 14.12 (+19.9%) | 10.31 → 12.68 (+23.0%) | 14.87 → 12.50 |
| Devstral-2-123B-Instruct-2512 | 11.74 → 13.34 (+13.6%) | 11.34 → 12.81 (+12.9%) | 20.72 → 18.90 |

| Variable | What it does | On by default for |
|---|---|---|
| `STRATA_PACK_DECODE_CCL` | sends only the valid row of each tile in the all-gather | the runners for Ling-3.2-air, Qwen3.8-Flash-Next (with `--fast-kernels`), GLM-5.3-Flash, hydra-1-flash and NemoChonk; Devstral-2 |
| `STRATA_REUSE_TRACE_INPUTS` | reuses the host input buffers between traced steps | the same runners, without Devstral-2 |
| `STRATA_TILE_GDP`, `STRATA_DSA_ROW_IO`, `STRATA_FUSED_WIDE` | keep GDP heads in tiles, read only the score rows for the sparse mask, and fuse the three-stream residual | NemoChonk |
| `STRATA_BALANCE_MCKP_GU` | splits gate columns across idle expert workers | NemoChonk-Flash |
| `STRATA_REUSE_DECODE_ROPE` | gathers the RoPE rows once per token | Devstral-2 |

Defaults apply on four chips; set a variable to `0` to turn it off. The packed gather runs only with `STRATA_CCL_MODE=ag_r4` and `STRATA_CCL_L1=1`. The NemoChonk runner sets both. The Devstral-2 runs above also set `STRATA_CCL_LINKS=2` and `TENSIX_DECODE_PROGRAM=fast`, which the generic runner leaves unset. Its row in the results table is an earlier run from 2026-12-14.

## Models

| Model | Packer (`tt_strata.packers`) | Runner (`tt_strata.runners`) | Hugging Face |
|---|---|---|---|
| Ling-3.2-air | `transcode_ling32_strata` | `ling32_runner` | [bundle](https://huggingface.co/Xylolabs/Ling-3.2-air-Strata-tt-model) |
| Ling-3.2-flash | `pack_ling32_flash` | `ling32_flash_runner` | [bundle](https://huggingface.co/Xylolabs/Ling-3.2-flash-Strata-tt-model), [store](https://huggingface.co/Xylolabs/Ling-3.2-flash-Strata) |
| Qwen3.8-Flash-Next | `pack_qwen38_full` | `qwen38_runner` | [bundle](https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model) |
| GLM-5.3-Flash, hydra-1-flash | `pack_glm53_mckp` | `glm53_runner` | [GLM bundle](https://huggingface.co/Xylolabs/GLM-5.3-Flash-Strata-tt-model), [hydra bundle](https://huggingface.co/Xylolabs/hydra-1-flash-Strata-tt-model) |
| NemoChonk-Flash-422B-A24B-Preview | `pack_nemochonk_flash` | `nemochonk_runner --trunk-profile gdp_bfp8` | [bundle](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Strata-tt-model) |
| NemoChonk-Nano-95B-A7B-Preview | `pack_nemochonk_nano` | `nemochonk_runner --trunk-profile bf16 --lm-head-fmt bf16` | [bundle](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Strata-tt-model) |
| DeepSeek-V4.1-Flash-1214 | `pack_deepseek_v41` | `deepseek_v41_runner` | [bundle](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Strata-tt-model), [store](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Strata) |
| INTELLECT-4 | `pack_intellect4` | `intellect4_runner` | [bundle](https://huggingface.co/Xylolabs/INTELLECT-4-Strata-tt-model) |
| Muse-Glimmer-1.5-30B | `pack_muse_glimmer` | `glimmer_runner` | [bundle](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Strata-tt-model) |
| The last ten rows of the results table | `tt-strata-wave2-pack --model NAME` | `tt-strata-wave2-run --model NAME` | none |

Each bundle ships `install.sh` and `run.sh`. For the generic runner, `--help` lists the ten model names.

The NemoChonk-Flash packer requires `--rtn` to pack experts from upstream weights or `--calib-codes DIR` to use
calibrated experts. [Calibration guide](docs/calibration.md)

### NemoChonk request limits

The Nano and Flash DSA prefill takes 1 to 2,048 tokens, up to the configured `--max-seq`.
The prompt count includes the chat template and any special tokens. Decode positions are zero-based and must
be less than `--max-seq`. Sparse DSA requires a multiple of 32 up to 16,384 positions.

For single-chip Strata stores, the runner budgets resident weights and caches per DRAM bank after the allocator
reserves trace memory. Every routed expert slice needs a compatible `.bh_ep1.json` manifest and `.bh_ep1.bin`
payload. The estimate covers resident buffers. Prefill and decode can also allocate temporary buffers.
On four Blackhole chips the runner rejects Flash Strata's BF16 trunk at `--max-seq 4224` and above.
This is a guard for that profile. Other multi-chip profiles and the lossless Nano pack do not have a full
resident DRAM estimate.

## Quickstart (for agents)

The format code, the MCKP planner, the packers and the CPU checks run on a CPU host without `ttnn`. The runners need the QuietBox 2.

```sh
uname -sm                              # Linux x86_64
python3.12 --version                   # Python 3.12.x (requires-python >=3.12; the tensix extra needs 3.12)
uv --version                           # uv 0.9.8 or newer
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
ls /dev/tenstorrent                    # needs the device: 0 1 2 3 by-id
cat /sys/module/tenstorrent/version    # needs the device: 2.12.0 on our QuietBox 2
```

Install `main` with pinned host dependencies (CPU build of PyTorch, no `ttnn`):

```sh
git clone --depth 1 https://github.com/XylolabsInc/tt-strata
cd tt-strata
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -e ".[dev,quant]" \
  numpy==2.5.5 torch==2.16.0 huggingface_hub==2.8.0 safetensors==0.8.0 \
  zstandard==0.26.0 pytest==9.2.0 ruff==0.17.8
source .venv/bin/activate
```

Smoke test: plan expert codecs for a toy 8-layer, 16-expert model under a 10.12 GiB budget and hash the plan.

```sh
tt-strata-mckp --dram-budget-gib 10.12 --layers 8 --experts 16 --out plan.json > /dev/null && sha256sum plan.json
# 0edfb3191a52101818055cf9f5edd907d119324944d0c5019e6a1ee22f6debe1  plan.json
```

Host tests (the `*_device.py` files skip unless `TENSIX_RUN_SILICON=1`):

```sh
PYTHONDONTWRITEBYTECODE=1 pytest -q
# 190 passed, 35 skipped, 8 subtests passed
```

Needs the device: the QuietBox 2 host, with SFPI 7.96.0 in `ttnn`'s `runtime/` directory. Install the `tensix` extra, point `TENSIX_KERNELS` at a [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) checkout, then pack NemoChonk-Nano-95B (Mistral 5) from the upstream weights and benchmark it on the four chips:

```bash
git clone https://github.com/XylolabsInc/tensix-kernels ../tensix-kernels
uv pip install -e ".[tensix]"    # installs ttnn 0.83.0
export TENSIX_KERNELS=$(cd ../tensix-kernels && pwd)
python -m tt_strata.packers.pack_nemochonk_nano \
  --repo mistralai/NemoChonk-Nano-95B-A7B-Preview --out-dir /data/nemochonk-nano
python -m tt_strata.runners.nemochonk_runner --store /data/nemochonk-nano \
  --trunk-profile bf16 --lm-head-fmt bf16 --mode bench
TENSIX_RUN_SILICON=1 pytest -s tests/test_group_router_device.py
```

`--mode serve` starts an OpenAI-compatible server instead of the benchmark.

Common failures:

- `AttributeError: module 'torch._C' has no attribute '_dlpack_exchange_api'` → another PyTorch's `lib/` is on `LD_LIBRARY_PATH` (CUDA containers set this); `unset LD_LIBRARY_PATH`.
- `RuntimeError: Four-chip lock is held: ...` from `tt-strata-wave2-run` → another job has the four chips; wait for it to exit.
- `RuntimeError: Expected four Blackhole chips` → the mesh opened fewer than four chips; check `ls /dev/tenstorrent`.
- `ValueError: Hybrid kernels require --kernels /path/to/tensix-kernels` → pass `--kernels` to `tt-strata-wave2-run` for the Qwen3.5 and Nemotron models.

Outputs: the environment in `.venv/`, the plan at `--out`, packed stores in the packer's `--out-dir`, runner results in `$TT_STRATA_RESULTS` (default `./results`), compiled kernels in `$TT_STRATA_CACHE` (default `~/.cache/tt-strata`), and model stores looked up in `$TT_STRATA_STORE` (default `./strata-stores`).

### Slow start (for humans)

tt-strata packs the routed experts of large MoE models into Strata codecs sized to the p300c chips' DRAM, then runs the models on a QuietBox 2: attention is split over the four chips and each chip holds a quarter of the experts.

1. On the QuietBox 2 host, clone this repo and [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) side by side, `pip install -e "./tt-strata[tensix]"` (installs `ttnn` 0.83.0) and `export TENSIX_KERNELS=$PWD/tensix-kernels`. SFPI 7.96.0 goes in `ttnn`'s `runtime/` directory.
2. Pack a model with its packer from the [Models](#models) table, or download its bundle from Hugging Face. Packers also run on any CPU host with the `quant` extra.
3. Run it with the matching runner; each runner's `--help` lists its modes and flags.

Code lives under `tt_strata/`: `format/` (the `.strata` container and codecs), `quant/` (the DRAM-budget planner `tt-strata-mckp` and builders), `kernels/` (Blackhole C++ kernels), `packers/` and `runners/` (one per model), `wave2/` (the generic packer and runner) and `verify/` (layer-by-layer checks against PyTorch FP32). Host tests and code conventions are in [DEVELOPMENT.md](DEVELOPMENT.md).

## Links

- [Strata collection](https://huggingface.co/collections/Xylolabs/strata-quants-6b13c94c33d79537dc9e2c7d) on Hugging Face
- Kernel Hub: [strata-moe-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/strata-moe-Tenstorrent-Tensix), [sinkhorn-mhc-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/sinkhorn-mhc-Tenstorrent-Tensix), [gdn-gates-sfpu-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/gdn-gates-sfpu-Tenstorrent-Tensix)
- `.strata` checkpoints: [Qwen4-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-Strata), [Qwen3.6-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Strata)
- [Xylolabs](https://xylolabs.com)

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
