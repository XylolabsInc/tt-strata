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
  <a href="docs/"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

tt-strata runs large language models, most of them mixture-of-experts models above 100B parameters, on the four Blackhole p300c chips of Tenstorrent's TT-QuietBox 2. Routed experts are packed to a few bits per weight (the Strata codecs) to fit the chips' DRAM; attention is split across the chips and each chip holds a quarter of the experts (TP4+EP4).

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tt-strata by following its docs/agent-quickstart.md
```

## Slowstart for humans

The models need a TT-QuietBox 2 with its four Blackhole chips, but the planning tool runs on any Linux PC. It decides how many bits each expert of a mixture-of-experts model gets so that the model fits the chips' memory. These steps install it with [uv](https://docs.astral.sh/uv/) and plan a small example model (8 layers with 16 experts each) for 10.12 GiB of memory:

```sh
sudo apt update && sudo apt install -y curl git   # Ubuntu and Debian
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch v0.1.5 --depth 1 https://github.com/XylolabsInc/tt-strata.git
cd tt-strata
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --torch-backend cpu -e ".[quant]"
tt-strata-mckp --dram-budget-gib 10.12 --layers 8 --experts 16 --out plan.json
```

The report includes these lines, and `plan.json` holds the choice for every expert:

```text
  "total_gib": 10.12,
  "budget_gib": 10.12,
  "fits_budget": true,
```

On a QuietBox 2, the quickest way to a running model is a ready-made bundle. Install Tenstorrent's [tt-model](https://github.com/tenstorrent/tt-model-manager), then:

```sh
tt-model pull Xylolabs/Ling-3.2-air-Strata-tt-model
tt-model serve Xylolabs/Ling-3.2-air-Strata-tt-model --port 20000
tt-model check "Say hello in one sentence."
```

`pull` gets the scripts. The first `serve` downloads the model and packs it; the packed copy takes about 260 GB of disk space. The [Models](#models) table lists the other bundles and, if you want to do these steps yourself, the packers and runners. Each explains its options with `--help`. [DEVELOPMENT.md](DEVELOPMENT.md) describes the code and its tests.

Download the bundle again to get the v0.1.5 chat fixes. [Changelog](CHANGELOG.md)

## Results

TT-QuietBox 2, four Blackhole p300c chips on one `1x4` mesh (`FABRIC_1D_RING`), `ttnn` 0.83.0, traced decode, batch 1, MTP off. Decode generates 128 tokens near the start of the context (d0) or at positions 4,096 to 4,223 (d4096). For d4096 the first six rows prefill a short prompt and move the position forward; the last ten prefill all 4,096 tokens. Energy comes from the chips' `hwmon` power sensors, summed over all four and read at 4 Hz (10 Hz for the last ten rows), at the stock 125 W per-chip limit unless the row names another. The two NemoChonk rows and Devstral-2 ran with the [decode options](#decode-options) below.

| Model | Params | Experts | GiB/chip | Prefill pp512 (tok/s) | Decode d0 (tok/s) | Decode d4096 (tok/s) | J/token d0 |
|---|---:|---|---:|---:|---:|---:|---:|
| Ling-3.2-air | 100B+ | BFP4_R | 17.50 | 578.46 | 86.45 | 84.52 | 2.19 |
| Qwen3.8-Flash-Next | 185B | BFP4_R, INT4 PLE | 25.39 | 444.76 | 61.34 | 60.07 | 3.20 |
| GLM-5.3-Flash | 320B | MCKP 2.60 | 28.19 | 220.23 | 27.18 | 26.64 | 7.22 |
| hydra-1-flash | 321B | MCKP 2.87 | 30.25 | 216.26 | 25.65 | 25.51 | 7.78 |
| NemoChonk-Nano-95B-A7B-Preview | 95B | BFP8, lossless from MXFP4 | 24.96 | 552.17 | 33.33 | 28.06 | 5.06 |
| NemoChonk-Flash-422B-A24B-Preview, 180 W per chip | 422B | S2_K, split over the chips | 31.35 | 221.20 | 18.00 | 15.62 | 10.24 |
| Qwen3.5-122B-A10B | 122B | BFP4_R | 17.12 | 457.86 | 34.89 | 34.66 | 4.95 |
| Solar-Open-100B | 100B | BFP4_R | 14.68 | 419.29 | 32.35 | 31.12 | 5.47 |
| GLM-4.5-Air | 106B | BFP4_R | 15.29 | 464.80 | 31.84 | 30.36 | 5.49 |
| Step-3.7-Flash | 196B | MCKP 3.25 | 20.00 | 280.87 | 18.72 | 18.71 | 9.16 |
| Solar-Open2-250B | 250B | MCKP 3.10 | 24.50 | 221.35 | 17.00 | 16.94 | 10.17 |
| NVIDIA-Nemotron-3-Super-120B-A12B | 120B | BFP4_R | 17.70 | 328.51 | 14.65 | 14.57 | 11.98 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B (text) | 120B | BFP4_R | 17.70 | 325.02 | 14.62 | 14.58 | 11.63 |
| Devstral-2-123B-Instruct-2512 (dense, TP4) | 123B | BFP4 | 17.61 | 671.33 | 13.34 | 12.81 | 18.90 |
| Qwen3-235B-A22B-Instruct-2507 | 235B | MCKP 3.25 | 24.11 | 140.80 | 10.96 | 10.65 | 15.36 |
| K-EXAONE-236B-A23B | 236B | MCKP 3.25 | 23.99 | 197.73 | 7.01 | 7.05 | 24.33 |

In MCKP rows each expert gets its own codec (S3_K, S2_K or BFP4_R), chosen to fit a DRAM budget; the number is the average expert bit width. The last ten rows use the generic runner with `max_seq` 8192.

Three more models, measured with v0.1.4 at 180 W per chip on English prose, host CPU Ryzen 9 9950X with boost off (4.3 GHz). Decode generates 128 tokens behind a prompt of 512:

| Model | Params | Experts | GiB/chip | Prefill pp512 (tok/s) | Decode (tok/s) | J/token |
|---|---:|---|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (dense) | 30B | S3_K | 6.12 | 202.4 | 16.30 | 11.69 |
| Ling-3.2-flash | 560B | S2_K, S15_5TRIT | 31.57 | 29.5 | 10.40 | 14.79 |
| DeepSeek-V4.1-Flash-1214 | 763B | S3_K, S2_K, S15_5TRIT | 31.41 | 41.0 | 7.27 | 20.50 |

With traced decode, the servers record a decode step and replay it while the shape stays the same.
DeepSeek can record again as the compressed cache grows during a long answer. Use `--no-trace` for eager decode.

### Decode options

These options shorten a decode step; the output tokens stay the same. Together they make decode up to 30% faster (NemoChonk-Nano at 4,096 tokens).

| Variable | What it does | On by default for |
|---|---|---|
| `STRATA_PACK_DECODE_CCL` | sends only the valid row of each tile in the all-gather | the runners for Ling-3.2-air, Qwen3.8-Flash-Next (with `--fast-kernels`), GLM-5.3-Flash, hydra-1-flash and NemoChonk; Devstral-2 |
| `STRATA_REUSE_TRACE_INPUTS` | reuses the host input buffers between traced steps | the same runners, without Devstral-2 |
| `STRATA_TILE_GDP`, `STRATA_DSA_ROW_IO`, `STRATA_FUSED_WIDE` | keep GDP heads in tiles, read only the score rows for the sparse mask, and fuse the three-stream residual | NemoChonk |
| `STRATA_BALANCE_MCKP_GU` | splits gate columns across idle expert workers | NemoChonk-Flash with `STRATA_MOE_SHARDING=ep` |
| `STRATA_REUSE_DECODE_ROPE` | gathers the RoPE rows once per token | Devstral-2 |

The defaults apply on four chips. Set a variable to `0` to turn its option off. Packed gather requires `STRATA_CCL_MODE=ag_r4` and `STRATA_CCL_L1=1`, which the NemoChonk and Devstral-2 runners both set by default, along with `STRATA_CCL_LINKS=2` (on four chips) and `TENSIX_DECODE_PROGRAM=fast`.

NemoChonk-Flash splits every expert over the four chips, so all four work on each expert. With `STRATA_MOE_SHARDING=ep` each expert sits whole on one chip, as in v0.1.2. Stores packed with v0.1.2 load in both layouts; the split takes 80 to 105 seconds longer to load from them, and `pack_nemochonk_flash --sharding tp4_i` packs a store that is already split.

## Models

| Model | Packer (`tt_strata.packers`) | Runner (`tt_strata.runners`) | Hugging Face |
|---|---|---|---|
| Ling-3.2-air | `transcode_ling32_strata` | `ling32_runner` | [bundle](https://huggingface.co/Xylolabs/Ling-3.2-air-Strata-tt-model) |
| Ling-3.2-flash | `pack_ling32_flash` | `ling32_flash_runner` | [bundle](https://huggingface.co/Xylolabs/Ling-3.2-flash-Strata-tt-model), [store](https://huggingface.co/Xylolabs/Ling-3.2-flash-Strata) |
| Qwen3.8-Flash-Next | `pack_qwen38_full` | `qwen38_runner` | [bundle](https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model) |
| GLM-5.3-Flash, hydra-1-flash | `pack_glm53_mckp` | `glm53_runner` | [GLM bundle](https://huggingface.co/Xylolabs/GLM-5.3-Flash-Strata-tt-model), [hydra bundle](https://huggingface.co/Xylolabs/hydra-1-flash-Strata-tt-model) |
| Mistral 5 Flash Preview (NemoChonk-Flash-422B-A24B-Preview) | `pack_nemochonk_flash` | `nemochonk_runner --trunk-profile gdp_bfp8` | [bundle](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Strata-tt-model) |
| Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B-Preview) | `pack_nemochonk_nano` | `nemochonk_runner --trunk-profile bf16 --lm-head-fmt bf16` | [bundle](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Strata-tt-model) |
| DeepSeek-V4.1-Flash-1214 | `pack_deepseek_v41` | `deepseek_v41_runner` | [bundle](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Strata-tt-model), [store](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Strata) |
| INTELLECT-4 | `pack_intellect4` | `intellect4_runner` | [bundle](https://huggingface.co/Xylolabs/INTELLECT-4-Strata-tt-model) |
| Muse-Glimmer-1.5-30B | `pack_muse_glimmer` | `glimmer_runner` | [bundle](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Strata-tt-model) |
| The last ten rows of the results table | `tt-strata-wave2-pack --model NAME` | `tt-strata-wave2-run --model NAME` | none |

Each bundle ships `install.sh` and `run.sh`. For the generic runner, `--help` lists the ten model names.

The NemoChonk-Flash packer requires `--rtn` to pack experts from upstream weights or `--calib-codes DIR` to use
calibrated experts. [Calibration guide](docs/calibration.md)

### INTELLECT-4 chat template

For GGUF or MLX, select `chat_template.jinja` as the runtime's chat template.
The wheel ships it at `tt_strata/runners/templates/intellect4/chat_template.jinja`.
[Source template](chat_template.jinja)

Before rendering standalone Jinja, decode any JSON strings in historical
`tool_calls[].function.arguments` to objects. Use `tojson` with Unicode and input
key order. Use the native tt-strata renderer for literal reserved tokens in
messages or tool definitions.

For chat requests, `reasoning_effort` takes precedence over `chat_template_kwargs.depth`
after both values pass validation. `medium` maps to `high`. The default is `max`.
INTELLECT-4 uses its selected depth even when a client sends `enable_thinking: false`.

### NemoChonk request limits

The Tekken v15 chat endpoint accepts text and function tools. Histories can end
with a user message, a tool result or an assistant prefix. Set `continue_final_message`
to continue the final assistant message. Set `reasoning_effort` to `low`, `high`
or `max`. The default is `high`.

The Nano and Flash DSA prefill takes 1 to 2,048 tokens, up to the configured `--max-seq`.
The prompt count includes the chat template and any special tokens. Decode positions are zero-based and must
be less than `--max-seq`. Sparse DSA requires a multiple of 32 up to 16,384 positions.

For single-chip Strata stores, the runner budgets resident weights and caches per DRAM bank after trace memory
is reserved (prefill and decode can also allocate temporary buffers); every routed expert slice needs a
compatible `.bh_ep1.json` manifest and `.bh_ep1.bin` payload. On four Blackhole chips, the runner rejects
Flash Strata's BF16 trunk at `--max-seq 4224` and above. It makes no such check for other multi-chip profiles
or the lossless Nano pack.

## Links

- [Strata collection](https://huggingface.co/collections/Xylolabs/strata-quants-6b13c94c33d79537dc9e2c7d) on Hugging Face
- Kernel Hub: [strata-moe-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/strata-moe-Tenstorrent-Tensix), [sinkhorn-mhc-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/sinkhorn-mhc-Tenstorrent-Tensix), [gdn-gates-sfpu-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/gdn-gates-sfpu-Tenstorrent-Tensix)
- `.strata` checkpoints: [Qwen4-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-Strata), [Qwen3.6-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Strata)
- [Xylolabs](https://xylolabs.com)

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
