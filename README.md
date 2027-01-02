<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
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
git clone --branch v0.1.15 --depth 1 https://github.com/XylolabsInc/tt-strata.git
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
tt-model pull Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Strata-tt-model
tt-model serve Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Strata-tt-model --port 20000
tt-model check "Say hello in one sentence."
```

`pull` gets the scripts. The first `serve` downloads the packed weights (151 GB). The [Models](#models) table lists the other bundles and, if you want to do these steps yourself, the packers and runners. Each explains its options with `--help`. [DEVELOPMENT.md](DEVELOPMENT.md) describes the code and its tests.

Changes per version are in [CHANGELOG.md](CHANGELOG.md).

## Results

TT-QuietBox 2 with four Blackhole p300c chips at 180 W each on one `1x4` mesh (`FABRIC_1D_RING`), `ttnn` 0.83.0, traced decode, one user, MTP off and host CPU boost off. Chip power is summed over all four `hwmon` sensors at 4 Hz.

The first five rows use tt-strata v0.1.7 on 30 December 2026. The prompt has 512 tokens of English prose. Decode generates 128 tokens near the start of the context (d0) or behind position 4,096 (d4096). The Muse-Glimmer-1.5-30B row uses the v0.1.15 store and runner on 2 January 2027. Its decode rates time 127 replays after trace capture.

| Model | Params | Experts | GiB/chip | Prefill pp512 (tok/s) | Decode d0 (tok/s) | Decode d4096 (tok/s) | W | J/token d0 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 180B | BFP4, calibrated | 25.58 | 452.7 | 63.05 | 62.16 | 183.0 | 2.90 |
| NemoChonk-Nano-95B-A7B-Preview | 95B | BFP8 from MXFP4 | 24.96 | 550.5 | 33.18 | 27.01 | 164.2 | 4.95 |
| hydra-1-flash | 321B | S2_K, S3_K, calibrated | 30.41 | 210.9 | 27.73 | 27.34 | 195.1 | 7.04 |
| NemoChonk-Flash-422B-A24B-Preview | 422B | S2_K, S3_K, calibrated, split over the chips | 31.32 | 202.6 | 25.31 | 19.92 | 189.8 | 7.50 |
| INTELLECT-4 | 284B | S2_K, S3_K, calibrated | 29.24 | 274.2 | 21.09 | - | 182.5 | 8.65 |
| Muse-Glimmer-1.5-30B | 30B | dense, BFP4, calibrated | 8.64 | 2,602.0 | 54.73 | 53.29 | 238.0 | 4.35 |

With traced decode, the servers record a decode step and replay it while the shape stays the same.
DeepSeek can record again as the compressed cache grows during a long answer. Use `--no-trace` for eager decode.

### Muse-Glimmer v0.1.15

The 25.6 GB store uses BFP4 MLP weights rounded by GPTQ/OBS in the Hadamard basis from the original BF16 checkpoint. Attention and the LM head run in BFP8.

On four chips, mean eager decode KL fell from **0.052 to 0.028** with archived BF16 as the reference, over 180 positions from 36 published wiki, chat and held-out texts.

In NVIDIA H200 emulation, mean KL fell from **0.144 to 0.059** with BF16 as the reference, over 2,000 positions from ten windows each of wiki, chat, code, Japanese and Korean.

The v0.1.15 runner allocated 8.64 GiB per chip with 16,896 cache positions. Compared with v0.1.14, throughput for prompts of 512 tokens or more and traced decode stayed within 0.07%. The native MLP prompt paths raised throughput at 32 and 128 tokens.

| Phase | tok/s | W (4 chips) | J/token |
| --- | ---: | ---: | ---: |
| Prefill 32 | 175.35 | 167.9 | 0.957 |
| Prefill 128 | 702.75 | 205.8 | 0.293 |
| Prefill 512 | 2,602.02 | 346.5 | 0.133 |
| Prefill 4,096 | 2,471.72 | 327.7 | 0.133 |
| Prefill 16,384 | 2,256.26 | 342.3 | 0.152 |
| Traced decode after 512 | 54.73 | 238.0 | 4.35 |
| Traced decode after 4,096 | 53.29 | 233.0 | 4.37 |

The bundle records the paired performance and power measurements, device clock, and accuracy on 2,000 additional wiki, chat, code, Japanese and Korean positions. [Glimmer benchmarks](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Strata-tt-model/blob/main/BENCHMARKS.md)

### Fast expert unpack

On four chips, GLM-5.3-Flash defaults to fast unpack in EP4 and TP4_I when the store records `zai-org/GLM-5.3-Flash` in `pack_state.json`. The expert layout is selected separately with `--expert-sharding` or `STRATA_MOE_SHARDING`. Set `STRATA_FAST_MCKP_DEQUANT=0` before loading to use stock unpack. An empty value uses the model's default.

Set `STRATA_FAST_MCKP_DEQUANT=1` to opt in for hydra-1-flash and INTELLECT-4 in EP4 or TP4_I, or for NemoChonk-Flash in TP4_I. TP4_I uses fast unpack in its single-row kernels. Batched TP4_I prefill and layers with neither S2_K nor S3_K use stock unpack.

The runner checks live worker L1 and the separate linked configuration on the first launch of each shape. It tries 32 pages for reductions of at least 32 tiles, then 16 pages, then stock when either budget is too small. The launch log records the choice and any reason for a fallback. Later calls reuse the choice. If allocations tighten during trace capture, the runner drops the incomplete recording and warms the smaller program before recapturing. Existing traces keep the recorded choice. Reload the model to change the switch.

### Decode options

These options shorten a decode step. The output tokens stay the same unless the table says otherwise.

| Variable | What it does | On by default in the runners for |
|---|---|---|
| `STRATA_PACK_DECODE_CCL` | sends only the valid row of each tile in the all-gather | Ling-3.2-air, Qwen3.8-Flash-Next (with `--fast-kernels`), GLM-5.3-Flash, hydra-1-flash, NemoChonk and Devstral-2 |
| `STRATA_REUSE_TRACE_INPUTS` | reuses the host input buffers between traced steps | the same models, without Devstral-2 |
| `STRATA_TILE_GDP`, `STRATA_DSA_ROW_IO`, `STRATA_FUSED_WIDE` | keep GDP heads in tiles, read only the score rows for the sparse mask, and fuse the three-stream residual | NemoChonk |
| `STRATA_BALANCE_MCKP_GU` | splits gate columns across idle expert workers | NemoChonk-Flash with `STRATA_MOE_SHARDING=ep` |
| `STRATA_NEMO_GDP_ROWS`, `_GDP_L1`, `_GDP_CONV`, `_ROUTER`, `_DN_PAIR`, `_DN_UNPACK`, `_DN_PREFETCH`, `_WIDE_PACK` | fuse the recurrence, the router, the expert down products and the residual reads of NemoChonk-Flash; `_GDP_CONV` and `_WIDE_PACK` round differently, so some tokens change | NemoChonk-Flash |
| `STRATA_NEMO_SHORT_DSA`, `STRATA_NEMO_QKVG`, `STRATA_NEMO_GU_48`, `STRATA_NEMO_QK_L2`, `STRATA_NEMO_ROUTER_DOWN`, `STRATA_NEMO_GDP_PREP`, `STRATA_NEMO_ROW_CCL` | shorten sparse attention, projections, expert work, normalization, routing, GDP preparation and row gather | NemoChonk-Flash |
| `STRATA_HEAD_RMS` | fuses head RMSNorm; rounds differently, so some tokens can change | NemoChonk-Flash |
| `STRATA_STREAM_SPLIT`, `STRATA_I4_ATTN_IO` | split stream preparation and narrow the attention input and output | INTELLECT-4 |
| `STRATA_QWEN38_FUSED_CCL_MHC` | fuses decode gather and mHC | Qwen3.8-Flash-Next with `--fast-kernels` |
| `STRATA_Q38_PP_GDN`, `STRATA_Q38_PP_L1`, `STRATA_TILE_FWHT` | speed up prompt processing | Qwen3.8-Flash-Next |
| `STRATA_GLIM_GU_NATIVE`, `STRATA_GLIM_DN_NATIVE` | for legacy S3_K stores, keep a second BFP4 copy of expert codes, which can change some tokens. Set both to `0` before loading to skip the second copy | Muse-Glimmer-1.5-30B |
| `STRATA_GLIM_ATTN_FAST`, `STRATA_GLIM_TP4_POST_PRE` | one fast product for the attention projections and one program for two RMSNorms; rounds differently, so some tokens can change | Muse-Glimmer-1.5-30B |
| `STRATA_GLIM_NORM_TILES` | seven-core RMSNorms with their weights in L1; rounds differently, so some tokens can change | Muse-Glimmer-1.5-30B |
| `STRATA_GLIM_PACK`, `STRATA_GLIM_POST`, `STRATA_GLIM_SPREAD`, `STRATA_GLIM_GU_PAIR`, `STRATA_GLIM_PREFETCH`, `STRATA_GLIM_DOWN13` | pack and spread expert work, pair and prefetch reads, and shorten down projection and postprocessing | Muse-Glimmer-1.5-30B |
| `STRATA_GLIM_GU_STREAM`, `STRATA_GLIM_LOCAL_EXPERTS`, `STRATA_GLIM_H128_L1`, `STRATA_GLIM_NORM_ONES`, `STRATA_GLIM_NORM_DMA`, `STRATA_GLIM_PREP_ONE`, `STRATA_GLIM_DOWN_PACK`, `STRATA_GLIM_EMB_RMS` | stream gate/up weights, run local-only experts, keep H128 in L1, use norm-bank ones and DMA unpack, fuse Q/K/V prep, pack down outputs in place, and fuse decode embedding RMSNorm | Muse-Glimmer-1.5-30B |
| `STRATA_I4_FAST` | fuses stream mixing, sink attention, compression and routing; rounds differently, so some tokens change | INTELLECT-4 |
| `STRATA_GU_SPREAD` | spreads the gate and up products of all experts over every worker core | Ling-3.2-flash, DeepSeek-V4.1-Flash |
| `STRATA_FL_MODE=all` | runs all dense products on the fast kernel, which rounds differently, so some tokens change; reads prompts 3 % slower; `opt` turns it off | Ling-3.2-flash |
| `STRATA_REUSE_DECODE_ROPE` | gathers the RoPE rows once per token | Devstral-2 |

The defaults apply on four chips when a runner starts from the command line, with `python -m tt_strata.runners.NAME` or `tt-strata-wave2-run`. Set a variable to `0` to turn its option off. Both NemoChonk bundles start the runner this way, so they use the options. The hydra-1-flash bundle has its own server; its `run.sh` turns on `STRATA_PACK_DECODE_CCL` and `STRATA_REUSE_TRACE_INPUTS`.

Packed gather requires `STRATA_CCL_MODE=ag_r4` and `STRATA_CCL_L1=1`, which the NemoChonk and Devstral-2 runners both set by default, along with `STRATA_CCL_LINKS=2` (on four chips) and `TENSIX_DECODE_PROGRAM=fast`.

NemoChonk-Flash splits every expert over the four chips, so all four work on each expert. With `STRATA_MOE_SHARDING=ep` each expert sits whole on one chip, as in v0.1.2. Stores packed with v0.1.2 load in both layouts; the split takes 80 to 105 seconds longer to load from them, and `pack_nemochonk_flash --sharding tp4_i` packs a store that is already split.

## Models

| Model | Packer (`tt_strata.packers`) | Runner (`tt_strata.runners`) | Hugging Face |
|---|---|---|---|
| Ling-3.2-air | `transcode_ling32_strata` | `ling32_runner` | none |
| Ling-3.2-flash | `pack_ling32_flash` | `ling32_flash_runner` | none |
| Qwen3.8-Flash-Next | `pack_qwen38_full` | `qwen38_runner` | [bundle](https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model) |
| GLM-5.3-Flash | `pack_glm53_mckp` | `glm53_runner` | none |
| hydra-1-flash | `pack_glm53_mckp` | `glm53_runner` | [bundle](https://huggingface.co/Xylolabs/hydra-1-flash-Strata-tt-model) |
| Mistral 5 Flash Preview (NemoChonk-Flash-422B-A24B-Preview) | `pack_nemochonk_flash` | `nemochonk_runner --trunk-profile balanced` | [bundle](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Strata-tt-model) |
| Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B-Preview) | `pack_nemochonk_nano` | `nemochonk_runner --trunk-profile bf16 --lm-head-fmt bf16` | [bundle](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-tt-model) |
| DeepSeek-V4.1-Flash-1214 | `pack_deepseek_v41` | `deepseek_v41_runner` | none |
| INTELLECT-4 | `pack_intellect4` | `intellect4_runner` | [bundle](https://huggingface.co/Xylolabs/INTELLECT-4-Strata-tt-model) |
| Muse-Glimmer-1.5-30B | `pack_muse_glimmer` | `glimmer_runner` | [bundle](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Strata-tt-model) |
| Ten more models | `tt-strata-wave2-pack --model NAME` | `tt-strata-wave2-run --model NAME` | none |

Each bundle ships `install.sh` and `run.sh`. For the last row, `--help` lists the ten model names.

Before you publish or copy a finished pack, run `python -m tt_strata.packers.weight_sums STORE` and then write `SHA256SUMS`.
It adds `weight_sums.json`, and the loader compares every tensor in host memory with it before use.

Released packs are calibrated. A packer that rounds experts without calibration needs `--rtn`, which is meant for tests.
`pack_nemochonk_flash` and `pack_glm53_mckp` take `--calib-codes DIR`, and `pack_deepseek_v41` takes `--imatrix`.
[Calibration guide](docs/calibration.md)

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
or the BFP8 pack of Nano.

## Links

- [Strata collection](https://huggingface.co/collections/Xylolabs/strata-quants-6b13c94c33d79537dc9e2c7d) on Hugging Face
- Kernel Hub: [strata-moe-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/strata-moe-Tenstorrent-Tensix), [sinkhorn-mhc-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/sinkhorn-mhc-Tenstorrent-Tensix), [gdn-gates-sfpu-Tenstorrent-Tensix](https://huggingface.co/kernels/Xylolabs/gdn-gates-sfpu-Tenstorrent-Tensix)
- The `.strata` container and its block codecs follow the file format of [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors.
- `.strata` checkpoints: [Qwen4-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-Strata), [Qwen3.6-35B-A3B-Strata](https://huggingface.co/Xylolabs/Qwen3.6-35B-A3B-Strata)
- [Xylolabs](https://xylolabs.com)

## License

Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
