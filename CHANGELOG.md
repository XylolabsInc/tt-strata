<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Changelog

## v0.1.15

- Load the calibrated BFP4 MLP store for Muse-Glimmer-1.5-30B. Keep a single
  native weight copy for prefill and decode. Attention and the LM head use
  BFP8.
- With archived BF16 as the reference, mean four-chip decode KL falls from
  0.052 to 0.028 on 180 positions from 36 published wiki, chat and held-out texts.
- In NVIDIA H200 emulation, mean KL falls from 0.144 to 0.059 on 2,000
  positions from ten windows each of wiki, chat, code, Japanese and Korean,
  with BF16 as the reference.
- Both releases score 195/200 on the fixed answer check. BF16 scores 196/200.
- Allocate 8.64 GiB per chip with a 16,896-position cache on four Blackhole
  chips. Speed up prefill at 32 and 128 tokens.

## v0.1.14

- Speed up Muse-Glimmer-1.5-30B decode on four Blackhole chips. Gate and up
  projections reuse the input within each local expert, attention projections
  distribute their output tiles over all eight DRAM banks, and the down
  projection reads weights and activations over separate NoCs.
- The installed bundle generated 54.80 tok/s after 512 prompt tokens and
  53.34 tok/s after 4,096, up from 51.52 and 50.81 tok/s in v0.1.13.
  Prefill ran at 2,602.93, 2,470.32 and 2,254.74 tok/s at 512, 4,096 and
  16,384 tokens. It allocated 10.67 GiB per chip with 16,896 cache positions.
- The two installed bundles matched last-row logits, KV checksums, eager decode
  logits, trace replay logits and greedy token IDs through 16,385 prompt tokens.

## v0.1.13

- Enable the guarded Muse-Glimmer-1.5-30B prefill paths on four Blackhole
  chips. They reuse expert routing and projection weights, fuse the local
  down-projection sum, bound sliding-window cache reads, and use batched
  attention projections, full-width RMSNorm and grouped Hadamard transforms.
  Set `STRATA_GLIM_PREFILL=0` before loading to use the previous prefill
  path.
- The installed v0.1.13 bundle measured 2,603.83, 2,471.01 and 2,255.16 tok/s
  at those prompt lengths. Traced decode after 512 tokens measured 51.52 tok/s,
  and the benchmark allocated 10.75 GiB per chip with a 16,896-position cache.
- The installed bundles produced byte-identical last-row logits and matching
  KV cache checksums on 12 prompts spanning 511 to 16,385 tokens. Two eager
  decode steps per prompt and three traced decode sequences also matched
  v0.1.12.

## v0.1.12

- Decode Muse-Glimmer-1.5-30B on four Blackhole chips in 19.37 ms per token,
  down from 22.26 ms per token, with all eight decode paths enabled together.
  180 compared full logit rows were bit-identical. The paths stream gate/up
  weights and inputs, restrict expert dispatch to the four local experts per
  chip, keep the FWHT-128 matrix in L1, read the norm-tiles all-ones page from
  the norm bank, transfer norm-tiles outputs via NoC, fuse Q/K/V head split
  and Q/K RMSNorm into one program, pack down-projection outputs in place, and
  fuse single-row embedding RMSNorm into one program. Set
  `STRATA_GLIM_GU_STREAM`, `STRATA_GLIM_LOCAL_EXPERTS`, `STRATA_GLIM_H128_L1`,
  `STRATA_GLIM_NORM_ONES`, `STRATA_GLIM_NORM_DMA`, `STRATA_GLIM_PREP_ONE`,
  `STRATA_GLIM_DOWN_PACK` or `STRATA_GLIM_EMB_RMS` to `0` to turn a path off.

## v0.1.11

- Decode Muse-Glimmer-1.5-30B on four Blackhole chips at 38.5 tokens per
  second, up from 35.4 (the runner's bench mode, 128 tokens after a
  512-token prompt). The two RMSNorms after attention and after the expert
  layer now run on seven cores that each own one 32-tile group, with the
  norm weights kept in L1. Mean KL of the decode steps against the original
  model is 0.059 over 25 texts, against 0.062 for the previous path over the
  same texts. Logits round differently, so greedy tokens can change. Set
  `STRATA_GLIM_NORM_TILES=0` to go back.

## v0.1.10

- Decode Muse-Glimmer-1.5-30B on four Blackhole chips at 35.4 tokens per
  second, up from 27.3 (the runner's bench mode, 128 tokens after a
  512-token prompt). The attention projections run as one fast product, and
  the post and pre RMSNorms share one program. Mean KL of the decode steps
  against the original model is 0.056 over 22 texts, against 0.066 over 23
  texts for the previous path (the two runs did not cover the same texts).
  Logits round differently, so greedy tokens can change. Set
  `STRATA_GLIM_ATTN_FAST=0` or `STRATA_GLIM_TP4_POST_PRE=0` to turn a path
  off. The extra projection weights take about 1.3 GB of DRAM a chip.

## v0.1.9

- Decode INTELLECT-4 on four Blackhole chips at 26.7 tokens per
  second, up from 21.9. The fast decode path splits sink attention,
  joins Q and KV projection with their norms and a packed output projection,
  uses fast expert unpack, and fuses compressor projection and cache updates. Logits round
  differently from v0.1.8, so greedy tokens can change (the next token is
  the same at 98.0 % of scored positions).
  Set `STRATA_I4_SINK`, `STRATA_I4_PROJ`, `STRATA_I4_EXPERT` or
  `STRATA_I4_COMP` to `0` to turn off that path. Paired expert readers are off
  because they were 0.3 tokens per second slower; `STRATA_I4_EXPERT_PAIR=1`
  turns them on.
- Decode DeepSeek-V4.1-Flash on four Blackhole chips with the calibrated EP
  store at 9.55 tokens per second, up from 7.33. The fast
  stream path is enabled by default there. Logits round differently from
  v0.1.8, so greedy tokens can change (the next token is the same at 70 of
  72 scored positions).
  With the default collective mode it also runs the reduction and residual
  injection in one program. Set `STRATA_DS_FAST_STREAMS=0` to turn off the path.
- Remove `TT_METAL_ENABLE_L1_DATA_CACHE_*` variables from the environment at
  start and print one line saying so. The kernels expect Blackhole's L1 data
  cache off, TT-NN's default. If TT-NN was imported before `tt_strata` while
  one of them was set, the import stops with an error.

## v0.1.8

- Decode NemoChonk-Flash on four chips at 31.35 tokens per second, up from
  25.74, with the short sparse attention, QKVG projection, expert gate/up,
  Q/K normalization, router/down, GDP preparation and row gather paths.
  The compared tokens and logits were bit-equal. With head RMSNorm on, GDP
  preparation and row gathers raised decode from 30.81 to 32.82 tokens per
  second with equal tokens and logits. `STRATA_NEMO_SHORT_DSA`,
  `STRATA_NEMO_QKVG`, `STRATA_NEMO_GU_48`, `STRATA_NEMO_QK_L2`,
  `STRATA_NEMO_ROUTER_DOWN`, `STRATA_NEMO_GDP_PREP` and `STRATA_NEMO_ROW_CCL`
  each turn one path off with `0`.
- Fuse head RMSNorm on four-chip NemoChonk-Flash. It rounds differently, so
  some tokens can change. `STRATA_HEAD_RMS=0` restores the earlier rounding.
  INTELLECT-4 keeps its earlier rounding by default and uses the fusion with
  `STRATA_HEAD_RMS=1`.
- Decode INTELLECT-4 on four chips at 21.67 tokens per second, up from 21.00,
  with split stream preparation and a narrower attention input and output
  layout. The compared tokens and logits were bit-equal. Set
  `STRATA_STREAM_SPLIT=0` or `STRATA_I4_ATTN_IO=0` to turn either change off.
- Decode Qwen3.8-Flash-Next on four chips at 64.75 tokens per second, up from
  63.02, with a fused decode gather and mHC. The 512-token prompt
  rate rose from 423.88 to 444.62 tokens per second. The compared tokens and
  logits were bit-equal. `STRATA_QWEN38_FUSED_CCL_MHC=0` turns off the decode
  change. `STRATA_Q38_PP_GDN`, `STRATA_Q38_PP_L1` and `STRATA_TILE_FWHT`
  each turn a prompt change off with `0`.
- Decode Muse-Glimmer-1.5-30B on four chips at 30.64 tokens per second, up
  from 16.32, with a second BFP4 copy of the expert codes, paired reads and
  expert work spread across worker cores. Some greedy tokens change.
  Set `STRATA_GLIM_GU_NATIVE=0` and `STRATA_GLIM_DN_NATIVE=0` before loading
  to skip the second copy. Set `STRATA_GLIM_PACK`, `STRATA_GLIM_POST`,
  `STRATA_GLIM_SPREAD`, `STRATA_GLIM_GU_PAIR`, `STRATA_GLIM_PREFETCH` and
  `STRATA_GLIM_DOWN13` to `0` as well to restore the earlier decode path.
- Read a weight from disk again if its host copy changes after the first
  checksum check. Loading stops if the fresh copy also fails the check.

## v0.1.7

- Decode NemoChonk-Flash on four chips at 25.3 tokens per second, up from 17.7.
  The recurrence reads its operands in one program and stays in L1, convolution
  and projection splits are fused, the router scores and selects in one kernel,
  expert down products are split, unpacked and prefetched, and residual reads are
  packed for RMSNorm. `STRATA_NEMO_GDP_ROWS`, `STRATA_NEMO_GDP_L1`,
  `STRATA_NEMO_GDP_CONV`, `STRATA_NEMO_ROUTER`, `STRATA_NEMO_DN_PAIR`,
  `STRATA_NEMO_DN_UNPACK`, `STRATA_NEMO_DN_PREFETCH` and `STRATA_NEMO_WIDE_PACK`
  turn a single change off with `0`. `STRATA_NEMO_GDP_CONV` and `STRATA_NEMO_WIDE_PACK` round differently,
  so some greedy tokens change.
- Decode INTELLECT-4 on four chips at 21.1 tokens per second, up from 10.2. Stream
  mixing, sink attention, compression and routing run in fused kernels, and
  prompts are read as before. It rounds differently, so some greedy tokens change.
  `STRATA_I4_FAST=0` before loading goes back.
- Check the weights in host memory before they are used. A pack can carry
  `weight_sums.json` with a sum for every tensor; a tensor that differs is read from
  the disk again. `python -m tt_strata.packers.weight_sums STORE` writes the list.
  Packs without it load as before, with a note.
- Spread the gate and up products of all experts over every worker on
  Ling-3.2-flash and DeepSeek-V4.1-Flash. The tokens stay the same.
  `STRATA_GU_SPREAD=0` goes back, `=1` turns it on for other models.
- Run all dense products of Ling-3.2-flash on the fast kernel. 6 % more tokens per second,
  prompts are read 3 % slower. It rounds differently, so some tokens change.
  `STRATA_FL_MODE=opt` goes back. Use it when a prompt gets fewer than about 36 answer
  tokens per 512 prompt tokens.
- Keep all mantissa bits in the fused router of hydra-1-flash.
  `STRATA_ROUTER_FULL_BITS=0` goes back to the copy that keeps ten of them, `=1` turns it
  on for GLM-5.3-Flash.

## v0.1.6

- Check every weight in device memory while a model loads. The chips sum their own
  memory; a tensor that arrived wrong is sent again, and loading stops if it never
  arrives right. `STRATA_CHECK_UPLOADS=0` turns it off. `STRATA_CHECK_FILES=1` also
  compares the weights files with the store's `SHA256SUMS` before loading.
- Wait for both routes of a four-chip gather. On a ring, `ttnn.all_gather` (TT-NN
  0.83) signals completion on one of its two routes, so the next op could read a
  row before all of it had arrived. Gathers now use `all_gather_async` there.
  `STRATA_CCL_ASYNC_GATHER=0` goes back. TT-NN 0.84 has the fix.
- Prepare the four streams of GLM-5.3-Flash and hydra-1-flash in one program by
  default. The new rounding can change greedy text compared with v0.1.5.1.
  `STRATA_FUSED_MHC_PREPARE=0` goes back to the separate steps.
- `STRATA_CB_ALL=1` reads the last word back from memory before a kernel hands a
  buffer to the next processor of its core, so that processor can't start on old
  data. It is off by default in this version. Bundles that install it turn the
  read-back on, and `STRATA_CB_ALL=0` turns it off there.
- Run five-trit experts on our own vector kernels by default. Loading them needs a
  C compiler at install time; without one, converting takes about a minute per
  layer instead of a second (see docs/agent-quickstart.md).
- Add prefill expert results to their token rows on the matrix engine with
  `STRATA_MATMUL_SCATTER=1`. It takes blocks of up to 2,048 tokens. The software
  loop stays the default.
- `STRATA_PROMPT_PIECE=1024` or `2048` reads long prompts in larger blocks on
  GLM-5.3-Flash, hydra-1-flash, INTELLECT-4 and NemoChonk. The default stays 512.
  DeepSeek-V4.1-Flash and Ling-3.2-flash refuse more than 512, and NemoChonk-Flash
  names its limit when a layout doesn't fit.
- Clear GLM trace state when ending a capture fails and resume eager decode
  once the queue is out of capture.
- Discard the per-shape unpack choice when an eager stock enqueue fails.
- Limit compressed-decode prompt parity to three warm-up rounds.
- Report overflowing prefill buckets before dispatching expert kernels.
- Initialize the down accumulator for experts with only a tail.
- Keep prefill down writes contiguous on uneven EP worker splits.
- Cache prefill programs by the input and output tensor accessors.
- Keep a separate prefill program for each math fidelity.
- Add fast S2_K and S3_K unpack for four-chip EP on GLM-5.3-Flash,
  hydra-1-flash and INTELLECT-4. Select a fitting program per loaded shape and
  retry a capture after warming a smaller program.
- Reject invalid codec words before uploading packed expert weights.
- Read codec counts in DeepSeek and Ling expert sidecars. Warn when a manifest
  disagrees with the packed bank codecs.
- Load Wave 2 expert images with BFP4_R anchors and MCKP experts. Check codec
  support on the expert view used for the batched dispatch.
- Check the per-rank EP expert allotment when loading for batched prefill.
- Require an actual replay to verify decode parity after a capture downgrade.
- Verify an eager token against replay at each compressed-decode capture length.
- Extend opt-in fast S2_K and S3_K decode unpack to TP4_I on GLM-5.3-Flash,
  hydra-1-flash, INTELLECT-4 and NemoChonk-Flash.
- Share a selector across a loaded host and skip fast unpack when its layer
  has no S2_K or S3_K experts. Treat an empty switch as unset.
- Restore output topology before retrying an expert launch.
- Check GLM prefill workspace against actual ownership, top-k and padded piece sizes.
- Retry both compressed-decode expert programs through their final fallback and
  clear warm-up replay counts. Synchronize GLM trace teardown and free aborted
  decode intermediates before recapture.
- Enable fast unpack by default for four-chip GLM-5.3-Flash in EP and TP4_I.
- Packers that round routed experts without calibration now require `--rtn` and mark those stores as uncalibrated.

## v0.1.5.1

- DeepSeek-V4.1-Flash and Ling-3.2-flash could load without an end on four chips
  when the host's IOMMU translates addresses. All runners now copy tensors from
  the weights files into ordinary memory before an upload.

## v0.1.5

- INTELLECT-4 uses its own prompt format and stops at its return token. Answers
  could previously run to the length limit after the model ended its turn.
  The generic thinking switch leaves the selected INTELLECT-4 depth in place.
- Muse-Glimmer-1.5-30B stops at its end-of-turn mark. The chat API also returns
  tool calls and separates commentary and reasoning from the answer. A blank
  line separates self-channel text and commentary in `reasoning_content`.
- Mistral 5 Nano and Flash Preview (NemoChonk) use the Tekken v15 text chat
  format and separate thinking from the answer. Reasoning settings were
  previously omitted. V15 chat supports function calls, tool results
  matched by ID, and assistant prefixes.
- DeepSeek-V4.1-Flash-1214 uses the published chat template. Older stores without
  a template use the packaged copy, and new stores include it.
- DeepSeek-V4.1-Flash-1214 and Ling-3.2-flash support tool calls and explicit
  thinking. Thinking remains off by default.
- Native chat orders tool results by call ID before rendering and returns
  HTTP 400 for IDs outside the preceding assistant turn. Results without an ID
  keep their positions.
- Optional chat settings accept null. DeepSeek, Ling and NemoChonk render
  developer instructions as system messages. Literal tool markup stays in
  completed answers when it contains no recognized call.
- Malformed chat requests and prompts that leave no room for an answer return
  HTTP 400. Native chat responses report `length` when generation hits its cap.

Download the bundle again to get the updated runner.
