# Muse-Glimmer-1.5-30B prefill on four Blackhole chips

## Original pp512 profile on v0.1.12

**Gate/up and local scatter consume 76.9% of pp512.** On tt-strata v0.1.12
(`73e1a9d`), they take 1,931.33 ms of a 2,511.17 ms prompt. The 104 large
all-gathers take 37.34 ms. Scatter runs within each chip.

The table follows one warm prompt from the internal cache reset through
reading the first token. Each layer stage sums 52 occurrences. The device
column averages four concurrent rank timelines. The fenced column is a
separate run that waits for all chips after each stage.

| Stage | Device ms | Share | Fenced ms |
| --- | ---: | ---: | ---: |
| Reset KV caches | 5.12 | 0.20% | 5.10 |
| Embedding, normalization, RoPE inputs and expert IDs | 0.89 | 0.04% | 0.87 |
| Input RMSNorm | 23.43 | 0.93% | 40.89 |
| Q, attention gate, K, V projections | 34.11 | 1.36% | 46.01 |
| Split heads, normalize Q and K, apply RoPE where used | 3.00 | 0.12% | 18.16 |
| Write KV and run causal SDPA | 3.96 | 0.16% | 9.14 |
| Join heads and apply sigmoid gate | 1.02 | 0.04% | 4.72 |
| Attention output projection | 5.18 | 0.21% | 9.16 |
| Attention all-gather | 18.22 | 0.73% | 23.11 |
| Slice and add the four partials | 15.09 | 0.60% | 18.07 |
| Post-attention RMSNorm, residual and pre-FFN RMSNorm | 48.36 | 1.93% | 68.55 |
| Build local expert buckets | 23.75 | 0.95% | 28.46 |
| Hadamard transform of hidden rows | 19.41 | 0.77% | 22.46 |
| **Gate/up and SwiGLU** | **1,072.72** | **42.72%** | 1,122.11 |
| Hadamard transform of intermediate rows | 93.71 | 3.73% | 98.20 |
| Down projection | 223.56 | 8.90% | 284.29 |
| **Local weighted scatter-add** | **858.61** | **34.19%** | 878.00 |
| FFN all-gather | 19.12 | 0.76% | 25.89 |
| Slice and add the four partials | 15.18 | 0.60% | 19.86 |
| Post-FFN RMSNorm and residual | 25.59 | 1.02% | 47.56 |
| Select last row, final norm, LM head, global pick and token read | 1.18 | 0.05% | 2.64 |
| **Total** | **2,511.17** | **100%** | **2,773.26** |

The device run is the middle of three by elapsed time (2,510.87 to 2,511.51 ms)
with a 4,096-position cache. At each of 1,098 boundaries a queued TT-NN
program recorded a 64-bit timestamp on one core per rank. The probe read
the buffers after the prompt. Each rank's interval fractions are scaled to
that run's wall time (about 1.349 GHz implied). This counts queue gaps and
marker costs. Back-to-back markers took about 9.2 µs each. The warm median
without markers in that process was 2,515.22 ms. The small difference is
within 0.2%. Times are rounded independently.

The fenced run sums host monotonic intervals between completed mesh
synchronizations. Its uninstrumented median was 2,512.97 ms. Fencing added
about 260 ms and affected short stages disproportionately. Both methods
exclude the extra reset before the timer. The two runs agree on the three
largest stages and their order.

## How many rows run together

[The runner](tt_strata/runners/glimmer_runner.py#L979) processes a full piece
through all 52 layers before starting the next. At the default
[piece size](tt_strata/runners/prompt_pieces.py#L50), the three lengths take
1, 8 and 32 passes. The first piece attends to its own KV and subsequent
pieces use the paged cache. Only the last real row goes through the LM head.
Raising the piece size alone would send pieces above 512 through
[the row loop](tt_strata/runners/glimmer_runner.py#L595).

* **Attention.** Each rank submitted one 512-row tensor per projection in each
  layer. Q and gate each produced 1,024 columns, K and V each produced 128,
  and the output projection mapped 1,024 to 6,656. All 260 calls used
  `ttnn.linear`. Those are the operation shapes. They do not specify how
  many rows each TT-NN worker held at once.
* **FFN.** Every token uses all 16 virtual experts with unit weights. Rank
  `r` owns experts `r, r+4, r+8, r+12`. An untimed read of all 208
  rank-layer headers and their active descriptors found the same layout
  everywhere. Each expert had 16 consecutive groups of 32 tokens, in order.
  Every rank had 64 full buckets, or 2,048 token-expert rows per layer.
  The [capacity formula](tt_strata/format/mckp_metadata.py#L19) reserves 272
  buckets. The intermediate [Hadamard transform](tt_strata/kernels/strata_moe_prefill.py#L1012)
  covers all 8,704 reserved rows. Gate/up, down and scatter loop over the
  64 active buckets.
* **Gate/up.** Each [worker](tt_strata/kernels/cpp/strata_moe_gu_mckp_batch.cpp#L238)
  computes one 32-row tile per pass over its weights. It stages the input
  in two 16-row halves. Eight banks each split five pairs of output tiles
  between two workers (three and two pairs). Four independent bucket
  positions per split give 64 workers and up to 128 distinct rows in flight.
  Each worker visits 16 buckets at stride four. Across workers the same
  expert's weights are read and unpacked 16 times per piece.
* **Down.** Each [column worker](tt_strata/kernels/cpp/strata_moe_dn_mckp_batch.cpp#L208)
  visits all 64 buckets in order, 32 rows at a time. Across eight banks,
  48 workers take three output tiles each and 32 take two each.
* **Scatter.** The [BRISC loop](tt_strata/kernels/cpp/bh_moe_scatter.cpp#L117)
  divides 208 output tile columns among 110 workers. Each walks the buckets,
  looks up the token for each row and accumulates four contributions per
  element in FP32. It rounds to BF16 once, with ties to even.

## Where the chips wait

Each layer needs a complete sum after the attention output projection and
again after local FFN scatter, before the respective post-norm and residual.
[The reduction](tt_strata/kernels/strata_moe.py#L2583) gathers four BF16
partials in DRAM, then slices and adds them locally in the order
`(0 + 1) + (2 + 3)`. The single-row shortcut does not apply.

The trace counted 104 gathers from `[512, 6656]` to `[512, 26624]`. Each rank
supplies 6.5 MiB and receives 19.5 MiB of logical remote payload per gather,
or 2,028 MiB per prompt. This excludes protocol and forwarding overhead.
The head adds one small gather of 32 × 16 uint32 values per rank before
the device picks the token. The host reads that ID.

For each gather, the probe measures how long each rank worked since
the previous large gather completed (since input preparation for the
first). The longest duration minus the shortest estimates arrival skew
without comparing absolute clocks across chips.

| Gather | Mean time per call | Median arrival spread | 95th percentile | Median spread through completion |
| --- | ---: | ---: | ---: | ---: |
| After attention | 350 µs | 7.6 µs | 15.1 µs | 14.0 µs |
| After FFN | 368 µs | 61.1 µs | 123.7 µs | 20.9 µs |

For 39 of 52 FFN gathers, the rank with the shortest preceding interval
spent the longest in the gather. Across 52 layers the sum of the maximum
minus mean pre-gather durations was 2.04 ms for FFN and 0.20 ms for
attention. The previous gather can finish at slightly different times.
These are imbalance estimates. The 37.34 ms includes transfer, protocol,
dispatch and waiting together. The counters cannot isolate idle time.
The following 30.27 ms of slicing and addition is local work.

## Warm throughput

| Tokens | Pieces | Median seconds | Tokens/s | First ID |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 2.513734 | 203.68 | 26 |
| 4,096 | 8 | 20.209645 | 202.68 | 11670 |
| 16,384 | 32 | 83.001122 | 197.39 | 1063 |

Each row uses the same 16,384-position cache and three warm calls with the
release prompt prefix, no special tokens, S3_K experts, BFP8 attention and
LM head, and TT-NN 0.83.0. Input SHA-256 is
`ea0089b4d953abec92e40ec72cf0f78c01a68353a34cffedf7929d4639d91ba5`.
Loading, tokenization, compilation and decoding are outside the timer.
The 4,096-position release run measured 2.5143 s and the installed bundle
measured 2.5148 s. Both round to 203.6 tok/s. The release decode result
was 51.51 tok/s.

In separate untimed calls the device returned the full last-row head.
The BF16 bytes before softcap matched across both cache sizes for pp512
and across the repeats bracketing both profiling runs. The comparison includes
202,048 vocabulary entries and 64 padding entries. The timed path uses
on-device top-1. No host model computation is needed.

## Original probes

Together the two probes raised pp512 to **394.88 tok/s** and pp16384 to
**371.35 tok/s** with byte-identical last-row logits on these inputs.
The [combined results](#combined-result-and-limits) show the remaining
gap to 3,000 tok/s.

### 1. Replace local scatter with four ordered slices

The measured layout makes every local expert output a contiguous
512 × 6,656 block. For this pack and full pieces, read the first four
blocks in bucket order, cast each to FP32 on device, add them left to
right and cast the result to BF16 once. Keep the subsequent four-chip
sum unchanged. This removes the per-element token lookup and multiply
by one from the [general scatter](tt_strata/kernels/strata_moe_prefill.py#L487).

This change alone measured **1,688.21 ms, or 303.28 tok/s** at pp512.
That saves 825.53 ms against the length baseline, close to the 858.61 ms
spent in scatter. An untimed comparison ran both local reductions on
the same inputs. Every BF16 output byte matched before the gather on
each of 52 layers × 4 ranks. The last-row head also matched.
The existing `STRATA_MATMUL_SCATTER=1` option changed the pp512 head both
with and without the worker changes below. Those variants were excluded.

In the runner, select the ordered sum only when the pack and constant
routes guarantee this layout. Use the original scatter for other cases,
including partial pieces until they have their own equality checks.
Derive the offsets from the known layout at scheduling time. Reading
bucket headers back in the hot path would introduce a host wait.

### 2. Spread the projections across more workers, then reuse weights across rows

Gate/up and down together took 1,296.28 ms. A probe changed only the work
assignment on the observed 11 × 10 grid. It timed three calls per setting
in varying order after warm-up.

| pp512 assignment | Median ms | Saved vs same-process stock | Tokens/s |
| --- | ---: | ---: | ---: |
| Stock | 2,513.99 | 0.00 ms | 203.66 |
| Gate/up only | 2,181.88 | 332.11 ms | 234.66 |
| Down only | 2,464.28 | 49.70 ms | 207.77 |
| Both | 2,131.24 | 382.74 ms | 240.24 |

Gate/up used six bucket positions per split instead of four, for 96 workers
and at most 11 buckets per worker. Down used 13 workers per bank, each
with exactly two output tiles, for 104 workers. These changes kept the
original tile arithmetic. Both together saved 3.10 s at pp4096 and
12.40 s at pp16384. All three full BF16 head comparisons passed.
Limit this schedule to compatible packs and grids. Keep the existing
assignment for smaller grids, other codecs and decode.

The remaining opportunity is to unpack a weight block once and feed it
to several 32-row tiles of the same expert. Start with two tiles and
measure four if L1 allows. Stream K in the existing order, retaining
separate FP32 accumulators per tile. Preserve scale application, the
intermediate BF16 boundaries, SwiGLU and the final eight K tiles of down.
Keep enough independent output columns busy while increasing row reuse.

With two tiles the number of passes over each expert's weights falls from 16 to 8.
If half of the original 1,296.28 ms scales with unpack count, two-way
reuse saves about 324 ms and four-way reuse saves about 486 ms against
stock. These are sensitivity estimates. The fraction spent unpacking
still needs measurement. They overlap the worker-count gains and cannot
be added to them.

### Combined result and limits

These are measurements of the two small probes together, using the same
three-run protocol as the length baseline. These measurements predate
the weight-reuse kernel and the changes to the runner below.

| Prompt | Stock tok/s | Projections only tok/s | Both tok/s | Both seconds | Saved seconds | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pp512 | 203.68 | 240.24 | **394.88** | 1.296603 | 1.217 | 1.94× |
| pp4096 | 202.68 | 239.34 | **390.74** | 10.482593 | 9.727 | 1.93× |
| pp16384 | 197.39 | 232.06 | **371.35** | 44.119919 | 38.881 | 1.88× |

At each length, the saved 404,224 bytes of the final BF16 head matched
the unmodified runner byte for byte for both the projection-only and
combined probes. All timed calls returned the same first IDs as stock.
This covers three prefixes of one input. Before making either change
a default, require the same equality on independent prompts, padded tails,
piece boundaries and decode after prefill. Check KV contents and confirm
decode throughput separately.

**The two changes alone cannot deliver several thousand tokens/s at the
measured cost of the other stages.** At 3,000 tok/s the budget is 170.67 ms
per 512 tokens, 1.365 s for pp4096 and 5.461 s for pp16384. Even removing
all 1,296.28 ms of FFN projections and 858.61 ms of scatter from the original
pp512 trace would leave 356.28 ms, or about 1,437 tok/s. That is a ceiling
with the other stages held fixed. It already exceeds the time budget by
185.62 ms before any projection work. The intermediate transform alone
takes 93.71 ms, and the two sets of gathers and their local sums take
67.61 ms. Long prompts also pay for attention to earlier pieces.

## Integration measurements, 2027-01-01

The tables above describe the original runner and probes. The following
measurements use the same four chips, 16,384-position cache, release text
and three timed top-1 calls per length. Throughput is length divided by
median elapsed time. Raw heads, cache copies, decode and stage traces
are separate calls. The timed first IDs must be 26, 11670 and 1063.

### Correctness protocol

The stock reference was the unchanged tree at `b42c9db`. Its three
release heads matched the original saved files. Each comparison uses
all 202,112 BF16 values (404,224 bytes) of the last row on rank zero
before host softcap. We also made a separate input at each of 31, 33,
511, 512, 513, 545, 1023, 1024, 1025, 2561, 4096 and 16384 tokens.
For length `n`, seed Python's `Random` with `190000 + n`, concatenate
`Station {randrange(1000)} measured {randrange(10000)} millimeters on day {i}.\n`
from day zero, tokenize without special tokens and take the first `n` IDs.
Compare the input IDs as well. These exercise 32-, 128- and 512-row
padding, both sides of piece boundaries and the first piece beyond the
sliding window.

After each independent prefill, compare the SHA-256 of the full logical
KV tensors, including unused positions, in layer, K/V and rank order
(52 × 2 × 4 tensors). Compare two further full BF16 heads after feeding
release IDs at indices 71 and 72 wherever two cache slots remain. At
16384 the cache is full. Separately compare 70 greedy IDs starting with
the prefill pick at 513 tokens. Decode speed covers the last 64 steps
of that single sequence after five warm steps. It is a regression check,
not a precise speed comparison. Stock ran 68 trace replays at 51.54 tok/s.

For an independent rerun, these are stock SHA-256 checksums over the
concatenated results in ascending prompt length and decode step order.
Heads use the raw little-endian BF16 bytes. For KV, concatenate the
12 binary digests, 32 bytes each. The greedy sequence uses Python
`json.dumps(ids).encode()` without a newline.

| Reference | SHA-256 |
| --- | --- |
| 12 independent prefill heads | `a07ceb3eeea7f42f45d42e0ecf32fc747d92ec8b4a5f92e91a8169446610bba9` |
| 12 KV digests | `1165752ce67c92eb882f69b85f28897516e5e9bef0d7ef9c9911588ab591b58b` |
| 22 decode heads | `fd255592b4486fa79f89a331d51e744466e559dd6044f34bc20ba99e2b60456c` |
| 70 greedy IDs | `c7cefd41e47b5adfff537919b156723f9addef40db5ba4e5164c689707c1c5c0` |

### A. Ordered local sum and worker counts

The [Glimmer runner](tt_strata/runners/glimmer_runner.py) explicitly
identifies its unit routes over all padded rows. The [guard](tt_strata/kernels/glimmer_prefill.py)
checks the EP4 pack, G64 S3_K geometry, bank columns, validated local
ownership, grid and padded shape. The generic route stays available with
`STRATA_GLIM_PREFILL=0`. Decode keeps its original pack. Gate/up uses
96 workers and down uses 104. The local sum starts at positive zero,
adds the four contiguous blocks in ascending expert order in FP32 and
converts once to BF16. A CPU arithmetic test covers cancellation, half
ties, signed zero and a subnormal. Only the actual prompt and decode
comparisons test device arithmetic.

The review correctly identifies the repeated row-major input conversion.
Its stall estimate cannot be isolated from the original stage times.
The measured pack uses HiFi3. The helper named `lofi_mm` calls
`matmul_block` with the configured fidelity. The Glimmer defaults also
use the ordinary unpack loop, so the coalesced fast path is not the
baseline. Both paths pack scaled weights to BF16 and accumulate in FP32
L1 every 16 K tiles, including a final 8-tile panel for down.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| A | 393.52 | 389.55 | 369.08 | 51.55 |

Median seconds were 1.301086, 10.514709 and 44.391125. The first 512
top-1 call after the raw head took 2.122331 s. The other two took
1.301086 and 1.300186 s. Later steps include an extra untimed top-1
warmup. All three release and 12 independent heads matched byte for
byte. All 12 KV hashes, 22 decode heads and 70 greedy IDs matched,
with 68 trace replays.

### B. Full buckets and tiled Hadamard transforms

For 32, 128 and 512 padded rows, the exact counts are 4, 16 and 64
buckets per rank. The loader retains the four validated expert IDs
for each rank. The runner skips route uploads and the bucketing program.
Each layer caches a header and descriptors by padded length. The
descriptors contain the global IDs and ascending token indices, including
padding. No device count readback is needed.

The [tiled view](tt_strata/kernels/strata_moe_prefill.py) groups four
consecutive tiles for each 128-wide transform. It keeps the HiFi4
matmul and its inverse view. The intermediate transform now covers
2,048 rows at pp512, down from 8,704. The original gate/up reader still
needs row-major input at this step.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| B | 431.98 | 427.63 | 404.62 | 51.51 |

Median seconds were 1.185249, 9.578443 and 40.492746. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
The measured pp512 saving over A was 115.84 ms. B and C1
ran consecutively on one load. Each step used a fresh trace and
added 68 replays to the process counter.

### C1. Gate/up weight reuse with tiled X

The [projection](tt_strata/kernels/cpp/glimmer_projection.cpp) consumes
the native image already resident for decode. The BFP4 levels represent
the S3_K integers exactly. The BF16 scales are unchanged. The transform
output stays tiled and one interleaved L1 copy feeds 80 workers. Each
worker owns a pair in two local experts. It streams 16 K tiles at a
time, scales them once into BF16 and reuses them across all 16 row
tiles. Two eight-row-tile input buffers overlap reads and compute.
The four output columns stay in FP32 L1 across panels. The writer
undoes the pair rotation using the global expert ID from the pack.

Only 512-row pieces with a native gate/up image use this kernel.
`STRATA_GLIM_PREFILL_GU=0` selects the B reader. This is a joint
measurement of input layout, weight representation and reuse. It
cannot apportion the gain between the three.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| C1 | 865.17 | 845.02 | 759.99 | 51.54 |

Median seconds were 0.591790, 4.847237 and 21.558133. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched. The
pp512 saving over B was 593.46 ms.

### C2. Down projection and ordered local scatter

For 512 rows with a native down image, 104 workers each own two
columns for all four local experts. They retain the BF16 results in
L1, then add them in order in FP32 starting at positive zero. Only
the sum leaves the worker. The existing BF16 conversion runs before
the mesh gather. `STRATA_GLIM_PREFILL_DN=0` restores C1's down path.

An earlier direct BF16 pack picked token 26 but changed 138,148 of
404,224 pp512 head bytes. On the first layer of the release prompt
all 16 expert blocks matched C1. The direct pack differed on 236,201,
235,939, 237,388 and 229,629 local sums across ranks 0 to 3. Every
difference was an exact halfway case. The FP32 output with separate
conversion matched C1 and the host FP32 fold on every rank. C2 used
a new process after this correction.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| C2 | 1021.53 | 993.54 | 875.96 | 51.63 |

Median seconds were 0.501211, 4.122650 and 18.703972. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
The pp512 saving over C1 was 90.58 ms.

### Where the time went after C2

One warm pp16384 used 990 markers per sampled piece, with the same
four-rank clock method as above. Piece times below exclude the initial
cache reset and final head. SDPA includes KV fill. Each column sums
the relevant layers in milliseconds.

| Piece | First token index | Gate/up | Down and sum | 39 sliding | 13 global | Norms and residuals | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 150.31 | 113.92 | 2.94 | 1.05 | 99.18 | 499.34 |
| 1 | 512 | 150.21 | 114.14 | 7.39 | 2.38 | 98.99 | 504.45 |
| 4 | 2048 | 150.26 | 113.10 | 20.32 | 6.50 | 98.97 | 520.95 |
| 7 | 3584 | 149.96 | 114.12 | 33.25 | 10.62 | 98.96 | 537.30 |
| 15 | 7680 | 150.34 | 113.63 | 67.73 | 21.62 | 99.13 | 583.66 |
| 31 | 15872 | 150.04 | 113.43 | 136.62 | 43.61 | 98.96 | 674.83 |

The review predicted prefix-dependent work even on sliding layers.
The trace confirms that their time keeps increasing past the window.
On piece 31 the two attention intervals together cost 180.23 ms.
The projections cost 263.47 ms, already beyond the 170.67 ms budget
for 3,000 tok/s. On that piece the two gathers took 40.76 ms, their
local reductions 30.41 ms and Q, gate, K and V together 34.15 ms.

### D1. Bound the sliding SDPA read

On four chips, for the 2048-token window and aligned piece starts
beyond it, [attention](tt_strata/runners/prompt_pieces.py) passes a
short page table starting one window before the first query. Query
indices start at 2048 in that view. The causal and sliding masks still
apply, including on padded tails. The write table uses the original
absolute positions. Global layers, RoPE and decode keep their existing
positions. `STRATA_GLIM_PREFILL_WINDOW=0` disables the change.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D1 | 1020.75 | 1000.73 | 960.28 | 51.53 |

Median seconds were 0.501592, 4.093027 and 17.061690. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
The sliding layers took 20.32, 20.25, 20.25 and 20.25 ms on pieces
4, 7, 15 and 31. Piece 31 fell to 557.65 ms, with global attention
still at 43.62 ms. The shorter table saved 1.642 s on pp16384.
The measured SDPA program uses 32-row Q and K chunks on an 11 × 10
grid with exact exponential mode and one K split.

### D2. Projection schedules and RMSNorm placement, 2027-01-02

The two projection kernels were the largest remaining intervals. We
tested changes on the same first-layer inputs and compared every BF16
output on all four ranks. Times below are the median of three batches
of 16 fenced calls, divided by 16 and multiplied by 52. They include
host dispatch. Each row after the first builds on the preceding row,
except the last, which starts from the third.

| Schedule | Gate/up ms | Down ms |
| --- | ---: | ---: |
| C2 | 153.10 | 116.21 |
| Double buffer levels and stagger input reads | 153.57 | 116.54 |
| Set L1 accumulation once per panel | 154.86 | 116.65 |
| Unroll the K loop | 154.16 | 116.06 |
| Overlap packing with a second 2 × 2 destination block | 153.20 | 116.04 |

All outputs matched. None reached the 2% improvement threshold used
for this experiment. The same test over 32 calls to input RMSNorm gave
23.94 ms with ordinary placement, 27.61 ms with input and output in
L1 and 27.71 ms with just output in L1. Both alternatives matched.
We kept the D1 settings and repeated the full run.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D2, unchanged D1 settings | 1022.57 | 999.92 | 961.25 | 51.57 |

Median seconds were 0.500697, 4.096312 and 17.044482. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.

### D3. Reduce gathered slices in L1

The [reduction kernel](tt_strata/kernels/cpp/glimmer_reduce.cpp) reads
the existing four-rank gather in stripes of eight tiles. A stripe
fits within one 208-tile row. Each of the 104 workers packs both
pair sums to BF16 in L1, adds the two rounded results and writes
the BF16 sum. This replaces four slices and three adds after each
gather. The gather itself is unchanged. Other shapes, native
all-reduce overrides and `STRATA_GLIM_PREFILL_REDUCE=0` use the
ordinary reduction.

The control in this process measured 1023.00, 1000.02 and 960.50
tok/s with 51.67 tok/s decode and full parity. A first attempt to
combine attention weights had been guarded on the fast linear switch.
The bundle enables that switch but its layout policy declines these
widths. The combined path never ran in that process. The control was
another measurement of D1.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D3 | 1066.16 | 1042.40 | 1001.81 | 51.59 |

Median seconds were 0.480230, 3.929394 and 16.354457. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
On piece 31 both reductions together fell from 30.25 ms at D1 to
8.15 ms. The two gathers still took 40.21 ms.

### D4. Combine the four attention projections for 512 rows

On the first layer, four calls and a concatenation took 35.17 ms
scaled to 52 layers. A single call took 12.05 ms. All output bytes
matched on all ranks for 512 rows. When applied at every padded size,
this change passed pp512 at 1118.99 tok/s and the 31-token input.
It changed 142,576 of 404,224 head bytes on the 33-token input.
That run stopped there.

The revised path uses the 2304-column Q, K, V, gate matrix only
for 512 rows. At other sizes the runner slices the tiled BFP8
weight to recover the original four projection shapes. The joined
matrix replaces the four ordinary weights, keeping their total size.
The packed decode weight is unchanged. This requires the TP4 fast
attention path with ordinary prompt weights. Dense reader and fast
linear layouts keep their original calls. Set
`STRATA_GLIM_PREFILL_QKVG=0` before loading to disable this change.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D4 | 1121.41 | 1091.93 | 1048.24 | 51.56 |

Median seconds were 0.456567, 3.751172 and 15.629946. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
All 52 layers used the joined weight. On piece 31 the projection
interval fell from 34.17 to 11.31 ms. Preparation, including the
two output slices, went from 3.02 to 3.48 ms.

### D5. Split input reads across both on-chip networks

We timed three batches of 20 fenced first-layer calls, scaling the
median per call to 52 layers. Two diagnostic switches reduced the
work. One ran just the first K tile of each panel. The other stopped
fetching X after initializing both input buffers, then reused their
contents. The three rows with reduced work intentionally give invalid
outputs. They isolate costs and never supplied a layer result.

| Work per call | Gate/up ms | Down ms |
| --- | ---: | ---: |
| D4 | 152.25 | 115.75 |
| One K tile, all X reads | 145.03 | 113.06 |
| All K tiles, first X reads only | 47.84 | 30.93 |
| One K tile, first X reads only | 22.63 | 22.72 |
| All work with both networks | 72.06 | 58.86 |

The individual costs overlap. Removing most of the matmul saved
little while the input reads remained. The new schedule has the
reader and writer each fetch alternate groups of four tile rows
into their own double buffers. The writer drains the output after
its final read. The compute kernel consumes groups in their original
order. The L1 space for X stays at 512 KiB per worker. Both projections
matched D4 on every BF16 output on all ranks in the first-layer test.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D5 | 1606.90 | 1556.41 | 1467.54 | 51.58 |

Median seconds were 0.318625, 2.631692 and 11.164296. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
The last piece took 374.80 ms, including 69.17 ms for gate/up,
57.24 ms for down, 98.07 ms for norms and residuals, and 64.39 ms
for attention including KV fill. The projection measurement and
trace finished before a separate RMSNorm test failed to start
because of a variable name in the test harness.

### D6. Reuse each input over adjacent banks

Each pair of workers covers two adjacent banks, with one worker
taking the first eight tile rows and its partner the last eight.
This halves each worker's X traffic. Each now reads and unpacks
twice as many weight columns. Accumulator storage is unchanged.
The gate/up writer undoes the pack's expert-dependent bank rotation.
Down still folds the same four experts in order.

In the D5 first-layer test, gate/up fell from 72.57 to 47.16 ms
and down from 59.82 to 35.99 ms, scaled to 52 calls. Both results
matched bit for bit on all four ranks.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D6 | 1917.62 | 1840.16 | 1718.48 | 51.62 |

Median seconds were 0.266998, 2.225893 and 9.534000. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
Piece 31 took 323.35 ms. Norms and residuals took 98.25 ms,
gate/up and down 76.14 ms, and the two all-gathers 37.71 ms.
Global attention including KV fill grew from 1.15 ms on piece zero
to 44.15 ms on piece 31. Window attention held at 20.52 ms.

### D7. Query chunks in paged attention

At position 3584 we compared the first sliding and global calls on
the same queries. Each trial repeated the identical KV write. K
chunks stayed at 32, exact exponential mode stayed on, and each time
is the median per call over three batches of 20. Counts are changed
BF16 elements across the four ranks relative to 32-row queries.

| Query rows | Sliding ms | Changed | Global ms | Changed |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.52404 | 0 | 0.82300 | 0 |
| 64 | 0.87683 | 47028 | 1.39366 | 25100 |
| 128 | 1.57125 | 71235 | 2.50587 | 38218 |

Both larger sizes changed values on all ranks and slowed both paths.
We stopped them at the attention comparison. The D6 full-run numbers
and checks apply unchanged.

### D8. Full-width FP32 RMSNorm

The four weighted norms per layer ran the FP32 fallback. For 6656
columns, the native path wanted 1,802,240 bytes of L1 against
1,307,904 available. The fallback chose 4096 columns for staging the
scale vector. It still sums squares over the entire row in FP32.

The [kernel](tt_strata/kernels/cpp/glimmer_norm.cpp) keeps each
worker's rows in L1. In each of 32 lanes it squares the first value
and accumulates the remaining 207 squares in tile order. It then
reduces the lanes, divides by 6656, adds the layer epsilon and
computes the reciprocal square root. The writer replicates the
inverse as FP32 bits to avoid truncation. The kernel multiplies by
the inverse, multiplies by the learned scale and converts to BF16.

We first expanded each 6656-element BF16 scale to a tile of 32 rows,
costing an extra 84.5 MiB per rank over 208 norms. We timed the four
calls in the first layer separately in three batches of 20, then
scaled the medians to 52 layers. The counts cover all four calls
on each rank.

| Rows per worker | Workers | Total ms | Changed BF16 values per rank |
| --- | ---: | ---: | ---: |
| D6 fallback | | 99.18 | 0 |
| 32 | 16 | 42.84 | 0 |
| 16 | 32 | 33.91 | 0 |
| 8 | 64 | 41.29 | 16 |

The 8-row schedule failed the arithmetic check. We ran the full
suite with the fastest exact schedule.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D8, expanded scale | 2458.03 | 2339.41 | 2144.36 | 51.60 |

Median seconds were 0.208297, 1.750868 and 7.640497. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
The three intervals containing norms and residuals on piece 31
fell from 98.25 to 38.38 ms.

Reading the original row-major scale sticks and broadcasting their
contents inside the kernel took 35.16 ms. It changed 6,767,943
BF16 elements per rank over the four comparisons, so we discarded
this version. We keep the expanded scales only for the batch runner
with 512-row capacity on the TP4 Blackhole path that needs the FP32
fallback. Set `STRATA_GLIM_PREFILL_NORM=0` before loading to skip
the extra allocation. Smaller pieces and decode use the original
weights.

### D9. Feed the gate/up transform directly into L1

With 512 rows and the native gate/up reader we can put all 26,624
hidden 128-element vectors in one matrix. The tiled view still
permutes whole vectors. Gate/up reads the result directly from L1.
`STRATA_GLIM_PREFILL_FWHT=0` restores the grouped transform and copy.

These first-layer times include moving the result to L1, scaled to
52 calls. Each uses the median of three batches of 20. All four
hidden transforms matched. The counts in the last column cover the
four ranks combined.

| Grouping | Destination | Hidden ms | Intermediate ms | Changed intermediate values |
| --- | --- | ---: | ---: | ---: |
| Groups of 32 token rows | DRAM | 6.56 | 11.95 | 0 |
| One matrix | DRAM | 3.82 | 3.15 | 330 |
| Groups of 32 token rows | L1 | 4.26 | 14.48 | 330 |
| One matrix | L1 | 2.16 | 1.71 | 330 |

The intermediate transform stayed grouped in DRAM for this run.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D9 | 2507.91 | 2380.75 | 2181.09 | 51.76 |

Median seconds were 0.204154, 1.720469 and 7.511856. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.

### D10. Convert the local sum in the down kernel

After the last ordered FP32 add, the down kernel now runs an explicit
FP32-to-BF16 conversion in the destination registers. It then packs
the already rounded value. This avoids a write and read of the FP32
output. The first layer matched on all ranks, including the halfway
cases that failed at C2. Three batches of 20 calls scaled to 52
layers took 34.96 ms with separate conversion and 33.02 ms with
conversion inside the kernel.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D10 | 2535.77 | 2402.43 | 2198.07 | 51.55 |

Median seconds were 0.201911, 1.704940 and 7.453818. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
On piece 31, gate/up took 42.00 ms, down 31.31 ms, the two gathers
38.37 ms and global attention with KV writes 44.23 ms.

### D11. Integrated rerun and projection read schedules

A fresh process loaded the D10 source, including the new RMSNorm
packing and dispatch. All 15 prefill heads, 12 KV hashes, 22 decode
heads and 70 greedy IDs matched. Median seconds were 0.201631,
1.700479 and 7.444931.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D10 rerun | 2539.29 | 2408.73 | 2200.69 | 51.47 |

We timed three batches of 24 first-layer calls, scaled to 52 layers.
The shared barrier waits for both weight levels and X before releasing
either to compute. The staggered schedule varies the first row and K
tile by worker. Double buffering the levels requires using a single
buffer for gate/up's second group of X rows.

| Schedule | Gate/up ms | Down ms |
| --- | ---: | ---: |
| D10 | 44.27 | 33.53 |
| Shared barrier | 61.78 | 39.81 |
| Stagger X | 45.16 | 32.62 |
| Double buffer levels | 48.11 | 33.99 |
| Double buffer and share barrier | 61.48 | 39.12 |
| Double buffer and stagger X | 47.10 | 33.08 |

All matched on every rank. None cleared the 4% threshold in either
projection. We kept the D10 schedules.

### D12. Group the intermediate transform into 20 batches

With 2048 rows the intermediate transform has 20,480 independent
vectors of width 128. Each of 20 groups has 1024 vectors, or 32
tile rows. The output stays in DRAM until the down reader moves it
to L1. The inverse view restores the original dimensions. Smaller
pieces, the generic down reader and `STRATA_GLIM_PREFILL_FWHT=0`
retain the original grouping.

We repeated the D9 first-layer test with 32, 16, 8, 4, 2, 1, 5, 10
and 20 groups. Only two DRAM variants matched, 32 groups at 7.35 ms
and 20 at 6.53 ms. The original 64 groups took 12.08 ms. Every L1
variant and every other DRAM variant changed 330 BF16 values across
four ranks.

| Step | pp512 tok/s | pp4096 tok/s | pp16384 tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| D12 | 2598.13 | 2469.08 | 2252.97 | 51.54 |

Median seconds were 0.197064, 1.658921 and 7.272183. All 15 prefill
heads, 12 KV hashes, 22 decode heads and 70 greedy IDs matched.
On piece 31 the intermediate transform fell from 11.13 to 5.68 ms.

### D13. Key chunks and gather placement

We repeated D7 at position 3584 with queries fixed at 32 and varied
the key chunk size instead. Times include KV writes. Changed values
are counts across all four ranks.

| Key rows | Sliding ms | Changed | Global ms | Changed |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.52353 | 0 | 0.82776 | 0 |
| 64 | 0.42878 | 947306 | 0.70232 | 1733984 |
| 128 | 0.42735 | 1051944 | 0.69791 | 1789645 |

Both larger sizes were faster and both failed the byte comparison.
We kept 32 rows for keys and queries.

The gather wrapper declined the async ring path on this mesh, so
we skipped the async worker-count experiment. For the regular gather,
the first 512-row input gave the times below, scaled to 104 calls
from three batches of 32. All matched on every rank. No change
cleared 5%, so D12 remains the full-run result.

| Destination | Default links, ms | Two links, ms |
| --- | ---: | ---: |
| DRAM | 36.63 | 36.41 |
| L1 | 35.92 | 35.99 |
