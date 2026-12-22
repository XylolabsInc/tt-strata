# Calibrated Strata experts

A Strata expert stores one 2-bit (S2_K) or 3-bit (S3_K) code per weight and one BF16 scale per 64 weights. Round to nearest picks them from the weights alone. Calibration picks them for the inputs each expert really sees. The packed files keep their size and layout, and the kernels read them unchanged.

KL divergence against the native MXFP4 model, same bytes on both sides, 3,060 scored tokens, computed in PyTorch:

| Model | Expert codecs | Round to nearest | Calibrated |
|---|---|---:|---:|
| NemoChonk-Flash-422B | S2_K | 0.568 | 0.211 |
| NemoChonk-Nano-95B | S2_K | 0.554 | 0.131 |
| NemoChonk-Nano-95B | 87 % S2_K, 13 % S3_K | 0.347 | 0.078 |

These runs kept everything except the routed experts in its original precision. We calibrated on our own text, which is not included, so another text gives other numbers.

## Run it

You need a CUDA GPU, the `quant` extra, and plain text that resembles what the model will be used for: at least 24,576 tokens with the default settings, roughly 100 KB of English. Use a second, different text for the score.

```sh
python -m tt_strata.quant.calib_nemochonk \
  --repo mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --calib-text my_text.txt --score-text other_text.txt \
  --out nano-codes
```

The weights are streamed from Hugging Face one block at a time and never saved to disk. Set `HF_TOKEN` if the repo needs one. For a local copy, use `--src-dir DIR` instead of `--repo` and `--revision`. For NemoChonk-Flash, change the repo and its commit.

A stopped run continues where it left off when you repeat the command.

Then pack the experts from the stores:

```sh
python -m tt_strata.packers.pack_nemochonk_flash \
  --repo mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --source-model mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --calib-codes nano-codes --chips 1 --dn-cpb 3 --out-dir nano-pack
```

Pass the same `--codec-plan` and `--n-slices` to both commands. Without a plan, every expert uses S2_K.

## Read the output

Each expert block prints its error on the calibration sequences that were held out (every fourth one):

```text
block 24 gdp moe 75 s held-out error rtn 0.3226, calibrated 0.1552
```

The calibrated number should be clearly lower. If it is close to the other one, use more text (`--seqs`, `--seq-len` up to 2,048): an expert that sees few tokens has little to learn from.

With `--score-text`, the last lines give the KL and the top-1 agreement with the native model, and `score.json` keeps them. The run stops if both texts share a passage of 32 tokens.

## How it works

1. The native model runs over the text. For each expert, the tool collects the inputs of its two matrices and builds their Hessians after the same FWHT-128 rotation the device uses.
2. GPTQ picks codes and scales on the codec's own grid. The scales are then refitted, and every code is tried at every level of its grid; a change stays only if the error under the full Hessian drops.
3. A row keeps the round-to-nearest codes when they score better.

The down matrix is calibrated separately for each device slice. An expert without calibration tokens falls back to the average input statistics of its block.

The code is in `tt_strata/quant/calib_nemochonk.py` (driver), `tt_strata/verify/nemochonk_ref.py` (PyTorch model) and `tt_strata/format/strata_calib.py` (codes and scales).
