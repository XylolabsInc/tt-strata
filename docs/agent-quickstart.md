<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up tt-strata with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tt-strata by following its docs/agent-quickstart.md
```

Start it in an empty folder.

## For the agent

- Ask the user before you use sudo, install or load a driver, download a model or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) as far as the smoke test, in the CPU environment without `ttnn`. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  0edfb3191a52101818055cf9f5edd907d119324944d0c5019e6a1ee22f6debe1  plan.json
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Plan expert codecs for my model's layer and expert counts under a 100 GiB budget."
- "Pack NemoChonk-Nano-95B and benchmark it on my QuietBox 2."

Planning, packing and the host tests run on a CPU. The runners need all four chips of a TT-QuietBox 2 and large downloads.

## Steps

The format code, the MCKP planner, the packers and the CPU checks run on a CPU host without `ttnn`. The runners need the QuietBox 2.

```sh
uname -sm                              # Linux x86_64
python3.12 --version                   # Python 3.12.x (requires-python >=3.12; the tensix extra needs 3.12)
uv --version                           # uv 0.9.8 or newer
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
ls /dev/tenstorrent                    # needs the device: 0 1 2 3 by-id
cat /sys/module/tenstorrent/version    # needs the device: 2.12.0 on our QuietBox 2
```

Install the `v0.1.5.1` tag with pinned host dependencies (CPU build of PyTorch, no `ttnn`):

```sh
git clone --branch v0.1.5.1 --depth 1 https://github.com/XylolabsInc/tt-strata.git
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
# 452 passed, 89 skipped, 8 subtests passed
```

Needs the device: the QuietBox 2 host, with SFPI 7.96.0 in `ttnn`'s `runtime/` directory. Install the `tensix` extra, point `TENSIX_KERNELS` at a [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) checkout, then pack NemoChonk-Nano-95B (Mistral 5) from the upstream weights and benchmark it on the four chips:

```bash
git clone --branch v0.3.0 --depth 1 https://github.com/XylolabsInc/tensix-kernels.git ../tensix-kernels
uv pip install -e ".[tensix]"    # installs ttnn 0.83.0
# Converts five-trit experts at load: about 1 second per layer instead of 1 minute
cc -O3 -std=c11 -shared -fPIC -DSTRATA_TRIT_HOST -x c \
  tt_strata/kernels/cpp/v2/trit_gu.cpp -o tt_strata/kernels/v2/libstrata_trit.so
export TENSIX_KERNELS=$(cd ../tensix-kernels && pwd)
python -m tt_strata.packers.pack_nemochonk_nano \
  --repo mistralai/NemoChonk-Nano-95B-A7B-Preview --out-dir /data/nemochonk-nano
python -m tt_strata.runners.nemochonk_runner --store /data/nemochonk-nano \
  --trunk-profile bf16 --lm-head-fmt bf16 --mode bench
TENSIX_RUN_SILICON=1 pytest -s tests/test_group_router_device.py
```

`--mode serve` starts an OpenAI-compatible server. Warm-up runs representative
prompt lengths for the padded shapes and prints progress. An empty kernel cache
can take many minutes to warm up. Later starts can reuse cached kernels.

Common failures:

- `AttributeError: module 'torch._C' has no attribute '_dlpack_exchange_api'` → another PyTorch's `lib/` is on `LD_LIBRARY_PATH` (CUDA containers set this); `unset LD_LIBRARY_PATH`.
- `RuntimeError: Four-chip lock is held: ...` from `tt-strata-wave2-run` → another job has the four chips; wait for it to exit.
- `RuntimeError: Expected four Blackhole chips` → the mesh opened fewer than four chips; check `ls /dev/tenstorrent`.
- `ValueError: Hybrid kernels require --kernels /path/to/tensix-kernels` → pass `--kernels` to `tt-strata-wave2-run` for the Qwen3.5 and Nemotron models.

Outputs: the environment in `.venv/`, the plan at `--out`, packed stores in the packer's `--out-dir`, runner results in `$TT_STRATA_RESULTS` (default `./results`), compiled kernels in `$TT_STRATA_CACHE` (default `~/.cache/tt-strata`), and model stores looked up in `$TT_STRATA_STORE` (default `./strata-stores`).
