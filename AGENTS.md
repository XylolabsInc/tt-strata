<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `tt-strata`. To install and try it, follow the quickstart in [README.md](README.md#quickstart-for-agents).

## Repository map

- `tt_strata/format`, `tt_strata/quant`: the `.strata` container, the codecs and the DRAM-budget planner (`tt-strata-mckp`). No `ttnn` needed.
- `tt_strata/packers`: one packer per model. They run on any CPU host with the `quant` extra.
- `tt_strata/kernels`, `tt_strata/runners`: Blackhole kernels and the model runners. They need `ttnn` and four chips.
- [DEVELOPMENT.md](DEVELOPMENT.md): environment and layout conventions.

## Standard commands

In the quickstart's environment:

```sh
PYTHONDONTWRITEBYTECODE=1 pytest -q
```

Files named `*_device.py` skip unless `TENSIX_RUN_SILICON=1`.

## Rules

- Ask the user before you import `ttnn`, open a chip, set `TENSIX_RUN_SILICON=1` or download model weights. The models are 95B to 422B parameters.
- One process may hold a chip at a time. Check `tt-smi` first, and never send `SIGKILL` to a process that has a device open.
- Keep `import ttnn` inside device functions, so planning, packing and the host tests work without it.
