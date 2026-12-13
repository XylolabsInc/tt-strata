# Development

## Environment

Host tests run without `ttnn` or Tenstorrent hardware on Python 3.12+:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,quant]"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q
```

To run on Tenstorrent Blackhole hardware or `ttsim`, install the `tensix` extra (`ttnn==0.83.0` on Linux x86_64
with Python 3.12) and SFPI 7.96.0 in `ttnn`'s `runtime/` directory.

## Layout conventions

- **Kernel source loading**: Keep device kernel paths relative to `Path(__file__).parent / "cpp"` (never
  `Path(__file__).resolve().parent`), so editable installs and symlinked caches resolve kernel files reliably.
- **Lazy `ttnn` imports**: Keep `import ttnn` inside device functions so host format helpers, MCKP planning,
  and CPU FP32 parity verifiers run on machines without `ttnn`.
- **Configurable paths**: Pass model stores, compile caches, mesh descriptors, and output files via CLI flags
  or environment variables (`TT_STRATA_STORE`, `TT_STRATA_CACHE`, `TT_STRATA_RESULTS`, `TENSIX_1X4_MGD`,
  `TENSIX_MGD_DIR`, `TENSIX_KERNELS`) rather than hardcoded paths.
- **Provenance**: Every tracked file (other than `LICENSE`, `NOTICE`, and `ORIGINS.md`) must appear once in
  [ORIGINS.md](ORIGINS.md); `tests/test_origins.py` checks this table.

## Checks before committing

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q
```
