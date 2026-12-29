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

## Five-trit host converter

A standard Linux x86-64 wheel build with a C compiler packages `libstrata_trit.so` alongside the five-trit module. The vector kernels are on by default for packs with five-trit experts. `STRATA_TRIT_SFPU=0` keeps the stock path. An optional `STRATA_TRIT_HOST_LIB` points to a separately built copy.

An editable install, a source tree and a wheel built without a compiler don't contain the library. There the loader compiles it on first use into `~/.cache/tt-strata/host` (`TT_STRATA_CACHE` moves the folder, `--cache-dir` doesn't) and reuses it on later starts. If it can't be compiled, written or loaded, the loader logs the reason and converts each layer in memory with NumPy. On Ling-3.2-flash that took 47 to 85 seconds per layer.

## Layout conventions

- Keep device kernel paths relative to `Path(__file__).parent / "cpp"` (never `Path(__file__).resolve().parent`),
  so editable installs and symlinked caches resolve kernel files reliably.
- Keep `import ttnn` inside device functions so host format helpers, MCKP planning, and CPU FP32 parity verifiers
  run on machines without `ttnn`.
- Pass model stores, compile caches, mesh descriptors, and output files via CLI flags or environment variables
  (`TT_STRATA_STORE`, `TT_STRATA_CACHE`, `TT_STRATA_RESULTS`, `TENSIX_1X4_MGD`, `TENSIX_MGD_DIR`,
  `TENSIX_KERNELS`) rather than hardcoded paths.

## Checks before committing

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q
```

### Release chat checks

Run the reference checks with the published tokenizers and chat templates.
In the test environment, install `transformers` with Jinja support, Prime
Intellect's `renderers` at `61ce06f`, and `mistral-common` with Tekken v15 support.
[Prime Intellect renderer](https://github.com/PrimeIntellect-ai/renderers/tree/61ce06f)

```sh
INTELLECT4_ASSETS=/path/to/intellect4-tokenizer \
DEEPSEEK_V41_ASSETS=/path/to/deepseek-tokenizer-and-template \
LING32_FLASH_ASSETS=/path/to/ling-flash-tokenizer-and-template \
NEMOCHONK_TOKENIZER=/path/to/tekken.json \
GLIMMER_ASSETS=/path/to/glimmer-tokenizer-and-template \
GLM53_ASSETS=/path/to/glm53-tokenizer-and-template \
HYDRA_ASSETS=/path/to/hydra-tokenizer-and-template \
PYTHONDONTWRITEBYTECODE=1 pytest -q -m chat_reference --require-chat-references
```

`--require-chat-references` fails the release check if a reference test would
skip. The default host run also exercises small tokenizer fixtures.

`tests/plain_prompt_ids.json` records plain prompts from the v0.1.4 DeepSeek
and Ling runners and the GLM-5.3 and hydra public wrappers that pin v0.1.4.
Use the tokenizer and template at the listed revisions. The fixtures include
the GLM-5.3 and hydra wrappers' low-effort shortcut for short completions.
