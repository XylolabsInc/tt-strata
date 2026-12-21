# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Four-chip quality, trace parity, throughput and energy measurements."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_strata.wave2 import ROOT
from tt_strata.wave2.bh_store import atomic_json
from tt_strata.runners.decode_options import enable_measured
from tt_strata.wave2.model_specs import PROFILES, ModelSpec

QUALITY = (
    (
        "en_capital",
        "Answer with one word: What is the capital of France?",
        r"\bparis\b",
    ),
    ("en_opposite", "Answer with one word: What is the opposite of hot?", r"\bcold\b"),
    (
        "ko_capital",
        "대한민국의 수도는 어디인가요? 도시 이름만 답하세요.",
        r"서울(?:특별시|시)?|seoul",
    ),
    (
        "ko_translation",
        "영어 단어 apple을 한국어로 번역하세요. 단어만 답하세요.",
        r"사과",
    ),
    (
        "math_add",
        "Calculate 37 + 58. Give only the integer answer.",
        r"95",
    ),
    (
        "math_mul",
        "Calculate 12 * 13. Give only the integer answer.",
        r"156",
    ),
    (
        "code_python",
        "What does this Python print? print(sum([1, 2, 3, 4])) Answer only its output.",
        r"10",
    ),
    (
        "code_sort",
        "What does sorted([3, 1, 2]) return in Python? Answer only the list.",
        r"\[\s*1\s*,\s*2\s*,\s*3\s*\]",
    ),
)


class PowerSampler:
    """Integrate distinct hwmon board sensors. Missing coverage stays unavailable."""

    def __init__(self, sensors, interval=0.1):
        self.sensors = list(dict.fromkeys(Path(p).resolve() for p in sensors))
        self.interval, self.samples = interval, []
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None

    @staticmethod
    def discover():
        from tt_strata.runners.qwen38_runner import chip_sensors

        mapping = chip_sensors()
        visible = os.environ.get("TT_VISIBLE_DEVICES")
        chips = (
            [int(chip) for chip in visible.split(",")] if visible else sorted(mapping)
        )
        if (
            len(set(chips)) != 4
            or len(chips) != 4
            or any(chip not in mapping for chip in chips)
        ):
            raise ValueError(
                "Four visible chips need hwmon power, or pass two board sensors"
            )
        paths = [Path(mapping[chip]).resolve() for chip in chips]
        if len(set(paths)) != 4:
            raise ValueError(
                "Hwmon paths are shared, pass two independent board sensors"
            )
        return paths

    def _read(self):
        if not self.sensors:
            return
        try:
            watts = sum(float(path.read_text()) / 1e6 for path in self.sensors)
            if not math.isfinite(watts) or watts <= 0:
                raise ValueError("Nonpositive or nonfinite hwmon power")
            self.samples.append((time.perf_counter(), watts))
        except (OSError, ValueError) as exc:
            self.error = str(exc)

    def __enter__(self):
        self._read()

        def run():
            while not self.stop_event.wait(self.interval):
                self._read()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self._read()

    def result(self, tokens, start, end):
        if (
            not self.sensors
            or self.error
            or len(self.samples) < 2
            or not self.samples[0][0] <= start < end <= self.samples[-1][0]
        ):
            return {
                "power_w": None,
                "joules_per_token": None,
                "power_error": self.error or "Four-chip hwmon coverage unavailable",
            }
        energy = 0.0
        for (t0, w0), (t1, w1) in zip(self.samples, self.samples[1:]):
            left, right = max(start, t0), min(end, t1)
            if right > left:
                slope = (w1 - w0) / (t1 - t0)
                energy += (right - left) * (w0 + slope * ((left + right) / 2 - t0))
        duration = end - start
        return {
            "power_w": energy / duration,
            "joules_per_token": energy / tokens,
            "energy_j": energy,
            "power_duration_s": duration,
            "power_samples": len(self.samples),
            "sensors": [str(p) for p in self.sensors],
        }


def generate(model, tokens, count, *, traced, eos=()):
    token = model.prefill(tokens)
    output = [token]
    for _ in range(count - 1):
        if token in eos:
            break
        token = model.step(token, traced=traced)
        output.append(token)
    return output


def trace_parity(model, tokens, count=32):
    token = model.prefill(tokens)
    eager = []
    for _ in range(count):
        token = model.step(token, traced=False)
        eager.append(token)
    model.capture(tokens)
    token = model.prefill(tokens)
    traced = []
    for _ in range(count):
        token = model.step(token, traced=True)
        traced.append(token)
    matched = sum(a == b for a, b in zip(eager, traced))
    return {
        "matched": matched,
        "total": count,
        "eager": eager,
        "traced": traced,
        "pass": len(eager) == len(traced) == count and matched == count,
    }


def load_tokenizer(directory, store):
    from tensix_runner import generate as tr_generate

    if directory is None:
        from huggingface_hub import snapshot_download

        revision = store.manifest["revision"]
        directory = snapshot_download(
            store.spec.repo,
            revision=revision
            if revision and not revision.startswith("local:")
            else None,
            allow_patterns=[
                "tokenizer.json",
                "tokenizer_config.json",
                "generation_config.json",
                "chat_template.jinja",
                "chat_template.json",
            ],
        )
    export = SimpleNamespace(
        root=Path(directory),
        config=store.manifest["config"],
        text_config=store.text_config,
    )
    tokenizer = tr_generate.tokenizer(export)
    eos = tr_generate.stop_ids(export, tokenizer)

    def chat_ids(prompt):
        rendered = tr_generate.chat_prompt(
            export, [{"role": "user", "content": prompt}]
        )
        return tokenizer.encode(rendered, add_special_tokens=False).ids

    return tokenizer, chat_ids, eos


def quality_suite(model, tokenizer, chat_ids, eos, *, traced, max_tokens=512):
    result = []
    for name, prompt, pattern in QUALITY:
        ids = generate(model, chat_ids(prompt), max_tokens, traced=traced, eos=eos)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        raw = tokenizer.decode(
            [token for token in ids if token not in eos], skip_special_tokens=False
        )
        for marker in ("</think>", "<|think:end|>", "<|content|>", "<|channel|>final<|message|>", "<|end_of_thought|>"):
            if marker in raw:
                raw = raw.rsplit(marker, 1)[-1]
        answer = raw.strip().strip('`*_".!。 \n')
        first_line = answer.splitlines()[0].strip().strip('`*_".!。 ') if answer else ""
        passed = bool(
            re.fullmatch(pattern, answer, re.IGNORECASE)
            or re.fullmatch(rf"(?:{pattern})(?:입니다|이에요|예요)?", first_line, re.IGNORECASE)
        )
        result.append(
            {
                "name": name,
                "prompt": prompt,
                "text": text,
                "answer": answer,
                "pass": passed,
                "tokens": len(ids),
            }
        )
        print(f"QUALITY {name}: {'PASS' if passed else 'FAIL'}", flush=True)
    return {
        "passed": sum(item["pass"] for item in result),
        "total": len(QUALITY),
        "items": result,
    }


def benchmark(model, prompt_tokens, *, traced, sensors, decode_tokens=128):
    # d0 follows a one-token seed; d4096 has 4096 real prefix tokens.
    result = {}
    for depth in (0, 4096):
        prefix = (
            [prompt_tokens[0]]
            if depth == 0
            else (prompt_tokens * -(-depth // len(prompt_tokens)))[:depth]
        )
        token = model.prefill(prefix)
        with PowerSampler(sensors) as power:
            start = time.perf_counter()
            for _ in range(decode_tokens):
                token = model.step(token, traced=traced)
            end = time.perf_counter()
        elapsed = end - start
        telemetry = power.result(decode_tokens, start, end)
        if telemetry["power_w"] is None:
            raise RuntimeError(telemetry["power_error"])
        result[f"tg{decode_tokens}_d{depth}"] = {
            "tokens": decode_tokens,
            "seconds": elapsed,
            "tokens_per_second": decode_tokens / elapsed,
            "prefix_tokens": len(prefix),
            **telemetry,
        }
    prefix = (prompt_tokens * -(-512 // len(prompt_tokens)))[:512]
    model.prefill(prefix)
    start = time.perf_counter()
    model.prefill(prefix)
    elapsed = time.perf_counter() - start
    result["pp512"] = {
        "tokens": 512,
        "seconds": elapsed,
        "tokens_per_second": 512 / elapsed,
    }
    return result


@contextmanager
def chip_lock(path):
    """Acquire before importing ttnn; independent jobs can use this same lock."""
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Four-chip lock is held: {path}") from exc
        yield


def main(argv=None, *, allowed=None, default=None):
    p = argparse.ArgumentParser(description="Wave 2 native 1x4 TP4+EP4 runner")
    choices = allowed or tuple(PROFILES)
    p.add_argument(
        "--model", choices=choices, required=default is None, default=default
    )
    p.add_argument("--store", type=Path)
    p.add_argument("--mode", choices=("bfp4_r", "mckp", "bfp4"))
    p.add_argument("--max-seq", type=int, default=32768)
    p.add_argument("--trace-mib", type=int, default=96)
    p.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--quality", action="store_true")
    p.add_argument("--check-trace", action="store_true")
    p.add_argument("--prompt", default="Explain why the sky is blue in one sentence.")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument(
        "--tokenizer",
        type=Path,
        help="Directory with tokenizer.json and the chat template",
    )
    p.add_argument("--kernels", type=Path, default=os.environ.get("TENSIX_KERNELS"))
    p.add_argument(
        "--mgd",
        type=Path,
        default=os.environ.get("TENSIX_1X4_MGD")
        or os.environ.get("TT_MESH_GRAPH_DESC_PATH"),
    )
    p.add_argument(
        "--chip-lock", type=Path, default=Path(tempfile.gettempdir()) / "tt-strata-four-chip.lock"
    )
    p.add_argument("--power-sensor", type=Path, action="append")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--inspect",
        action="store_true",
        help="Validate and print metadata without importing ttnn",
    )
    args = p.parse_args(argv)
    spec, adapter, index = ModelSpec.load(args.model)
    report = spec.validate(adapter, index)
    if args.inspect:
        print(json.dumps({"spec": spec.to_dict(), "validation": report}, indent=2))
        return 0
    if args.store is None:
        p.error("--store is required")
    if args.tokens < 1:
        p.error("--tokens must be positive")
    if args.max_seq % 32 or not 0 < args.max_seq <= spec.max_seq:
        p.error("--max-seq must be whole tiles within the checkpoint limit")
    if args.trace and args.trace_mib <= 0:
        p.error("--trace-mib must be positive for traced decode")
    if not args.mgd or not args.mgd.is_file():
        p.error("Supply the QuietBox 2 1×4 mesh graph descriptor with --mgd")
    if args.power_sensor and (
        len(args.power_sensor) not in {2, 4}
        or len({path.resolve() for path in args.power_sensor}) != len(args.power_sensor)
    ):
        p.error("Supply two distinct board sensors or four distinct chip sensors")
    if args.bench and args.max_seq < 4096 + 128:
        p.error("Benchmarks need --max-seq >= 4224")
    if not args.trace and args.check_trace:
        p.error("--check-trace requires --trace")
    output = args.out or Path("results") / f"{args.model}_4chip.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "model": args.model,
        "repo": spec.repo,
        "geometry": {
            "chips": 4,
            "mesh": [1, 4],
            "fabric": "FABRIC_1D_RING",
            "host_hops": 0,
        },
        "mode": args.mode or PROFILES[args.model].mode,
        "max_seq": args.max_seq,
        "trace": args.trace,
        "status": "running",
    }
    model, dev = None, None
    with chip_lock(args.chip_lock):
        try:
            # Pin topology before ttnn/UMD initializes, and refuse a missing ring.
            os.environ["STRATA_FABRIC"] = "FABRIC_1D_RING"
            os.environ["TENSIX_FABRIC_CONFIG"] = "FABRIC_1D_RING"
            os.environ["STRATA_CCL_TOPO"] = "ring"
            enable_measured(args.model)
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = str(args.mgd.resolve())
            import ttnn
            from tensix_runner import kernels
            from tt_strata.runners import bh_tp4_ops as tp

            from tt_strata.wave2.device_runtime import DeviceModel, WaveStore

            if args.kernels:
                os.environ["TENSIX_KERNELS"] = str(args.kernels.resolve())
                kernels.enable(str(args.kernels))
            elif PROFILES[args.model].runner in {"qwen35", "nemotron"}:
                raise ValueError(
                    "Hybrid kernels require --kernels /path/to/tensix-kernels"
                )
            if not hasattr(ttnn.FabricConfig, "FABRIC_1D_RING") or os.environ.get(
                "TT_METAL_SIMULATOR"
            ):
                raise RuntimeError("This ttnn build does not expose FABRIC_1D_RING")
            store = WaveStore(args.store, args.model)
            tokenizer, chat_ids, eos = load_tokenizer(args.tokenizer, store)
            prompt = chat_ids(args.prompt)
            sensors = (
                (args.power_sensor or PowerSampler.discover()) if args.bench else ()
            )
            dev = tp.open_mesh(
                4,
                fabric="FABRIC_1D_RING",
                trace_region_size=args.trace_mib << 20 if args.trace else 0,
            )
            if dev.get_num_devices() != 4 or "BLACKHOLE" not in str(dev.arch()).upper():
                raise RuntimeError("Expected four Blackhole chips")
            model = DeviceModel(store, dev, args.max_seq, mode=args.mode)
            from tt_strata.runners.qwen38_runner import dram_usage_summary

            result["dram"] = dram_usage_summary(dev)
            if args.trace:
                # Parity is mandatory before publishing any traced measurements.
                parity = result["eager_vs_traced"] = trace_parity(model, prompt)
                status = f"EAGER_VS_TRACED {parity['matched']}/{parity['total']}"
                print(status, flush=True)
                if not parity["pass"]:
                    raise RuntimeError(status)
            if args.quality or args.bench:
                result["quality"] = quality_suite(
                    model, tokenizer, chat_ids, eos, traced=args.trace
                )
                if result["quality"]["passed"] != 8:
                    raise RuntimeError("The eight-prompt quality gate failed")
            if args.bench:
                result["benchmarks"] = benchmark(
                    model, prompt, traced=args.trace, sensors=sensors
                )
            else:
                ids = generate(model, prompt, args.tokens, traced=args.trace, eos=eos)
                result["generation"] = {
                    "tokens": ids,
                    "text": tokenizer.decode(ids, skip_special_tokens=True),
                }
                print(result["generation"]["text"])
            result["status"] = "pass"
        except Exception as exc:
            result.update(status="fail", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            atomic_json(output, result)
            if model is not None:
                model.close()
            if dev is not None:
                ttnn.close_mesh_device(dev)
    print(f"Results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
