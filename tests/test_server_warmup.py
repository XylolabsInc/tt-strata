# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A server must have run every shape before it listens."""

import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tt_strata.runners import nemochonk_runner, server_warmup
from tt_strata.runners.prompt_pieces import PROMPT_LENGTHS, groups_capacity, groups_starts, prompt_pieces, warm_up_steps

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("max_seq", [2048, 4224])
def test_pieces_cover_every_prompt_with_fixed_lengths(max_seq):
    for length in range(1, 2049):
        pieces = prompt_pieces(length, max_seq)
        assert [start for start, _, _ in pieces] == list(range(0, length, 512))
        assert sum(tokens for _, tokens, _ in pieces) == length
        assert all(tokens <= rows and rows in PROMPT_LENGTHS for _, tokens, rows in pieces)
        assert all(tokens == rows == 512 for _, tokens, rows in pieces[:-1])


def test_a_short_cache_bounds_the_last_piece():
    assert prompt_pieces(600, 608) == [(0, 512, 512), (512, 88, 96)]


def host(max_seq=4224, topk=2048):
    h = nemochonk_runner.NemoChonkHost.__new__(nemochonk_runner.NemoChonkHost)
    h.max_seq, h.dsa_topk, h.blocks = max_seq, topk, [SimpleNamespace(mixer_type="dsa")]
    h.shapes, h.positions = set(), []

    def prefill(tokens):
        for start, _, rows in prompt_pieces(len(tokens), max_seq):
            h.shapes.add((start > 0, rows))
        return 5, {}

    def step(token, pos):
        h.positions.append(pos)
        return 5, {}

    h.reset_states, h.prefill, h.step = lambda: None, prefill, step
    h.store = SimpleNamespace(blocks=[{"mixer_type": "dsa"}], params={"dsa": {"topk": topk}})
    return h


@pytest.mark.parametrize("max_seq", [512, 1024, 4224])
def test_warm_up_runs_every_shape_a_request_can_use(max_seq):
    h = host(max_seq)
    for _, run in h.warm_up_steps():
        run()
    ran, h.shapes = h.shapes, set()
    for length in range(1, min(max_seq, 2048) + 1):
        h.prefill([1] * length)
    assert h.shapes <= ran
    assert min(h.positions) < 2048
    assert (max(h.positions) >= 2048 + 2) == (max_seq == 4224)


def test_a_runner_with_shorter_pieces_is_warm_for_every_length():
    lengths, ran = (32, 128, 256), set()

    def prefill(tokens):
        ran.update((start > 0, rows) for start, _, rows in prompt_pieces(len(tokens), 4224, lengths))
        return 5

    for _, run in warm_up_steps(reset=lambda: None, prefill=prefill, decode=lambda *_: 5, limit=4223, lengths=lengths):
        run()
    warm = set(ran)
    for length in range(1, 4224):
        prefill([1] * length)
    assert ran == warm and max(rows for _, rows in ran) == 256


@pytest.mark.parametrize("max_seq", [1280, 2080, 4096, 4224])
@pytest.mark.parametrize("rates", [(1, 2), (4, 128)])
def test_warm_up_runs_every_step_of_a_compressed_cache(rates, max_seq):
    ran = set()

    def shape(start, rows):
        most = [max(32, (max_seq // rate + 31) // 32 * 32) for rate in rates]
        capacity = [groups_capacity(start + rows, rate, m) for rate, m in zip(rates, most)]
        assert all((start + rows) // rate <= c for rate, c in zip(rates, capacity))
        # Each layer has one rate, so its shapes depend on that one only.
        return {(start > 0 and rows > 1, rows, rate, c) for rate, c in zip(rates, capacity)}

    def prefill(tokens):
        for start, _, rows in prompt_pieces(len(tokens), max_seq):
            ran.update(shape(start, rows))
        return 5

    def decode(token, pos):
        ran.update(shape(pos, 1))
        return 5

    starts = sorted({512}.union(*(groups_starts(rate, max_seq) for rate in rates)))
    for _, run in warm_up_steps(reset=lambda: None, prefill=prefill, decode=decode, limit=max_seq - 1, starts=starts):
        run()
    warm = set(ran)
    for length in range(1, max_seq):
        prefill([1] * length)
        decode(5, length)
    assert ran == warm


def test_warm_up_reports_progress(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TT_METAL_CACHE", str(tmp_path))

    def build():
        import time
        (tmp_path / "1/kernels/reader/77").mkdir(parents=True)
        time.sleep(0.2)

    server_warmup.warm_up([("a first answer", build), ("a prompt of 127 tokens", lambda: None)], every=0.05)
    out = capsys.readouterr().out
    assert "[warm-up] running representative prompt lengths for padded shapes" in out
    assert "[warm-up] step 1 of 2, a first answer: 1 kernels built, 0:00 min" in out
    assert "[warm-up] step 2 of 2, a prompt of 127 tokens: done" in out
    assert "1 kernels built" in out.splitlines()[-1]


def test_sigterm_ends_a_warm_up_and_closes_the_chips():
    code = """
import time
from tt_strata.runners import server_stop, server_warmup
server_stop.exit_on_sigterm()
def build():
    print("building", flush=True)
    for _ in range(600): time.sleep(0.05)
try:
    server_warmup.warm_up([("a first answer", build)])
    print("listening", flush=True)
finally:
    print("chips closed", flush=True)
"""
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    while proc.stdout.readline() != "building\n":
        pass
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=15)
    assert (proc.returncode, out) == (0, "chips closed\n")


def test_nemochonk_warms_up_before_it_listens():
    text = (ROOT / "tt_strata/runners/nemochonk_runner.py").read_text()
    main = text[text.index("def main("):]
    assert main.index("exit_on_sigterm()") < main.index("warm_up(host.warm_up_steps())") < main.index("run_server(")
