# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""SIGTERM must reach the runners' `finally` block, which closes the chips."""

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
RUNNERS = ROOT / "tt_strata" / "runners"

SERVER = """
import sys, threading, time
from http.server import BaseHTTPRequestHandler, {cls}
from tt_strata.runners import server_stop

lock = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        with lock:
            print("answer starts", flush=True)
            for _ in range(600):
                if server_stop.requested():
                    break
                time.sleep(0.05)
            print("answer ends", flush=True)
        self.send_response(200); self.end_headers()

server_stop.exit_on_sigterm()
try:
    if "load" in sys.argv:
        print("loading", flush=True)
        time.sleep(30)
    server = {cls}(("127.0.0.1", 0), Handler)
    print(server.server_port, flush=True)
    server_stop.serve(server, lock)
finally:
    time.sleep(0.3)
    print("chips closed", flush=True)
"""


def start(cls="ThreadingHTTPServer", *args):
    return subprocess.Popen(
        [sys.executable, "-c", SERVER.format(cls=cls), *args], cwd=ROOT, stdout=subprocess.PIPE, text=True,
    )


def finish(proc):
    try:
        out, _ = proc.communicate(timeout=15)
    finally:
        proc.kill()
    assert proc.returncode == 0
    return out.split("\n")[:-1]


@pytest.mark.parametrize("args", [(), ("load",)])
def test_sigterm_closes_an_idle_or_loading_server(args):
    proc = start("ThreadingHTTPServer", *args)
    proc.stdout.readline()
    proc.send_signal(signal.SIGTERM)
    assert finish(proc) == ["chips closed"]


@pytest.mark.parametrize("cls", ["ThreadingHTTPServer", "HTTPServer"])
def test_sigterm_ends_the_running_answer_before_the_chips_close(cls):
    proc = start(cls)
    port = int(proc.stdout.readline())
    client = subprocess.Popen(
        [sys.executable, "-c", f"import urllib.request as u; u.urlopen('http://127.0.0.1:{port}/', timeout=20)"],
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout.readline() == "answer starts\n"
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.1)
    proc.send_signal(signal.SIGTERM)  # must not interrupt the closing
    out = finish(proc)
    client.wait(timeout=20)
    # A single-threaded server is interrupted inside the answer itself.
    assert out == (["answer ends", "chips closed"] if cls == "ThreadingHTTPServer" else ["chips closed"])


def test_every_server_stops_this_way():
    servers = [p for p in RUNNERS.glob("*.py") if "HTTPServer((" in p.read_text()]
    assert len(servers) >= 5
    for path in servers:
        text = path.read_text()
        assert "serve_forever" not in text, path.name
        main = text[text.index("def main("):]
        assert main.index("server_stop.exit_on_sigterm()") < main.index("open_mesh("), path.name
        assert "server_stop.requested()" in text, path.name


def test_a_server_that_ends_by_itself_leaves_later_answers_alone():
    import threading
    from types import SimpleNamespace

    from tt_strata.runners import server_stop

    lock = threading.Lock()
    server_stop.serve(SimpleNamespace(serve_forever=lambda: None), lock)
    assert not server_stop.requested()
    assert lock.acquire(blocking=False)
