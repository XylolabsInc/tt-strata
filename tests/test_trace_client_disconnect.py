# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.runners import glimmer_runner, server_stop


def test_disconnect_releases_trace_before_the_next_request(monkeypatch):
    events = []
    live = []

    def generate(ids, **kw):
        assert not live
        live.append(ids[0])
        events.append(("decode", ids[0]))
        return ids, {"prompt_tokens": 1, "gen_tokens": 1}

    def release():
        events.append(("release", live.pop()))

    def server(address, handler):
        fake = server_stop.TraceHTTPServer.__new__(server_stop.TraceHTTPServer)
        fake.handler = handler
        return fake

    def serve(server, lock):
        def request(token, disconnect=False):
            def send(data):
                assert not live
                events.append(("send", token))
                if disconnect:
                    raise BrokenPipeError

            handler = server.handler.__new__(server.handler)
            body = json.dumps({"messages": [{"role": "user", "content": str(token)}]}).encode()
            handler.server = server
            handler.path = "/v1/chat/completions"
            handler.rfile = BytesIO(body)
            handler.headers = {"Content-Length": str(len(body))}
            handler.wfile = SimpleNamespace(write=send)
            handler.send_response = handler.send_header = handler.end_headers = Mock()
            handler.do_POST()

        with pytest.raises(BrokenPipeError):
            request(1, disconnect=True)
        request(2)
        assert not lock.locked()

    monkeypatch.setattr(server_stop, "TraceThreadingHTTPServer", server)
    monkeypatch.setattr(server_stop, "serve", serve)
    monkeypatch.setattr(glimmer_runner, "_chat_ids", lambda tok, msgs, **_: [int(msgs[0]["content"])])
    host = SimpleNamespace(generate=generate, release_trace=release, max_seq=64)
    glimmer_runner.run_server(host, SimpleNamespace(decode=lambda *a, **kw: "text"), set(), "test", "localhost", 0)
    assert events == [("decode", 1), ("release", 1), ("send", 1), ("decode", 2), ("release", 2), ("send", 2)]
