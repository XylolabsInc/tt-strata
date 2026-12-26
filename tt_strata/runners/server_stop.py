# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stop a runner's server so that the runner still closes its chips.

`tt-model stop` sends SIGTERM. Python's default action ends the process at once, without the `finally` block that
releases the traces and closes the mesh.
"""

from contextlib import contextmanager
from http.server import HTTPServer, ThreadingHTTPServer
import signal
import sys
import threading

_stopping = threading.Event()
_defer_exit = False


def exit_on_sigterm() -> None:
    """Turn SIGTERM into SystemExit in the main thread. Call it before opening the device."""
    def stop(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second one must not interrupt the closing
        _stopping.set()
        if not _defer_exit:
            raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)


@contextmanager
def finish_capture_on_sigterm():
    """Let a main-thread capture finish even if SIGTERM arrives as Metal returns its trace ID."""
    global _defer_exit
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous, _defer_exit = _defer_exit, True
    try:
        yield
    finally:
        _defer_exit = previous
        if not previous and requested():
            raise SystemExit(0)


def requested() -> bool:
    """True once the server stops. Token loops check it between two steps."""
    return _stopping.is_set()


def report_worker_error(queue, stage, error):
    try:
        queue.put(("ERR", stage, repr(error)))
    except Exception as exc:
        error.add_note(f"Failed to report stage {stage} error: {exc!r}")


def stop_workers(queues, workers, *, grace=15):
    error = sys.exception()
    for queue in queues:
        try:
            queue.put(None)
        except Exception:
            pass
    cleanup_error = None
    for worker in workers:
        try:
            worker.join(timeout=grace)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
                if worker.is_alive():
                    raise RuntimeError(f"stage worker {worker.pid} is still running after SIGTERM")
        except Exception as exc:
            cleanup_error = cleanup_error or exc
    if cleanup_error is not None:
        if error is None:
            raise cleanup_error
        error.add_note(f"Worker cleanup failed: {cleanup_error!r}")


def serve(server, lock) -> None:
    """Serve until SIGTERM or Ctrl-C, then wait until no request uses the device."""
    try:
        server.serve_forever()
    except BaseException:
        _stopping.set()
        lock.acquire()  # held by the request that is running; never released, so no other one starts
        raise


class _TraceServer:
    _trace_error = None

    @contextmanager
    def trace_request(self, lock, trace_error, *, release=None):
        with lock:
            if self._trace_error is not None or requested():
                yield False
                return
            try:
                try:
                    yield True
                finally:
                    error = sys.exception()
                    if release is not None and not isinstance(error, (trace_error, SystemExit, KeyboardInterrupt)):
                        release()
            except trace_error as exc:
                self._trace_error = exc
                raise

    def service_actions(self):
        if self._trace_error is not None:
            raise self._trace_error
        super().service_actions()


class TraceHTTPServer(_TraceServer, HTTPServer):
    pass


class TraceThreadingHTTPServer(_TraceServer, ThreadingHTTPServer):
    pass
