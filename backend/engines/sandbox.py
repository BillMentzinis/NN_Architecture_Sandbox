"""Run user code (``code_to_graph``, shape validation) in a persistent, killable worker process.

User snippets are arbitrary Python: they can loop forever, call ``os._exit``,
segfault, or mutate global state (``sys.modules``, ``torch.set_default_dtype``).
Executing them in a separate process keeps the API server alive and clean.

One warm worker is kept around because a fresh process spends ~2.5 s importing
torch. Requests are serialized through it. On timeout or crash the worker is
killed and a replacement is started immediately, so it warms up while the
error response is being sent.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
import traceback
from multiprocessing.connection import Connection
from typing import Any

from engines.code_to_graph import CodeToGraphError

DEFAULT_TIMEOUT_S = float(os.environ.get("NN_SANDBOX_TIMEOUT_S", "30"))
STARTUP_TIMEOUT_S = 180.0
_POLL_INTERVAL_S = 0.05


def _worker_main(conn: Connection) -> None:
    """Worker loop. Runs in the child process; protocol is (kind, payload) tuples."""
    try:
        from engines.code_to_graph import CodeToGraphError as WorkerError
        from engines.code_to_graph import code_to_graph
        from engines.validate import validate_graph
    except BaseException as exc:  # pragma: no cover - environment problem
        conn.send(("fatal", f"{type(exc).__name__}: {exc}"))
        return

    tasks = {
        "code_to_graph": lambda kw: code_to_graph(**kw).model_dump(mode="json"),
        "validate": lambda kw: validate_graph(**kw),
    }
    conn.send(("ready", None))
    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):
            return  # parent went away
        if request is None:
            return
        try:
            task, kwargs = request
            conn.send(("ok", tasks[task](kwargs)))
        except WorkerError as exc:
            conn.send(("error", exc.to_dict()))
        except BaseException as exc:
            conn.send(
                (
                    "error",
                    {
                        "stage": "internal",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                )
            )


class TraceWorker:
    """Supervisor for a single worker process. Thread-safe; requests are serialized."""

    def __init__(
        self,
        timeout_s: float | None = None,
        startup_timeout_s: float = STARTUP_TIMEOUT_S,
    ) -> None:
        self.timeout_s = timeout_s if timeout_s is not None else DEFAULT_TIMEOUT_S
        self.startup_timeout_s = startup_timeout_s
        self._lock = threading.Lock()
        self._proc: mp.process.BaseProcess | None = None
        self._conn: Connection | None = None
        self._ready = False

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> None:
        """Start the worker without waiting for it (it warms up in the background)."""
        with self._lock:
            self._spawn_locked()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.send(None)
                except (OSError, BrokenPipeError):
                    pass
            if self._proc is not None:
                self._proc.join(timeout=2)
            self._kill_locked()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _spawn_locked(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._kill_locked()
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_worker_main, args=(child,), daemon=True, name="nn-sandbox-trace")
        proc.start()
        child.close()
        self._proc, self._conn, self._ready = proc, parent, False

    def _kill_locked(self) -> None:
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.kill()
            self._proc.join(timeout=5)
        if self._conn is not None:
            self._conn.close()
        self._proc, self._conn, self._ready = None, None, False

    def _restart_locked(self) -> int | None:
        exitcode = self._proc.exitcode if self._proc is not None else None
        self._kill_locked()
        self._spawn_locked()
        return exitcode

    # -- requests --------------------------------------------------------------
    def _wait_for_message(self, timeout_s: float) -> tuple[str, Any] | None:
        """Next message, or None on timeout. Raises EOFError if the worker died."""
        assert self._proc is not None and self._conn is not None
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                if self._conn.poll(_POLL_INTERVAL_S):
                    return self._conn.recv()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise EOFError("worker pipe closed") from exc
            if not self._proc.is_alive():
                try:  # it may have replied just before exiting
                    if self._conn.poll(0):
                        return self._conn.recv()
                except (EOFError, OSError):
                    pass
                raise EOFError("worker exited")
            if time.monotonic() >= deadline:
                return None

    def _ensure_ready_locked(self) -> None:
        self._spawn_locked()
        if self._ready:
            return
        try:
            message = self._wait_for_message(self.startup_timeout_s)
        except EOFError:
            code = self._restart_locked()
            raise CodeToGraphError("internal", f"Trace worker exited during startup (exit code {code}).")
        if message is None:
            self._restart_locked()
            raise CodeToGraphError("internal", "Trace worker did not start in time.")
        kind, payload = message
        if kind != "ready":
            self._restart_locked()
            raise CodeToGraphError("internal", f"Trace worker failed to start: {payload}")
        self._ready = True

    def run(self, task: str = "code_to_graph", **request: Any) -> dict[str, Any]:
        """Run ``task`` in the worker: ``code_to_graph`` (returns the GraphIR as a dict) or
        ``validate`` (returns the validation report)."""
        with self._lock:
            self._ensure_ready_locked()
            assert self._conn is not None
            try:
                self._conn.send((task, request))
                message = self._wait_for_message(self.timeout_s)
            except (EOFError, BrokenPipeError, OSError):
                if self._proc is not None:
                    self._proc.join(timeout=2)  # the pipe can break before the exit code is set
                code = self._restart_locked()
                raise CodeToGraphError(
                    "crash",
                    f"The trace worker exited unexpectedly (exit code {code}), e.g. os._exit(), "
                    "sys.exit() in a thread, or a native crash. It has been restarted.",
                ) from None
            if message is None:
                self._restart_locked()
                raise CodeToGraphError(
                    "timeout",
                    f"Tracing did not finish within {self.timeout_s:g} s (infinite loop or very "
                    "slow model?). The worker was stopped and restarted. Set NN_SANDBOX_TIMEOUT_S "
                    "to change the limit.",
                )
            kind, payload = message
            if kind == "ok":
                return payload
            raise CodeToGraphError(payload["stage"], payload["error"], payload.get("traceback"))
