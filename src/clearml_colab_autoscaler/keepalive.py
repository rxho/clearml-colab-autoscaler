"""Rotating Jupyter-kernel keepalive.

Colab's idle reaper watches kernel activity, not a detached ``nohup`` agent.
Each iteration runs a short remote script that prints ``PID alive`` / ``PID dead``
every ``tick_sec`` for ``rotate_sec``. The local wait is bounded by
``os_timeout`` so a half-open WebSocket cannot stall past the 20-minute reaper.

Invariant, checked at construction and in config validation::

    os_timeout > exec_timeout > rotate_sec + tick_sec
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .colab_cli import ColabCLI, ColabSession, ColabTransientError
from .redact import redact

logger = logging.getLogger("clearml_colab_autoscaler.keepalive")


def validate_keepalive_timeouts(
    *,
    os_timeout: float,
    exec_timeout: float,
    rotate_sec: float,
    tick_sec: float,
) -> None:
    window = rotate_sec + tick_sec
    if not (os_timeout > exec_timeout > window):
        raise ValueError(
            "keepalive timeout invariant violated: "
            f"os_timeout ({os_timeout}) > exec_timeout ({exec_timeout}) > "
            f"rotate_sec + tick_sec ({window})"
        )


def render_heartbeat_script(rotate_sec: float, tick_sec: float) -> str:
    """Python executed on the Colab kernel. Ticks are flushed so the CLI sees them."""
    return f"""import os
import time

rotate = {float(rotate_sec)!r}
tick = {float(tick_sec)!r}
deadline = time.time() + rotate
pid_path = "/content/clearml_agent.pid"
while time.time() < deadline:
    alive = False
    try:
        with open(pid_path, encoding="utf-8") as handle:
            pid = int(handle.read().strip())
        os.kill(pid, 0)
        alive = True
    except Exception:
        alive = False
    print("PID alive" if alive else "PID dead", flush=True)
    remaining = deadline - time.time()
    if remaining <= 0:
        break
    time.sleep(min(tick, remaining))
"""


_TRANSIENT_DISCONNECT_MARKERS = (
    "connection was lost",
    "connection lost",
    "connection reset",
    "connection aborted",
    "connection refused",
    "timed out",
    "timeout",
    "websocket",
    "remotedisconnected",
    "eof occurred",
    "broken pipe",
    "ssl",
    "temporarily unavailable",
)


def is_transient_disconnect(exc: BaseException) -> bool:
    """True for the network hiccups a Colab WebSocket recovers from by itself."""
    text = str(exc).lower()
    return any(marker in text for marker in _TRANSIENT_DISCONNECT_MARKERS)


class KeepaliveManager:
    """One daemon thread per managed Colab session."""

    def __init__(
        self,
        cli: ColabCLI,
        *,
        session_prefix: str = "cml-colab-",
        tick_sec: float = 20.0,
        rotate_sec: float = 90.0,
        exec_timeout: float = 140.0,
        os_timeout: float = 175.0,
        max_consecutive_misses: int = 2,
        failure_backoff: float = 5.0,
        join_timeout: float = 2.0,
        cli_resolver: Callable[[str], ColabCLI] | None = None,
        sessions_provider: Callable[[], list[ColabSession]] | None = None,
    ) -> None:
        validate_keepalive_timeouts(
            os_timeout=os_timeout,
            exec_timeout=exec_timeout,
            rotate_sec=rotate_sec,
            tick_sec=tick_sec,
        )
        if max_consecutive_misses < 1:
            raise ValueError("max_consecutive_misses must be >= 1")
        self.cli = cli
        self._cli_resolver = cli_resolver
        self._sessions_provider = sessions_provider
        self.session_prefix = session_prefix
        self.tick_sec = tick_sec
        self.rotate_sec = rotate_sec
        self.exec_timeout = exec_timeout
        self.os_timeout = os_timeout
        self.max_consecutive_misses = max_consecutive_misses
        self.failure_backoff = failure_backoff
        self.join_timeout = join_timeout
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._stops: dict[str, threading.Event] = {}
        self._misses: dict[str, int] = {}
        self._transient_failures: dict[str, int] = {}
        self._gone: set[str] = set()

    def _cli_for(self, session_name: str) -> ColabCLI:
        return self._cli_resolver(session_name) if self._cli_resolver else self.cli

    def start(self, session_name: str, *, max_iterations: int | None = None) -> None:
        if not session_name.startswith(self.session_prefix):
            raise ValueError(
                f"refusing keepalive for non-managed session {session_name!r} "
                f"(prefix {self.session_prefix!r})"
            )
        with self._lock:
            existing = self._threads.get(session_name)
            if existing is not None and existing.is_alive():
                return
            stop = threading.Event()
            self._stops[session_name] = stop
            self._gone.discard(session_name)
            thread = threading.Thread(
                target=self._loop,
                args=(session_name, stop, max_iterations),
                name=f"keepalive-{session_name}",
                daemon=True,
            )
            self._threads[session_name] = thread
            thread.start()

    def stop(self, session_name: str) -> None:
        with self._lock:
            stop = self._stops.get(session_name)
            thread = self._threads.get(session_name)
        if stop is not None:
            stop.set()
        self._cli_for(session_name).cancel(f"exec:{session_name}")
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=self.join_timeout)

    def stop_all(self) -> None:
        with self._lock:
            names = list(self._threads)
        for name in names:
            self.stop(name)

    def is_running(self, session_name: str) -> bool:
        with self._lock:
            thread = self._threads.get(session_name)
        return thread is not None and thread.is_alive()

    def miss_count(self, session_name: str) -> int:
        with self._lock:
            return self._misses.get(session_name, 0)

    def transient_failure_count(self, session_name: str) -> int:
        """Consecutive heartbeat failures that looked like a network hiccup."""
        with self._lock:
            return self._transient_failures.get(session_name, 0)

    def reconcile(self) -> list[str]:
        """Attach keepalive to every existing managed session.

        A transient ``colab sessions`` error is re-raised so the caller does not
        treat it as "nothing to attach" and, worse, as "everything disappeared".
        """
        sessions = (self._sessions_provider or self.cli.list_sessions)()
        attached: list[str] = []
        for session in sessions:
            if session.name.startswith(self.session_prefix):
                self.start(session.name)
                attached.append(session.name)
        return attached

    def _loop(
        self,
        session_name: str,
        stop: threading.Event,
        max_iterations: int | None,
    ) -> None:
        misses = 0
        transient = 0
        iterations = 0
        try:
            while not stop.is_set():
                if max_iterations is not None and iterations >= max_iterations:
                    break
                iterations += 1
                started = time.monotonic()
                try:
                    self._heartbeat(session_name)
                except Exception as exc:
                    if not is_transient_disconnect(exc):
                        transient = 0
                        logger.warning(
                            "keepalive heartbeat failed for %s: %s",
                            session_name,
                            redact(str(exc)),
                        )
                    else:
                        # A Colab WebSocket drops now and then and reconnects on
                        # its own: warn once, then stay quiet until it is back.
                        transient += 1
                        self._set_transient_failures(session_name, transient)
                        if transient == 1:
                            logger.warning(
                                "keepalive heartbeat lost for %s: %s",
                                session_name,
                                redact(str(exc)),
                            )
                        else:
                            logger.debug(
                                "keepalive heartbeat still lost for %s (%d consecutive): %s",
                                session_name,
                                transient,
                                redact(str(exc)),
                            )
                else:
                    if transient:
                        logger.info(
                            "keepalive heartbeat recovered for %s after %d transient failure(s)",
                            session_name,
                            transient,
                        )
                    transient = 0
                    self._set_transient_failures(session_name, 0)
                if stop.is_set():
                    break
                try:
                    sessions = self._cli_for(session_name).list_sessions()
                except ColabTransientError as exc:
                    # Genuine misses are counted only after a successful listing.
                    logger.warning(
                        "transient colab sessions error for %s: %s",
                        session_name,
                        redact(str(exc)),
                    )
                    if stop.wait(self.failure_backoff):
                        break
                    continue
                if any(session.name == session_name for session in sessions):
                    misses = 0
                else:
                    misses += 1
                    if misses >= self.max_consecutive_misses:
                        logger.warning(
                            "session %s missing from colab sessions (%s consecutive); "
                            "stopping its keepalive",
                            session_name,
                            misses,
                        )
                        with self._lock:
                            self._gone.add(session_name)
                        break
                    logger.info(
                        "session %s missing from colab sessions (%s consecutive)",
                        session_name,
                        misses,
                    )
                # A real heartbeat blocks for rotate_sec. An instant return means
                # the exec did not run; back off so a broken CLI cannot hot-loop.
                if time.monotonic() - started < self.tick_sec and stop.wait(self.failure_backoff):
                    break
        finally:
            with self._lock:
                self._misses[session_name] = misses
                current = self._threads.get(session_name)
                if current is threading.current_thread():
                    self._threads.pop(session_name, None)
                    self._stops.pop(session_name, None)

    def _set_transient_failures(self, session_name: str, count: int) -> None:
        with self._lock:
            self._transient_failures[session_name] = count

    def _heartbeat(self, session_name: str) -> None:
        script = render_heartbeat_script(self.rotate_sec, self.tick_sec)
        path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                prefix="colab-keepalive-",
                delete=False,
                encoding="utf-8",
            ) as handle:
                handle.write(script)
                path = handle.name
            self._cli_for(session_name).exec_file(
                session_name,
                path,
                exec_timeout=self.exec_timeout,
                os_timeout=self.os_timeout,
            )
        finally:
            if path is not None:
                Path(path).unlink(missing_ok=True)
