# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tracing and metrics for AgentBox, built on Monarch telemetry.

Thin wrappers around Monarch's telemetry system. Import from here rather than
from ``monarch._src.*``.

Profiling
---------
AgentBox records spans around its lifecycle operations (``agentbox.connect``,
``agentbox.acquire_machine``, ``agentbox.container.start``, commands, file
copies, Slurm commands, ...). :class:`profile` collects them, in the style of
``torch.autograd.profiler.profile``::

    from agentbox import AgentBoxManager
    from agentbox.telemetry import profile

    with profile() as prof:
        with AgentBoxManager.create_local(num_workers=1) as manager:
            with manager.acquire_machine() as machine:
                machine.run("true")
    print(prof.key_averages().table())
    prof.export_chrome_trace("trace.json")  # open in Perfetto

Add your own spans with :func:`span` or :func:`traced`.

SQL
---
For your own queries, :func:`enable_telemetry` returns Monarch's SQL client
and :func:`read_spans` turns its rows into :class:`SpanRecord` objects.
Monarch stores user spans as ``name = 'python_user_span'`` with
``<span name>#<id>`` inside ``fields_json``, where the id is unique to the
span. Each span also writes one line to the ``events`` table,
``<span name>#<id> thread=<Python thread> [task=<asyncio task>]
<key>=<value> ...``, just before it closes. Other tables include ``actors``,
``meshes``, ``span_events``, ``messages``, and ``actor_status_events``.

Spans from the resource manager (``agentbox.pool.*``, ``agentbox.slurm.*``)
and from workers on this host (``agentbox.machine.init``,
``agentbox.container.instance_start``) are collected too, as long as
telemetry was enabled before the manager started them. They report to the
sidecar over a Unix socket on this host, so spans recorded on Slurm workers
running on other hosts are not collected. Rows arrive within about a second.

Metrics
-------
Command counts and durations (``agentbox.command.*``) and the live number of
machines and containers (``agentbox.resources.active``) are OpenTelemetry
metrics. They are exported over OTLP only, not to the SQL tables; call
:func:`configure_otel` before creating a manager to send them to a collector.
Create your own instruments with :func:`get_meter`::

    meter = get_meter()
    requests = meter.create_counter("requests_total")
    requests.add(1, attributes={"endpoint": "/run"})
"""

from __future__ import annotations

import asyncio
import atexit
import functools
import getpass
import inspect
import json
import logging
import os
import re
import threading
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol, TYPE_CHECKING, TypeVar

from monarch._src.actor.telemetry import Counter, Histogram, Meter, UpDownCounter


if TYPE_CHECKING:
    from monarch._src.job._telemetry_query_client import QueryEngineClient


__all__ = [
    "Counter",
    "Histogram",
    "KeyAverages",
    "OtelConfig",
    "Span",
    "SpanRecord",
    "SpanStats",
    "UpDownCounter",
    "chrome_trace",
    "configure_otel",
    "disable_telemetry",
    "enable_telemetry",
    "export_chrome_trace",
    "get_meter",
    "get_tracer",
    "key_averages",
    "profile",
    "read_spans",
    "record_active",
    "record_command_metrics",
    "span",
    "traced",
]


logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])


@dataclass
class OtelConfig:
    """Environment-variable configuration for Monarch's OpenTelemetry export.

    Monarch reads these variables when a process starts, so apply them with
    :func:`configure_otel` before creating a manager. Local workers inherit
    them; Slurm workers must receive them through the sbatch environment.

    Once the endpoint is set, Monarch also exports its built-in metrics
    (mailbox posts, messages sent and received, queue sizes) and structured
    logs.

    Args:
        endpoint: OTLP/HTTP collector endpoint, e.g. ``"http://localhost:4318"``.
        service_name: ``service.name`` resource attribute (default
            ``"agentbox"``).
        export_interval: How often metrics are pushed, e.g. ``"5s"``. Monarch's
            default is ``"1s"``.
        headers: Extra exporter headers as ``key=value,key=value`` (e.g. auth).
        timeout: Export request timeout, e.g. ``"10s"``.
        enable_metrics: ``False`` disables metric export but keeps logs.
        unified_layer: The unified tracing layer provides the OTLP log sink;
            disable it only if you supply your own.
    """

    endpoint: str
    service_name: str = "agentbox"
    export_interval: str | None = None
    headers: str | None = None
    timeout: str | None = None
    enable_metrics: bool = True
    unified_layer: bool = True
    _extra: dict[str, str] = field(default_factory=dict, repr=False)

    def as_env(self) -> dict[str, str]:
        """Return the environment variables for this config."""
        env = {
            "OTEL_EXPORTER_OTLP_ENDPOINT": self.endpoint,
            "OTEL_SERVICE_NAME": self.service_name,
            "ENABLE_OTEL_METRICS": "true" if self.enable_metrics else "false",
            "USE_UNIFIED_LAYER": "true" if self.unified_layer else "false",
        }
        if self.export_interval is not None:
            env["OTEL_METRIC_EXPORT_INTERVAL"] = self.export_interval
        if self.headers is not None:
            env["OTEL_EXPORTER_OTLP_HEADERS"] = self.headers
        if self.timeout is not None:
            env["OTEL_EXPORTER_OTLP_TIMEOUT"] = self.timeout
        env.update(self._extra)
        return env


def configure_otel(config: OtelConfig) -> None:
    """Apply *config* to ``os.environ`` so Monarch processes inherit it.

    Call before creating a manager: local workers are started from this
    process and inherit its environment.
    """
    os.environ.update(config.as_env())
    logger.info(
        "OTEL configured: endpoint=%s service=%s", config.endpoint, config.service_name
    )


def enable_telemetry(*, retention_secs: int = 600) -> QueryEngineClient:
    """Start collecting telemetry and return a SQL query client.

    Call before creating a manager: only processes started afterwards report
    to the collector. Monarch keeps the data in a sidecar process; the
    returned client's ``query(sql)`` returns ``{"rows": [{column: value}]}``.

    Telemetry stays on until the interpreter exits, when the sidecar is
    stopped if this process started it. Calling this again returns the same
    client. Monarch connects a process to a sidecar once, so it can't be
    turned back on after :func:`disable_telemetry`.

    Args:
        retention_secs: How long rows in the high-volume message tables
            (``sent_messages``, ``messages``, ``message_status_events``) are
            kept. ``0`` keeps everything. Only applies when this call starts
            the sidecar.

    Raises:
        RuntimeError: If :func:`disable_telemetry` already turned telemetry
            off in this process, or the sidecar failed to start.
    """
    global _query_client, _connection
    with _lifecycle_lock:
        if _connection is not None:
            _query_client = _connection
            return _connection
        if _disconnected:
            raise RuntimeError(
                "Telemetry can't be turned back on after disable_telemetry() in "
                "the same process: Monarch connects a process to its telemetry "
                "sidecar only once, and spans sent afterwards would be lost."
            )
        from monarch._src.job._telemetry_query_client import QueryEngineClient
        from monarch._src.job.job_sidecar import find_job_sidecar
        from monarch._src.job.telemetry_config import (
            install_sidecar_socket_sink,
            Telemetry,
            TelemetryConfig,
        )

        apply_id = _apply_id()
        started = find_job_sidecar(apply_id) is None
        config = TelemetryConfig(retention_secs=retention_secs, include_dashboard=False)
        try:
            response = Telemetry(config).ensure_open(apply_id, host_meshes={})
        except EOFError as err:
            # The sidecar died before handing back its address, so Monarch's
            # unpickle of the reply hit EOF ("Ran out of input").
            raise RuntimeError(
                f"Monarch telemetry sidecar for {apply_id!r} exited during "
                "startup; see its logs for the cause."
            ) from err
        # Registers a startup hook so processes spawned from now on report to
        # the sidecar.
        install_sidecar_socket_sink(response["socket_path"])
        if started:
            # The sidecar is a detached process that would outlive this one.
            atexit.register(_stop_sidecar, apply_id)
        _connection = _query_client = QueryEngineClient(response["telemetry_url"])
        return _connection


def disable_telemetry(apply_id: str | None = None) -> bool:
    """Stop the telemetry sidecar now instead of at interpreter exit.

    Telemetry can't be turned back on in this process afterwards; see
    :func:`enable_telemetry`. If ``AGENTBOX_TELEMETRY_APPLY_ID`` makes
    several processes share one sidecar, stopping it ends telemetry for all
    of them.

    Returns:
        ``True`` if a running sidecar was stopped. Failures are logged, not
        raised.
    """
    global _query_client, _connection, _disconnected
    with _lifecycle_lock:
        if _connection is not None:
            _query_client = _connection = None
            _disconnected = True
    return _stop_sidecar(apply_id or _apply_id())


def _stop_sidecar(apply_id: str) -> bool:
    from monarch._src.job.job_sidecar import find_job_sidecar

    try:
        sidecar = find_job_sidecar(apply_id)
        if sidecar is None:
            return False
        sidecar.shutdown()
    except Exception:
        logger.warning("Failed to stop telemetry sidecar %r", apply_id, exc_info=True)
        return False
    logger.info("Stopped telemetry sidecar %r", apply_id)
    return True


def _apply_id() -> str:
    """Monarch's key for this process's telemetry sidecar.

    Monarch reuses an existing sidecar for the same id and derives its Unix
    socket path from it. The default is unique per process, so concurrent
    jobs don't share a sidecar. Set ``AGENTBOX_TELEMETRY_APPLY_ID`` to share
    one across cooperating processes.
    """
    override = os.environ.get("AGENTBOX_TELEMETRY_APPLY_ID")
    if override:
        return override
    try:
        user = getpass.getuser()
    except Exception:
        user = str(os.getuid()) if hasattr(os, "getuid") else "default"
    user = re.sub(r"[^A-Za-z0-9_.-]", "_", user) or "default"
    return f"agentbox-{user}-{os.getpid()}"


# The client from enable_telemetry() in this process, or None while off.
# The active client; None while telemetry is off, which makes barriers no-ops.
_query_client: QueryEngineClient | None = None
# This process's connection to its sidecar, made at most once: Monarch can't
# connect a process twice.
_connection: QueryEngineClient | None = None
# Set by disable_telemetry(): Monarch can't reconnect this process afterwards.
_disconnected = False
_lifecycle_lock = threading.Lock()

_BARRIER = "agentbox.telemetry.barrier"
_BARRIER_TIMEOUT_SECS = 10.0


def _emit_barrier(token: str) -> None:
    """Log a barrier marker from the calling process; see :func:`_drain`."""
    from monarch._src.actor.telemetry import log_with_tracing

    log_with_tracing(logging.INFO, f"{_BARRIER} token={token}")


def _barriers_arrived(client: QueryEngineClient, tokens: Iterable[str]) -> set[str]:
    """Return the *tokens* whose barrier markers are queryable."""
    tokens = list(tokens)
    where = " OR ".join(
        f"fields_json LIKE '%{_BARRIER} token={token}%'" for token in tokens
    )
    rows = client.query(f"SELECT fields_json FROM events WHERE {where}")["rows"]
    seen = " ".join(str(row.get("fields_json", "")) for row in rows)
    return {token for token in tokens if f"token={token}" in seen}


class _Drainable(Protocol):
    """A live AgentBox object that can drain the process behind it."""

    def _telemetry_barrier(self, token: str) -> bool:
        """Have the process log a barrier marker with *token*.

        Returns once the marker is logged, or ``False`` if there's no
        process to drain.
        """
        ...


# Live machines and managers, so profile() can drain processes that are still
# running when it exits. Weak, so tracking never keeps one alive.
_live: weakref.WeakSet[_Drainable] = weakref.WeakSet()
_live_lock = threading.Lock()


def _track(obj: _Drainable) -> None:
    with _live_lock:
        _live.add(obj)


def _untrack(obj: _Drainable) -> None:
    with _live_lock:
        _live.discard(obj)


def _live_drainables() -> list[_Drainable]:
    with _live_lock:
        return list(_live)


def _drain(emit: Callable[[str], object]) -> None:
    """Wait until a process's telemetry so far has reached the sidecar.

    A process sends its records over one ordered stream, but records still
    in flight when the process is stopped are lost. So before stopping one,
    *emit* asks it to log a marker with a fresh token (e.g. through an actor
    endpoint calling :func:`_emit_barrier`), and this returns once the marker
    is queryable: everything the process recorded before it is too. See
    :func:`_drain_all`.
    """

    def requested(token: str) -> bool:
        emit(token)
        return True

    _drain_all([requested])


def _drain_all(emits: Sequence[Callable[[str], bool]]) -> None:
    """Drain several processes at once; see :func:`_drain`.

    Each of *emits* asks one process to log a marker with its own token,
    returning ``False`` if there was nothing to ask. With more than one, they
    run concurrently on a thread pool, which also keeps blocking actor calls
    off a running event loop. The sidecar can only be queried, so arrival is
    checked by querying until every marker shows up, giving up with a warning
    after :data:`_BARRIER_TIMEOUT_SECS` so teardown never hangs. A failed
    emit is logged and skipped. A no-op while telemetry is off.
    """
    client = _query_client
    if client is None or not emits:
        return

    def request(emit: Callable[[str], bool]) -> str | None:
        token = uuid.uuid4().hex
        try:
            return token if emit(token) else None
        except Exception:
            logger.warning("Telemetry barrier failed; spans may be lost", exc_info=True)
            return None

    if len(emits) == 1:
        tokens = [request(emits[0])]
    else:
        with ThreadPoolExecutor(
            min(len(emits), 32), thread_name_prefix="agentbox-barrier"
        ) as pool:
            tokens = list(pool.map(request, emits))
    pending = {token for token in tokens if token is not None}
    try:
        deadline = time.monotonic() + _BARRIER_TIMEOUT_SECS
        backoff = 0.005
        while pending:
            pending -= _barriers_arrived(client, pending)
            if not pending:
                return
            if time.monotonic() >= deadline:
                logger.warning(
                    "Telemetry barriers %s did not arrive; spans may be lost",
                    ", ".join(sorted(pending)),
                )
                return
            # Spaces out the queries; correctness doesn't depend on it.
            time.sleep(backoff)
            backoff = min(backoff * 2, 0.1)
    except Exception:
        logger.warning("Telemetry barrier failed; spans may be lost", exc_info=True)


async def _adrain(emit: Callable[[str], Awaitable[object]]) -> None:
    """Async-native counterpart of :func:`_drain`."""
    client = _query_client
    if client is None:
        return
    token = uuid.uuid4().hex
    try:
        await emit(token)
        deadline = time.monotonic() + _BARRIER_TIMEOUT_SECS
        backoff = 0.005
        while not await asyncio.to_thread(_barriers_arrived, client, [token]):
            if time.monotonic() >= deadline:
                logger.warning(
                    "Telemetry barriers %s did not arrive; spans may be lost", token
                )
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 0.1)
    except Exception:
        logger.warning("Telemetry barrier failed; spans may be lost", exc_info=True)


class Span:
    """An OpenTelemetry-style span recorded through Monarch's ``span()``.

    :func:`span` and ``get_tracer().start_as_current_span()`` give you one;
    call :meth:`set_attribute` and :meth:`add_event` on it while it is open.

    Monarch's OTEL tracer (``get_monarch_tracer()``) drops spans, and its
    recording ``span(name)`` cannot hold attributes. This records the span
    itself (timing) in the ``spans`` table as ``<name>#<id>``, with a random
    id unique to this span. Its events, then one closing line starting with
    the same ``<name>#<id>`` and holding ``thread=<Python thread name>``,
    ``task=<asyncio task name>`` when it runs in a task, and its attributes,
    are written as INFO log lines, which land in the ``events`` table. The
    tables don't link the two otherwise, so readers join them on that name.
    Concurrent tasks interleave spans on one thread; the task tells them
    apart. Monarch drops records below INFO; these don't reach the console
    unless the application enables INFO logging.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        # Joins the span's row to its closing line; see read_spans().
        self._recorded_name = f"{name}{_ID_SEP}{_new_span_id()}"
        self._attrs: dict[str, object] = {}
        self._events: list[tuple[str, dict[str, object]]] = []
        self._span: Any = None

    def __enter__(self) -> Span:
        from monarch._src.actor.telemetry import span as monarch_span

        self._span = monarch_span(self._recorded_name)
        self._span.__enter__()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if exc is not None:
                self._attrs["error"] = type(exc).__name__
            # Log while the span is still current so the records nest in it.
            self._flush()
        finally:
            self._span.__exit__(exc_type, exc, tb)

    def set_attribute(self, key: str, value: object) -> None:
        self._attrs[key] = value

    def add_event(self, name: str, attributes: dict[str, object] | None = None) -> None:
        self._events.append((name, attributes or {}))

    def _flush(self) -> None:
        try:
            from monarch._src.actor.telemetry import log_with_tracing

            for name, attrs in self._events:
                log_with_tracing(logging.INFO, _format(f"{self._name}:{name}", attrs))
            log_with_tracing(
                logging.INFO, _format(self._recorded_name, self._closing_attrs())
            )
        except Exception:
            logger.debug("Recording attributes of %s failed", self._name, exc_info=True)

    def _closing_attrs(self) -> dict[str, object]:
        attrs: dict[str, object] = {"thread": threading.current_thread().name}
        try:
            task = asyncio.current_task()
        except RuntimeError:  # no running event loop
            task = None
        if task is not None:
            attrs["task"] = task.get_name()
        attrs.update(self._attrs)
        return attrs


# Separates a span's name from its id in the spans table and closing line.
_ID_SEP = "#"


def _new_span_id() -> str:
    """A random id; spans from every process share the events table."""
    return uuid.uuid4().hex[:16]


def _format(prefix: str, attrs: dict[str, object]) -> str:
    return " ".join([prefix, *(f"{k}={v}" for k, v in attrs.items())])


class _Tracer:
    """Exposes ``start_as_current_span`` like an OpenTelemetry tracer."""

    def start_as_current_span(self, name: str, *args: object, **kwargs: object) -> Span:
        return Span(name)


def get_tracer(name: str = "agentbox") -> _Tracer:
    """Return a tracer for application spans.

    Use like an OpenTelemetry tracer::

        with get_tracer().start_as_current_span("myapp.step") as s:
            s.set_attribute("myapp.size", 1024)
            do_work()

    See the module docstring for how to query the results.
    """
    return _Tracer()


@contextmanager
def span(name: str, **attributes: object) -> Iterator[Span]:
    """Record a span named *name* with *attributes*; yields the span."""
    with get_tracer().start_as_current_span(name) as s:
        for key, value in attributes.items():
            s.set_attribute(key, value)
        yield s


def traced(
    name: str, attributes: Callable[..., dict[str, object]] | None = None
) -> Callable[[_F], _F]:
    """Decorate a function or coroutine function to run inside a span.

    *attributes*, if given, is called with the function's arguments and
    returns the span's attributes.
    """

    def decorate(fn: _F) -> _F:
        def attrs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, object]:
            return attributes(*args, **kwargs) if attributes is not None else {}

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with span(name, **attrs(args, kwargs)):
                    return await fn(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(name, **attrs(args, kwargs)):
                return fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def get_meter(name: str = "agentbox") -> Meter:
    """Return a Monarch OpenTelemetry meter for creating metric instruments."""
    return Meter(name)


# Created on first use in each process: the client and each worker have their
# own instruments.
_command_instruments: tuple[Any, Any] | None = None
_active_counter: Any = None


def record_command_metrics(
    duration_secs: float,
    *,
    return_code: int | None,
    mode: str,
    timed_out: bool = False,
) -> None:
    """Count one finished command and record its duration.

    Emits ``agentbox.command.count`` and ``agentbox.command.duration_ms``,
    tagged with ``mode`` (``"subprocess"`` or ``"streaming"``), ``status``
    (``ok``, ``error``, or ``timeout``), and ``return_code``. OTLP only.
    Errors are logged at debug level and never raised.
    """
    global _command_instruments
    status = "timeout" if timed_out else ("ok" if return_code == 0 else "error")
    attributes: dict[str, object] = {"mode": mode, "status": status}
    if return_code is not None:
        attributes["return_code"] = int(return_code)
    try:
        if _command_instruments is None:
            meter = get_meter("agentbox.command")
            _command_instruments = (
                meter.create_counter("agentbox.command.count"),
                meter.create_histogram("agentbox.command.duration_ms", unit="ms"),
            )
        count, duration = _command_instruments
        count.add(1, attributes=attributes)
        duration.record(duration_secs * 1000.0, attributes=attributes)
    except Exception:
        logger.debug("Recording command metrics failed", exc_info=True)


def record_active(resource: str, delta: int) -> None:
    """Change the live count of *resource* (``"machine"`` or ``"container"``).

    Backed by the ``agentbox.resources.active`` UpDownCounter, which Prometheus
    shows as a gauge. OTLP only. Errors are logged at debug level and never
    raised.
    """
    global _active_counter
    try:
        if _active_counter is None:
            _active_counter = get_meter("agentbox.resources").create_up_down_counter(
                "agentbox.resources.active"
            )
        _active_counter.add(delta, attributes={"resource": resource})
    except Exception:
        logger.debug("Recording active %s count failed", resource, exc_info=True)


@dataclass(frozen=True)
class SpanRecord:
    """A finished span read back from Monarch's telemetry tables.

    ``process`` is Monarch's name for the recording process; ``thread`` and
    ``task`` (the asyncio task, if any) come from the line each span logs as
    it closes, as do ``attributes``. Times are microseconds since the epoch.
    """

    name: str
    process: str
    start_us: int
    end_us: int
    thread: str
    task: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)

    @property
    def duration_us(self) -> int:
        return self.end_us - self.start_us


# The closing line: "<name>#<id> thread=<thread> [task=<task>] key=value ...".
# Log filters may rewrite the message before Monarch forwards it: with any
# handler configured (e.g. logging.basicConfig()), Monarch's own filter
# prefixes "[actor=<root>] ", once per handler. So search, don't anchor.
_CLOSING_LINE = re.compile(r"(?:^|\s)(\S+#\w+) (thread=.*)")
_ATTRIBUTE = re.compile(r"(\w+)=(.*?)(?= \w+=|$)")


def _quote(text: str) -> str:
    return text.replace("'", "''")


def read_spans(
    client: QueryEngineClient,
    *,
    since_us: int | None = None,
    prefixes: Sequence[str] | None = None,
) -> list[SpanRecord]:
    """Read finished spans recorded through this module, oldest first.

    Args:
        client: The query client from :func:`enable_telemetry`.
        since_us: Only spans that started at or after this time, in
            microseconds since the epoch.
        prefixes: Only spans whose names start with one of these.

    Only spans recorded with :func:`span`, :func:`traced`, or
    :func:`get_tracer` are returned: Monarch's own spans log no closing line.
    Spans still open, and those whose closing line hasn't arrived yet, are
    left out; rows arrive within about a second.
    """
    since = f" AND timestamp_us >= {int(since_us)}" if since_us is not None else ""
    names = ""
    if prefixes:
        names = (
            " AND ("
            + " OR ".join(
                f'fields_json LIKE \'%"name":"{_quote(p)}%\'' for p in prefixes
            )
            + ")"
        )
    span_rows = client.query(
        "SELECT id, process_id, timestamp_us, fields_json FROM spans "
        f"WHERE name = 'python_user_span'{since}{names}"
    )["rows"]
    # Span ids are only unique within a process, and a process reuses an id
    # once its span closes, so a span ends at the first close of its
    # (process, id) after it started.
    closes: dict[tuple[str, int], list[int]] = {}
    for row in client.query(
        "SELECT id, process_id, timestamp_us FROM span_events "
        f"WHERE event_type = 'close'{since}"
    )["rows"]:
        closes.setdefault((row["process_id"], row["id"]), []).append(
            row["timestamp_us"]
        )
    # A span and its closing line share a "<name>#<id>" unique to the span.
    lines: dict[str, dict[str, str]] = {}
    for row in client.query(
        "SELECT fields_json FROM events "
        f"WHERE fields_json LIKE '%{_ID_SEP}% thread=%'{since}"
    )["rows"]:
        message = json.loads(row["fields_json"]).get("message", "")
        match = _CLOSING_LINE.search(message)
        if match is not None:
            lines[match[1]] = dict(_ATTRIBUTE.findall(match[2]))

    records = []
    for row in span_rows:
        recorded_name = json.loads(row["fields_json"]).get("name", "")
        attrs = dict(lines.get(recorded_name, {}))
        start = row["timestamp_us"]
        ends = [t for t in closes.get((row["process_id"], row["id"]), []) if t >= start]
        if not attrs or not ends:
            continue  # Monarch's own span, still open, or its line is in flight.
        thread = attrs.pop("thread")
        task = attrs.pop("task", None)
        name = recorded_name.rpartition(_ID_SEP)[0]
        records.append(
            SpanRecord(name, row["process_id"], start, min(ends), thread, task, attrs)
        )
    return sorted(records, key=lambda r: (r.start_us, -r.end_us))


@dataclass(frozen=True)
class SpanStats:
    """Totals for every span with one name; see :func:`key_averages`."""

    name: str
    count: int
    total_us: int
    max_us: int

    @property
    def mean_us(self) -> float:
        return self.total_us / self.count


class KeyAverages(list[SpanStats]):
    """Per-name span totals, with :meth:`table` for printing."""

    _SORT_KEYS: dict[str, Callable[[SpanStats], Any]] = {
        "total": lambda s: -s.total_us,
        "count": lambda s: -s.count,
        "mean": lambda s: -s.mean_us,
        "max": lambda s: -s.max_us,
        "name": lambda s: s.name,
    }

    def table(self, sort_by: str = "total", row_limit: int | None = None) -> str:
        """Format as a text table sorted by ``total``, ``count``, ``mean``,
        ``max``, or ``name``, keeping the first *row_limit* rows."""
        if sort_by not in self._SORT_KEYS:
            raise ValueError(f"sort_by must be one of {sorted(self._SORT_KEYS)}")
        rows = sorted(self, key=self._SORT_KEYS[sort_by])[:row_limit]
        width = max([len("span"), *(len(s.name) for s in rows)])
        lines = [
            f"{'span':<{width}} {'count':>6} {'total ms':>10} {'mean ms':>10} {'max ms':>10}"
        ]
        lines += [
            f"{s.name:<{width}} {s.count:>6} {s.total_us / 1000:>10.1f} "
            f"{s.mean_us / 1000:>10.1f} {s.max_us / 1000:>10.1f}"
            for s in rows
        ]
        return "\n".join(lines)


def key_averages(spans: Iterable[SpanRecord]) -> KeyAverages:
    """Count spans and total their durations by name."""
    by_name: dict[str, list[int]] = {}
    for s in spans:
        by_name.setdefault(s.name, []).append(s.duration_us)
    return KeyAverages(
        SpanStats(name, len(d), sum(d), max(d)) for name, d in by_name.items()
    )


def _process_label(process: str) -> str:
    """A readable name for one of Monarch's process ids."""
    if "agentbox_coordinator" in process:
        return "resource manager"
    if process.startswith("unnamed@"):
        return "client"
    _, sep, location = process.partition(" @ ")
    return f"worker {location}" if sep else process


def _assign_tracks(spans: Sequence[SpanRecord]) -> list[tuple[str, str]]:
    """Return each span's ``(process, track name)``, in order.

    Spans on one track must nest. A thread runs one thing at a time, and so
    does each asyncio task, but concurrent tasks interleave on their thread.
    So each task gets a lane on its thread, shared only with tasks it doesn't
    overlap; spans outside any task stay on the thread's own track.
    """
    groups: dict[tuple[str, str, str | None], list[int]] = {}
    for i, s in enumerate(spans):
        groups.setdefault((s.process, s.thread, s.task), []).append(i)
    lanes: dict[tuple[str, str], list[tuple[int, list[str]]]] = {}
    lane_of: dict[tuple[str, str, str | None], int] = {}

    def bounds(key: tuple[str, str, str | None]) -> tuple[int, int]:
        members = [spans[i] for i in groups[key]]
        return min(s.start_us for s in members), max(s.end_us for s in members)

    for key in sorted(groups, key=bounds):
        process, thread, task = key
        if task is None:
            continue
        start, end = bounds(key)
        thread_lanes = lanes.setdefault((process, thread), [])
        lane = next(
            (n for n, (last_end, _) in enumerate(thread_lanes) if last_end <= start),
            len(thread_lanes),
        )
        if lane == len(thread_lanes):
            thread_lanes.append((end, [task]))
        else:
            thread_lanes[lane] = (end, [*thread_lanes[lane][1], task])
        lane_of[key] = lane

    tracks: list[tuple[str, str]] = [("", "")] * len(spans)
    for key, members in groups.items():
        process, thread, task = key
        name = thread
        if task is not None:
            lane = lane_of[key]
            tasks = lanes[(process, thread)][lane][1]
            name = f"{thread} / {tasks[0] if len(tasks) == 1 else f'tasks {lane}'}"
        for i in members:
            tracks[i] = (process, name)
    return tracks


def chrome_trace(
    spans: Sequence[SpanRecord], metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Convert *spans* to the Chrome trace event format, as a JSON-ready dict.

    Each process is a track group and each thread a track. Concurrent asyncio
    tasks get their own tracks under their thread, named like
    ``MainThread / job_0``, because spans on one track must nest. Attributes
    and the task appear in each span's details. *metadata* goes in the
    trace's ``otherData``.
    """
    tracks = _assign_tracks(spans)
    processes = sorted(
        {s.process for s in spans},
        key=lambda p: (_process_label(p) != "client", _process_label(p)),
    )
    pids = {process: n + 1 for n, process in enumerate(processes)}
    events: list[dict[str, Any]] = []
    for process, pid in pids.items():
        events.append(
            {
                "ph": "M",
                "name": "process_name",
                "pid": pid,
                "args": {"name": _process_label(process)},
            }
        )
        events.append(
            {
                "ph": "M",
                "name": "process_sort_index",
                "pid": pid,
                "args": {"sort_index": pid},
            }
        )

    # Assign synthetic thread IDs by name, not by which concurrent job started
    # tracing first. Perfetto uses these IDs to order sibling thread tracks.
    def track_key(track: tuple[str, str]) -> tuple[int, bool, list[str | int], str]:
        process, name = track
        return (
            pids[process],
            name != "MainThread",
            [
                int(part) if i % 2 else part
                for i, part in enumerate(re.split(r"([0-9]+)", name))
            ],
            name,
        )

    tids = {track: n for n, track in enumerate(sorted(set(tracks), key=track_key), 1)}
    for (process, name), tid in tids.items():
        events.append(
            {
                "ph": "M",
                "name": "thread_name",
                "pid": pids[process],
                "tid": tid,
                "args": {"name": name},
            }
        )
    for s, track in zip(spans, tracks, strict=True):
        args = dict(s.attributes)
        if s.task is not None:
            args["task"] = s.task
        events.append(
            {
                "ph": "X",
                "name": s.name,
                "cat": s.name.split(".")[0],
                "ts": s.start_us,
                "dur": s.duration_us,
                "pid": pids[s.process],
                "tid": tids[track],
                "args": args,
            }
        )
    trace: dict[str, Any] = {"traceEvents": events, "displayTimeUnit": "ms"}
    if metadata:
        trace["otherData"] = dict(metadata)
    return trace


def export_chrome_trace(
    spans: Sequence[SpanRecord],
    path: str | os.PathLike[str],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write *spans* to *path* as a Chrome trace (see :func:`chrome_trace`).

    Open it in Perfetto (https://ui.perfetto.dev, "Open trace file") or
    ``chrome://tracing``.
    """
    with open(path, "w") as f:
        json.dump(chrome_trace(spans, metadata), f)


class profile:
    """Collect the spans AgentBox records inside a ``with`` block.

    Modeled on ``torch.autograd.profiler.profile``::

        from agentbox.telemetry import profile

        with profile() as prof:
            with AgentBoxManager.create_local(num_workers=2) as manager:
                ...
        print(prof.key_averages().table(sort_by="total", row_limit=10))
        prof.export_chrome_trace("trace.json")

    Entering turns on telemetry (see :func:`enable_telemetry`), and only
    processes started while it's on report. So either create the manager
    inside the block, or call :func:`enable_telemetry` before creating a
    long-lived one and profile just the part you care about::

        enable_telemetry()
        manager = AgentBoxManager.create_local(num_workers=2)
        with profile() as prof:
            ...

    On exit, every process that reports first logs a marker, and the spans
    are read once all the markers have arrived, so nothing recorded inside
    the block is still in flight: this process, each live manager's
    resource manager and each live machine's worker. (Releasing a machine
    and shutting down a manager do the same before stopping a process.)
    Exiting keeps the spans that started inside the block in :attr:`spans`,
    even when the block raises. Telemetry stays on afterwards, so later
    blocks reuse it; see :func:`enable_telemetry`.
    """

    def __init__(self, *, retention_secs: int = 600) -> None:
        self._retention_secs = retention_secs
        self._client: QueryEngineClient | None = None
        self._start_us = 0
        self._spans: list[SpanRecord] | None = None

    def __enter__(self) -> profile:
        self._client = enable_telemetry(retention_secs=self._retention_secs)
        self._start_us = time.time_ns() // 1000
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        assert self._client is not None
        try:
            self._spans = self._collect(self._client)
        except Exception:
            if exc is None:
                raise
            # Don't hide the block's own error behind a collection failure.
            logger.warning("Collecting spans failed", exc_info=True)
            self._spans = []

    def _collect(self, client: QueryEngineClient) -> list[SpanRecord]:
        def own(token: str) -> bool:
            _emit_barrier(token)
            return True

        drainables = _live_drainables()
        _drain_all([own, *(d._telemetry_barrier for d in drainables)])
        return read_spans(client, since_us=self._start_us)

    @property
    def spans(self) -> list[SpanRecord]:
        """The finished spans that started inside the block, oldest first."""
        if self._spans is None:
            raise RuntimeError("spans are collected when the profile block exits")
        return self._spans

    def key_averages(self) -> KeyAverages:
        """Totals per span name; print them with ``.table()``."""
        return key_averages(self.spans)

    def export_chrome_trace(
        self, path: str | os.PathLike[str], metadata: Mapping[str, Any] | None = None
    ) -> None:
        """Write the spans as a Chrome trace for Perfetto or chrome://tracing."""
        export_chrome_trace(self.spans, path, metadata)
