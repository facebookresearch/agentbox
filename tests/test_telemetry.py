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

from __future__ import annotations

import asyncio
import gc
import itertools
import json
import os
import threading
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Iterator
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from agentbox import (
    CalledProcessError,
    CompletedProcess,
    ExecutionTarget,
    telemetry,
    TimeoutExpired,
)
from agentbox.telemetry import (
    chrome_trace,
    configure_otel,
    disable_telemetry,
    export_chrome_trace,
    key_averages,
    OtelConfig,
    profile,
    read_spans,
    record_active,
    record_command_metrics,
    span,
    SpanRecord,
    SpanStats,
    traced,
)


class _Recorder:
    """Stands in for Monarch's ``span`` and ``log_with_tracing``.

    Records what reaches Monarch, in order, and can replay it as the rows a
    sidecar would hold (see :meth:`client`).
    """

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def span(self, name: str) -> Any:
        recorder = self

        class _MonarchSpan:
            def __enter__(self) -> None:
                recorder.events.append(("enter", name))

            def __exit__(self, *exc: object) -> None:
                recorder.events.append(("exit", name))

        return _MonarchSpan()

    def log(self, level: int, message: str) -> None:
        self.events.append(("log", message))

    def client(self, process: str = "unnamed@x:1") -> _FakeQueryClient:
        """The sidecar's rows for these events, timestamped by position.

        Like Monarch, a span id is reused once its span closes.
        """
        spans, closes, lines = [], [], []
        free: list[int] = []
        open_ids: dict[str, int] = {}
        next_id = itertools.count()
        for t, (kind, text) in enumerate(self.events):
            if kind == "enter":
                span_id = free.pop() if free else next(next_id)
                open_ids[text] = span_id
                spans.append(_row(span_id, process, t, text))
            elif kind == "exit":
                span_id = open_ids.pop(text)
                closes.append(_close(span_id, process, t))
                free.append(span_id)
            else:
                lines.append((t, text))
        return _FakeQueryClient(spans, closes, lines)


@pytest.fixture
def recorder(monkeypatch) -> Iterator[_Recorder]:
    rec = _Recorder()
    ids = itertools.count()
    monkeypatch.setattr(telemetry, "_new_span_id", lambda: f"s{next(ids)}")
    with (
        patch("monarch._src.actor.telemetry.span", rec.span),
        patch("monarch._src.actor.telemetry.log_with_tracing", rec.log),
    ):
        yield rec


class TestSpans:
    def test_attributes_are_logged_last_inside_the_span(self, recorder):
        with span("agentbox.op", size=3) as s:
            s.set_attribute("extra", "x")
            s.add_event("retry", {"attempt": 1})
        assert recorder.events == [
            ("enter", "agentbox.op#s0"),
            ("log", "agentbox.op:retry attempt=1"),
            ("log", "agentbox.op#s0 thread=MainThread size=3 extra=x"),
            ("exit", "agentbox.op#s0"),
        ]

    def test_every_span_logs_its_thread(self, recorder):
        def work() -> None:
            with span("agentbox.op"):
                pass

        thread = threading.Thread(target=work, name="worker-1")
        thread.start()
        thread.join()
        assert ("log", "agentbox.op#s0 thread=worker-1") in recorder.events

    def test_error_is_recorded_and_propagated(self, recorder):
        with pytest.raises(KeyError):
            with span("agentbox.op"):
                raise KeyError("missing")
        assert (
            "log",
            "agentbox.op#s0 thread=MainThread error=KeyError",
        ) in recorder.events
        assert recorder.events[-1] == ("exit", "agentbox.op#s0")

    def test_failed_attribute_logging_still_closes_the_span(self, recorder):
        with patch(
            "monarch._src.actor.telemetry.log_with_tracing",
            side_effect=RuntimeError("sink down"),
        ):
            with span("agentbox.op", size=1):
                pass
        assert recorder.events[-1] == ("exit", "agentbox.op#s0")

    def test_traced_sync_function(self, recorder):
        @traced("agentbox.double", lambda x, *, scale=2: {"x": x})
        def double(x: int, *, scale: int = 2) -> int:
            return x * scale

        assert double(4) == 8
        assert double.__name__ == "double"
        assert recorder.events == [
            ("enter", "agentbox.double#s0"),
            ("log", "agentbox.double#s0 thread=MainThread x=4"),
            ("exit", "agentbox.double#s0"),
        ]

    async def test_traced_coroutine_function(self, recorder):
        @traced("agentbox.adouble")
        async def adouble(x: int) -> int:
            return x * 2

        assert await adouble(5) == 10
        task = asyncio.current_task()
        assert task is not None
        assert recorder.events == [
            ("enter", "agentbox.adouble#s0"),
            ("log", f"agentbox.adouble#s0 thread=MainThread task={task.get_name()}"),
            ("exit", "agentbox.adouble#s0"),
        ]

    async def test_concurrent_tasks_are_told_apart(self, recorder):
        job_0_open = asyncio.Event()
        job_1_done = asyncio.Event()

        async def job_0() -> None:
            with span("agentbox.job"):
                job_0_open.set()
                await job_1_done.wait()

        async def job_1() -> None:
            await job_0_open.wait()
            with span("agentbox.job"):
                pass
            job_1_done.set()

        # job_0 opens first and closes last, so the spans interleave.
        await asyncio.gather(
            asyncio.create_task(job_0(), name="job_0"),
            asyncio.create_task(job_1(), name="job_1"),
        )
        logs = [event for kind, event in recorder.events if kind == "log"]
        assert logs == [
            "agentbox.job#s1 thread=MainThread task=job_1",
            "agentbox.job#s0 thread=MainThread task=job_0",
        ]

    def test_tracer_exposes_start_as_current_span(self, recorder):
        with telemetry.get_tracer().start_as_current_span("agentbox.op") as s:
            s.set_attribute("k", "v")
        assert ("log", "agentbox.op#s0 thread=MainThread k=v") in recorder.events


class TestOtelConfig:
    def test_as_env_includes_only_set_fields(self):
        env = OtelConfig(endpoint="http://collector:4318").as_env()
        assert env == {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318",
            "OTEL_SERVICE_NAME": "agentbox",
            "ENABLE_OTEL_METRICS": "true",
            "USE_UNIFIED_LAYER": "true",
        }

    def test_configure_otel_sets_environment(self):
        # Restore the whole environment afterwards: processes spawned later in
        # this run would inherit the settings and export to a bad endpoint.
        with patch.dict(os.environ):
            configure_otel(OtelConfig(endpoint="http://c:4318", export_interval="5s"))
            assert os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://c:4318"
            assert os.environ["OTEL_METRIC_EXPORT_INTERVAL"] == "5s"
        assert os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") != "http://c:4318"


class TestApplyId:
    def test_default_is_per_user_and_process(self, monkeypatch):
        monkeypatch.delenv("AGENTBOX_TELEMETRY_APPLY_ID", raising=False)
        monkeypatch.setattr("getpass.getuser", lambda: "a b/c")
        assert telemetry._apply_id() == f"agentbox-a_b_c-{os.getpid()}"

    def test_override(self, monkeypatch):
        monkeypatch.setenv("AGENTBOX_TELEMETRY_APPLY_ID", "shared")
        assert telemetry._apply_id() == "shared"


@pytest.fixture
def telemetry_off(monkeypatch) -> None:
    """Telemetry never turned on or off in this process, whatever ran before."""
    monkeypatch.setattr(telemetry, "_query_client", None)
    monkeypatch.setattr(telemetry, "_connection", None)
    monkeypatch.setattr(telemetry, "_disconnected", False)


@pytest.fixture
def fake_monarch(telemetry_off) -> Iterator[SimpleNamespace]:
    """Monarch's sidecar API, with no sidecar running yet."""
    fake = SimpleNamespace(sidecar=None)
    with (
        patch(
            "monarch._src.job.job_sidecar.find_job_sidecar",
            side_effect=lambda apply_id: fake.sidecar,
        ) as find,
        patch("monarch._src.job.telemetry_config.Telemetry") as cls,
        patch("monarch._src.job.telemetry_config.install_sidecar_socket_sink") as sink,
        patch("monarch._src.job._telemetry_query_client.QueryEngineClient") as client,
        patch.object(telemetry.atexit, "register") as at_exit,
    ):
        cls.return_value.ensure_open.return_value = {
            "socket_path": "/tmp/sock",
            "telemetry_url": "http://sidecar",
        }
        fake.find, fake.cls, fake.sink = find, cls, sink
        fake.client, fake.at_exit = client, at_exit
        yield fake


class TestEnableTelemetry:
    def test_starts_once_and_stops_the_sidecar_at_exit(self, fake_monarch):
        first = telemetry.enable_telemetry(retention_secs=5)
        assert telemetry.enable_telemetry() is first
        fake_monarch.cls.return_value.ensure_open.assert_called_once()
        fake_monarch.sink.assert_called_once_with("/tmp/sock")
        fake_monarch.at_exit.assert_called_once_with(
            telemetry._stop_sidecar, telemetry._apply_id()
        )

    def test_turning_back_on_reuses_the_connection(self, fake_monarch):
        first = telemetry.enable_telemetry()
        telemetry._query_client = None  # e.g. a test hiding it; restored after
        assert telemetry.enable_telemetry() is first
        fake_monarch.sink.assert_called_once()

    def test_leaves_a_shared_sidecar_it_did_not_start(self, fake_monarch):
        fake_monarch.sidecar = MagicMock()
        telemetry.enable_telemetry()
        fake_monarch.at_exit.assert_not_called()

    def test_cannot_turn_back_on_after_disable(self, fake_monarch):
        fake_monarch.sidecar = MagicMock()
        telemetry.enable_telemetry()
        assert disable_telemetry() is True
        fake_monarch.sidecar.shutdown.assert_called_once_with()
        with pytest.raises(RuntimeError, match="only once"):
            telemetry.enable_telemetry()

    def test_sidecar_startup_failure(self, fake_monarch):
        fake_monarch.cls.return_value.ensure_open.side_effect = EOFError
        with pytest.raises(RuntimeError, match="exited during startup"):
            telemetry.enable_telemetry()
        assert telemetry._query_client is None


class TestDisableTelemetry:
    @pytest.fixture(autouse=True)
    def _off(self, telemetry_off) -> None:
        pass

    @contextmanager
    def _sidecar(self, sidecar: Any) -> Iterator[MagicMock]:
        with patch(
            "monarch._src.job.job_sidecar.find_job_sidecar", return_value=sidecar
        ) as find:
            yield find

    def test_stops_running_sidecar(self):
        sidecar = MagicMock()
        with self._sidecar(sidecar) as find:
            assert disable_telemetry("job") is True
        find.assert_called_once_with("job")
        sidecar.shutdown.assert_called_once_with()

    def test_no_sidecar(self):
        with self._sidecar(None):
            assert disable_telemetry("job") is False

    def test_shutdown_failure_is_logged_not_raised(self):
        sidecar = MagicMock()
        sidecar.shutdown.side_effect = RuntimeError("boom")
        with self._sidecar(sidecar):
            assert disable_telemetry("job") is False

    def test_stopping_a_sidecar_this_process_never_used_allows_enabling(self):
        with self._sidecar(MagicMock()):
            disable_telemetry("stale")
        assert telemetry._disconnected is False


class TestMetrics:
    @pytest.fixture
    def meter(self, monkeypatch) -> MagicMock:
        meter = MagicMock()
        monkeypatch.setattr(telemetry, "get_meter", lambda name="agentbox": meter)
        monkeypatch.setattr(telemetry, "_command_instruments", None)
        monkeypatch.setattr(telemetry, "_active_counter", None)
        return meter

    @pytest.mark.parametrize(
        ("return_code", "timed_out", "status"),
        [(0, False, "ok"), (2, False, "error"), (None, True, "timeout")],
    )
    def test_command_status(self, meter, return_code, timed_out, status):
        record_command_metrics(
            0.25, return_code=return_code, mode="subprocess", timed_out=timed_out
        )
        expected = {"mode": "subprocess", "status": status}
        if return_code is not None:
            expected["return_code"] = return_code
        meter.create_counter.return_value.add.assert_called_once_with(
            1, attributes=expected
        )
        meter.create_histogram.return_value.record.assert_called_once_with(
            250.0, attributes=expected
        )

    def test_instruments_are_created_once(self, meter):
        record_command_metrics(0.1, return_code=0, mode="streaming")
        record_command_metrics(0.1, return_code=0, mode="streaming")
        assert meter.create_counter.call_count == 1

    def test_record_active(self, meter):
        record_active("container", 1)
        meter.create_up_down_counter.return_value.add.assert_called_once_with(
            1, attributes={"resource": "container"}
        )

    def test_metric_errors_are_swallowed(self, meter):
        meter.create_counter.side_effect = RuntimeError("no exporter")
        meter.create_up_down_counter.side_effect = RuntimeError("no exporter")
        record_command_metrics(0.1, return_code=0, mode="subprocess")
        record_active("machine", -1)


class _FakeTarget(ExecutionTarget):
    _telemetry_name = "fake"
    _proc_mesh_for_exec = None  # type: ignore[assignment]

    def _exec_task_pool(self) -> Any:
        return None

    def _host_argv(
        self, argv: list[str], env: dict[str, str] | None, cwd: str | None
    ) -> tuple[list[str], str | None]:
        return argv, cwd

    def upload(self, local_path: str, remote_path: str) -> None:
        raise NotImplementedError

    def download(self, remote_path: str, local_path: str) -> None:
        raise NotImplementedError

    async def aupload(self, local_path: str, remote_path: str) -> None:
        raise NotImplementedError

    async def adownload(self, remote_path: str, local_path: str) -> None:
        raise NotImplementedError


class TestRunSpans:
    def test_run_records_program_and_returncode(self, recorder):
        result = CompletedProcess(args=["ls"], returncode=3, stdout="", stderr="")
        with patch("agentbox.remote.subprocess._run", return_value=result):
            _FakeTarget().run(["/usr/bin/ls", "--secret-arg"])
        assert recorder.events == [
            ("enter", "agentbox.fake.run#s0"),
            ("log", "agentbox.fake.run#s0 thread=MainThread program=ls returncode=3"),
            ("exit", "agentbox.fake.run#s0"),
        ]

    def test_shell_strings_record_sh(self, recorder):
        result = CompletedProcess(args="x", returncode=0, stdout="", stderr="")
        with patch("agentbox.remote.subprocess._run", return_value=result):
            _FakeTarget().run("echo $TOKEN")
        assert (
            "log",
            "agentbox.fake.run#s0 thread=MainThread program=sh returncode=0",
        ) in recorder.events

    def test_check_failure_records_returncode(self, recorder):
        error = CalledProcessError(2, ["false"])
        with patch("agentbox.remote.subprocess._run", side_effect=error):
            with pytest.raises(CalledProcessError):
                _FakeTarget().run(["false"], check=True)
        assert (
            "log",
            "agentbox.fake.run#s0 thread=MainThread program=false returncode=2 error=CalledProcessError",
        ) in recorder.events

    def test_timeout_records_error(self, recorder):
        error = TimeoutExpired(["sleep"], 1.0)
        with patch("agentbox.remote.subprocess._run", side_effect=error):
            with pytest.raises(TimeoutExpired):
                _FakeTarget().run(["sleep", "9"], timeout=1.0)
        assert (
            "log",
            "agentbox.fake.run#s0 thread=MainThread program=sleep error=TimeoutExpired",
        ) in recorder.events

    async def test_arun_records_its_task(self, recorder):
        result = CompletedProcess(args=["ls"], returncode=0, stdout="", stderr="")
        with patch("agentbox.remote.subprocess._arun", AsyncMock(return_value=result)):
            await asyncio.create_task(_FakeTarget().arun(["ls"]), name="runner")
        assert (
            "log",
            "agentbox.fake.run#s0 thread=MainThread task=runner program=ls returncode=0",
        ) in recorder.events


class _FakeQueryClient:
    """Answers the three queries read_spans makes from canned rows."""

    def __init__(
        self,
        spans: list[dict[str, Any]],
        closes: list[dict[str, Any]],
        lines: list[tuple[int, str]],
    ) -> None:
        self.spans, self.closes, self.lines = spans, closes, lines
        self.queries: list[str] = []

    def query(self, sql: str) -> dict[str, Any]:
        self.queries.append(sql)
        if "FROM span_events" in sql:
            return {"rows": self.closes}
        if "FROM spans" in sql:
            return {"rows": self.spans}
        rows = [
            {"timestamp_us": t, "fields_json": json.dumps({"message": m})}
            for t, m in self.lines
        ]
        return {"rows": rows}


def _row(span_id: int, process: str, start: int, name: str) -> dict[str, Any]:
    return {
        "id": span_id,
        "process_id": process,
        "timestamp_us": start,
        "fields_json": json.dumps({"name": name}),
    }


def _close(span_id: int, process: str, at: int) -> dict[str, Any]:
    return {"id": span_id, "process_id": process, "timestamp_us": at}


class TestReadSpans:
    def test_round_trip(self, recorder):
        """What span() records, read_spans() reads back."""
        with span("demo.outer", job=1):
            with span("demo.inner") as inner:
                inner.set_attribute("note", "two words")
                inner.add_event("retry", {"attempt": 1})
            with pytest.raises(KeyError):
                with span("demo.inner"):
                    raise KeyError("x")
        assert read_spans(recorder.client()) == [  # type: ignore[arg-type]
            SpanRecord(
                "demo.outer", "unnamed@x:1", 0, 9, "MainThread", None, {"job": "1"}
            ),
            SpanRecord(
                "demo.inner",
                "unnamed@x:1",
                1,
                4,
                "MainThread",
                None,
                {"note": "two words"},
            ),
            SpanRecord(
                "demo.inner",
                "unnamed@x:1",
                5,
                7,
                "MainThread",
                None,
                {"error": "KeyError"},
            ),
        ]

    async def test_round_trip_keeps_concurrent_tasks_apart(self, recorder):
        job_0_open = asyncio.Event()
        job_1_done = asyncio.Event()

        async def job_0() -> None:
            with span("demo.job", n=0):
                job_0_open.set()
                await job_1_done.wait()

        async def job_1() -> None:
            await job_0_open.wait()
            with span("demo.job", n=1):
                pass
            job_1_done.set()

        await asyncio.gather(
            asyncio.create_task(job_0(), name="job_0"),
            asyncio.create_task(job_1(), name="job_1"),
        )
        spans = read_spans(recorder.client())  # type: ignore[arg-type]
        assert [(s.task, s.attributes, s.start_us, s.end_us) for s in spans] == [
            ("job_0", {"n": "0"}, 0, 5),
            ("job_1", {"n": "1"}, 1, 3),
        ]

    def test_same_name_spans_closing_together_keep_their_lines(self):
        """Thread X is preempted between logging its line and closing.

        Pairing by time would give X's span Y's line and vice versa.
        """
        client = _FakeQueryClient(
            spans=[
                _row(1, "p", 100, "agentbox.machine.run#x"),
                _row(2, "p", 100, "agentbox.machine.run#y"),
            ],
            closes=[_close(1, "p", 1000), _close(2, "p", 1001)],
            lines=[
                (990, "agentbox.machine.run#x thread=X"),
                (999, "agentbox.machine.run#y thread=Y"),
            ],
        )
        spans = read_spans(client)  # type: ignore[arg-type]
        assert sorted((s.end_us, s.thread) for s in spans) == [(1000, "X"), (1001, "Y")]

    def test_ids_repeat_across_processes_and_after_close(self):
        client = _FakeQueryClient(
            spans=[
                # The same span id in two processes, and reused in one of them.
                _row(7, "unnamed@x:1", 100, "agentbox.a#a1"),
                _row(7, "unnamed@x:1", 500, "agentbox.b#b1"),
                _row(7, "anon-0 @ local_0", 120, "agentbox.a#a2"),
            ],
            closes=[
                _close(7, "unnamed@x:1", 300),
                _close(7, "unnamed@x:1", 900),
                _close(7, "anon-0 @ local_0", 400),
            ],
            lines=[
                # Lines may arrive in any order and long before their close.
                (899, "agentbox.b#b1 thread=MainThread n=1"),
                (10, "agentbox.a#a2 thread=monarch-actor-driver"),
                (299, "agentbox.a#a1 thread=MainThread task=job_0 k=a b"),
            ],
        )
        assert read_spans(client) == [  # type: ignore[arg-type]
            SpanRecord(
                "agentbox.a",
                "unnamed@x:1",
                100,
                300,
                "MainThread",
                "job_0",
                {"k": "a b"},
            ),
            SpanRecord(
                "agentbox.a", "anon-0 @ local_0", 120, 400, "monarch-actor-driver"
            ),
            SpanRecord(
                "agentbox.b", "unnamed@x:1", 500, 900, "MainThread", None, {"n": "1"}
            ),
        ]

    def test_lines_prefixed_by_log_filters(self):
        """With a log handler configured, Monarch prefixes "[actor=...]"."""
        client = _FakeQueryClient(
            spans=[_row(1, "p", 0, "agentbox.a#a1")],
            closes=[_close(1, "p", 5)],
            lines=[(4, "[actor=<root>] [actor=x#1] agentbox.a#a1 thread=T k=v")],
        )
        assert read_spans(client) == [  # type: ignore[arg-type]
            SpanRecord("agentbox.a", "p", 0, 5, "T", None, {"k": "v"})
        ]

    def test_names_containing_the_separator(self):
        client = _FakeQueryClient(
            spans=[_row(1, "p", 0, "app.step#2#s0")],
            closes=[_close(1, "p", 5)],
            lines=[(4, "app.step#2#s0 thread=MainThread")],
        )
        assert [s.name for s in read_spans(client)] == ["app.step#2"]  # type: ignore[arg-type]

    def test_unfinished_and_foreign_spans_are_left_out(self):
        client = _FakeQueryClient(
            spans=[
                _row(1, "p", 100, "agentbox.open#o"),  # line logged, not closed
                _row(2, "p", 100, "agentbox.lost#l"),  # closed, line in flight
                _row(3, "p", 100, "setup"),  # Monarch's own endpoint span
            ],
            closes=[_close(2, "p", 200), _close(3, "p", 200)],
            lines=[
                (150, "agentbox.open#o thread=MainThread"),
                (150, "setup thread=MainThread"),
            ],
        )
        assert read_spans(client) == []  # type: ignore[arg-type]

    def test_since_and_prefixes_filter_in_sql(self):
        client = _FakeQueryClient([], [], [])
        read_spans(client, since_us=42, prefixes=["demo.", "it's"])  # type: ignore[arg-type]
        assert all("timestamp_us >= 42" in q for q in client.queries)
        assert 'LIKE \'%"name":"demo.%\'' in client.queries[0]
        assert "it''s" in client.queries[0]


def _record(name, start, end, thread="MainThread", task=None, process="unnamed@x:1"):
    return SpanRecord(name, process, start, end, thread, task)


class TestChromeTrace:
    def test_concurrent_tasks_get_their_own_tracks(self):
        spans = [
            _record("demo.session", 0, 100),
            _record("demo.job", 1, 90, task="job_0"),
            _record("demo.job", 2, 50, task="job_1"),
            _record("demo.step", 3, 10, task="job_1"),
            # Starts after job_1 ends, so it can share job_1's lane.
            _record("demo.job", 60, 80, task="job_2"),
        ]
        trace = chrome_trace(spans, metadata={"run": 1})
        names = {
            (e["pid"], e["tid"]): e["args"]["name"]
            for e in trace["traceEvents"]
            if e["name"] == "thread_name"
        }
        slices = [e for e in trace["traceEvents"] if e["ph"] == "X"]
        tracks = [names[(e["pid"], e["tid"])] for e in slices]
        assert tracks == [
            "MainThread",
            "MainThread / job_0",
            "MainThread / tasks 1",
            "MainThread / tasks 1",
            "MainThread / tasks 1",
        ]
        assert slices[1]["args"] == {"task": "job_0"}
        assert trace["otherData"] == {"run": 1}

    def test_processes_are_labeled_client_first(self):
        spans = [
            _record("a", 0, 1, process="anon-0 @ local_3"),
            _record("b", 0, 1, process="agentbox_coordinator_mgr1-0 @ host"),
            _record("c", 0, 1, process="unnamed@abc:12"),
        ]
        processes = [
            e["args"]["name"]
            for e in chrome_trace(spans)["traceEvents"]
            if e["name"] == "process_name"
        ]
        assert processes == ["client", "resource manager", "worker local_3"]

    def test_job_tracks_sort_by_number_not_start_time(self):
        spans = [
            _record("demo.session", 0, 10),
            _record("demo.job", 1, 10, thread="job_10"),
            _record("demo.job", 2, 10, thread="job_2"),
            _record("demo.job", 3, 10, thread="job_1"),
        ]
        events = chrome_trace(spans)["traceEvents"]
        assert [
            e["args"]["name"]
            for e in sorted(
                (e for e in events if e["name"] == "thread_name"),
                key=lambda e: e["tid"],
            )
        ] == ["MainThread", "job_1", "job_2", "job_10"]
        assert [e["ts"] for e in events if e["name"] == "demo.job"] == [1, 2, 3]

    def test_export_writes_json(self, tmp_path):
        path = tmp_path / "trace.json"
        export_chrome_trace([_record("a", 5, 9)], path)
        trace = json.loads(path.read_text())
        (event,) = [e for e in trace["traceEvents"] if e["ph"] == "X"]
        assert (event["name"], event["ts"], event["dur"]) == ("a", 5, 4)


class TestKeyAverages:
    def test_totals_by_name(self):
        stats = key_averages(
            [_record("a", 0, 1000), _record("a", 0, 3000), _record("b", 0, 5000)]
        )
        assert sorted(stats, key=lambda s: s.name) == [
            SpanStats("a", 2, 4000, 3000),
            SpanStats("b", 1, 5000, 5000),
        ]

    def test_table_sorts_and_limits(self):
        stats = key_averages(
            [_record("a", 0, 1000), _record("a", 0, 1000), _record("b", 0, 5000)]
        )
        rows = stats.table(sort_by="count", row_limit=1).splitlines()
        assert rows[0].split() == [
            "span",
            "count",
            "total",
            "ms",
            "mean",
            "ms",
            "max",
            "ms",
        ]
        assert rows[1].split() == ["a", "2", "2.0", "1.0", "1.0"]
        assert len(rows) == 2

    def test_table_rejects_unknown_sort(self):
        with pytest.raises(ValueError):
            key_averages([]).table(sort_by="speed")


@pytest.fixture
def clock(monkeypatch) -> SimpleNamespace:
    """A fake clock for the barrier waits: sleeping advances it instantly."""
    fake = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(secs: float) -> None:
        fake.sleeps.append(secs)
        fake.now += secs

    monkeypatch.setattr(
        telemetry,
        "time",
        SimpleNamespace(monotonic=lambda: fake.now, sleep=sleep, time_ns=lambda: 0),
    )
    monkeypatch.setattr(telemetry, "_query_client", object())
    return fake


class TestDrain:
    def test_noop_while_telemetry_is_off(self, monkeypatch):
        monkeypatch.setattr(telemetry, "_query_client", None)
        emit = MagicMock()
        telemetry._drain(emit)
        emit.assert_not_called()

    def test_waits_for_the_barrier_it_emitted(self, clock, monkeypatch):
        emitted: list[str] = []
        polled: list[set[str]] = []

        def barriers_arrived(client: object, tokens: set[str]) -> set[str]:
            polled.append(set(tokens))
            return set(tokens) if len(polled) == 3 else set()

        monkeypatch.setattr(telemetry, "_barriers_arrived", barriers_arrived)
        telemetry._drain(emitted.append)
        assert polled == [set(emitted)] * 3
        assert len(clock.sleeps) == 2

    def test_gives_up_after_the_deadline(self, clock, monkeypatch, caplog):
        monkeypatch.setattr(
            telemetry, "_barriers_arrived", lambda client, tokens: set()
        )
        telemetry._drain(lambda token: None)
        assert "did not arrive" in caplog.text
        assert clock.now >= telemetry._BARRIER_TIMEOUT_SECS
        assert max(clock.sleeps) == 0.1  # Backoff is capped.

    def test_emit_failure_is_logged_not_raised(self, clock, monkeypatch, caplog):
        polled = MagicMock(return_value=set())
        monkeypatch.setattr(telemetry, "_barriers_arrived", polled)

        def emit(token: str) -> None:
            raise RuntimeError("worker gone")

        telemetry._drain(emit)
        assert "barrier failed" in caplog.text
        polled.assert_not_called()

    def test_drain_all_waits_for_every_marker(self, clock, monkeypatch):
        emitted: list[str] = []
        lock = threading.Lock()

        def emit(token: str) -> bool:
            with lock:  # Emits run on a thread pool.
                emitted.append(token)
            return True

        # One more marker shows up per poll.
        arrived: list[str] = []
        polled: list[set[str]] = []

        def barriers_arrived(client: object, tokens: set[str]) -> set[str]:
            polled.append(set(tokens))
            arrived.append(sorted(set(emitted) - set(arrived))[0])
            return set(arrived) & set(tokens)

        monkeypatch.setattr(telemetry, "_barriers_arrived", barriers_arrived)
        telemetry._drain_all([emit, emit, emit])
        assert len(set(emitted)) == 3
        # Each poll asks only for the markers still missing.
        assert [len(p) for p in polled] == [3, 2, 1]

    def test_drain_all_skips_emits_with_nothing_to_drain(self, clock, monkeypatch):
        polled = MagicMock(return_value=set())
        monkeypatch.setattr(telemetry, "_barriers_arrived", polled)
        telemetry._drain_all([lambda token: False])
        polled.assert_not_called()

    def test_drain_all_still_waits_for_others_when_one_fails(
        self, clock, monkeypatch, caplog
    ):
        emitted: list[str] = []
        polled: list[set[str]] = []

        def ok(token: str) -> bool:
            emitted.append(token)
            return True

        def gone(token: str) -> bool:
            raise RuntimeError("worker gone")

        def barriers_arrived(client: object, tokens: set[str]) -> set[str]:
            polled.append(set(tokens))
            return set(tokens)

        monkeypatch.setattr(telemetry, "_barriers_arrived", barriers_arrived)
        telemetry._drain_all([gone, ok])
        assert polled == [set(emitted)]
        assert "barrier failed" in caplog.text

    def test_barriers_arrived_queries_all_tokens_at_once(self):
        queries: list[str] = []

        class Client:
            def query(self, sql: str) -> dict[str, Any]:
                queries.append(sql)
                message = json.dumps({"message": f"{telemetry._BARRIER} token=aaa"})
                return {"rows": [{"fields_json": message}]}

        assert telemetry._barriers_arrived(Client(), ["aaa", "bbb"]) == {"aaa"}  # type: ignore[arg-type]
        (sql,) = queries
        assert "token=aaa" in sql and "token=bbb" in sql

    async def test_async_drain_waits_for_the_barrier(self, clock, monkeypatch):
        emitted: list[str] = []
        polled: list[list[str]] = []

        def barriers_arrived(client: object, tokens: list[str]) -> set[str]:
            polled.append(list(tokens))
            return set(tokens) if len(polled) == 3 else set()

        async def no_sleep(secs: float) -> None:
            clock.sleeps.append(secs)

        monkeypatch.setattr(telemetry, "_barriers_arrived", barriers_arrived)
        monkeypatch.setattr(telemetry.asyncio, "sleep", no_sleep)

        async def emit(token: str) -> None:
            emitted.append(token)

        await telemetry._adrain(emit)
        assert polled == [emitted] * 3
        assert len(clock.sleeps) == 2


class TestTeardownDrains:
    """Each teardown waits for the process's marker to arrive, then stops it."""

    @pytest.fixture
    def order(self, clock, monkeypatch) -> list[str]:
        order: list[str] = []

        def barriers_arrived(client: object, tokens: Any) -> set[str]:
            order.append("arrived")
            return set(tokens)

        monkeypatch.setattr(telemetry, "_barriers_arrived", barriers_arrived)
        return order

    @staticmethod
    def _machine(order: list[str], *, asynchronous: bool) -> Any:
        from agentbox.actors.machine import Machine

        def step(name: str) -> Callable[..., Any]:
            async def astep(*_: object) -> None:
                order.append(name)

            def sstep(*_: object) -> MagicMock:
                order.append(name)
                return MagicMock()

            return astep if asynchronous else sstep

        proc_mesh = MagicMock()
        proc_mesh.stop.side_effect = step("stop proc mesh")
        machine = Machine(proc_mesh=proc_mesh, _record_init=False)
        machine._owns_proc_mesh = True
        actor_mesh = MagicMock()
        actor_mesh.telemetry_barrier.choose.side_effect = step("barrier")
        actor_mesh.stop.side_effect = step("stop actors")
        machine._actor_mesh = actor_mesh
        return machine

    def test_release(self, order):
        self._machine(order, asynchronous=False).release()
        assert order == ["barrier", "arrived", "stop actors", "stop proc mesh"]

    async def test_arelease(self, order):
        await self._machine(order, asynchronous=True).arelease()
        assert order == ["barrier", "arrived", "stop actors", "stop proc mesh"]

    def test_release_skips_a_caller_owned_worker(self, order):
        machine = self._machine(order, asynchronous=False)
        machine._owns_proc_mesh = False  # The caller stops its own processes.
        machine.release()
        assert order == ["stop actors"]

    def test_shutdown(self, order):
        from agentbox.actors.manager import AgentBoxManager

        actor = MagicMock()
        actor.telemetry_barrier.choose.side_effect = (
            lambda token: order.append("barrier") or MagicMock()
        )
        actor.shutdown.choose.side_effect = (
            lambda: order.append("shutdown") or MagicMock()
        )
        AgentBoxManager(actor, None).shutdown()
        assert order == ["barrier", "arrived", "shutdown"]

    async def test_ashutdown(self, order):
        from agentbox.actors.manager import AgentBoxManager

        async def barrier(token: str) -> None:
            order.append("barrier")

        async def shutdown() -> None:
            order.append("shutdown")

        actor = MagicMock()
        actor.telemetry_barrier.choose.side_effect = barrier
        actor.shutdown.choose.side_effect = shutdown
        await AgentBoxManager(actor, None).ashutdown()
        assert order == ["barrier", "arrived", "shutdown"]


class TestCommandMetrics:
    """Commands run for real; a timeout is certain with ``sleep 1000``."""

    @pytest.fixture
    def recorded(self, monkeypatch) -> MagicMock:
        record = MagicMock()
        monkeypatch.setattr(telemetry, "record_command_metrics", record)
        return record

    @staticmethod
    async def _run(args: list[str], timeout: float | None) -> dict[str, Any]:
        from agentbox.remote.subprocess import _arun_command_with_metrics

        return await _arun_command_with_metrics(
            args, False, None, None, True, timeout, True
        )

    async def test_finished_command(self, recorded):
        result = await self._run(["sh", "-c", "exit 3"], None)
        assert result["returncode"] == 3
        recorded.assert_called_once_with(
            ANY, return_code=3, mode="subprocess", timed_out=False
        )

    async def test_timed_out_command(self, recorded):
        """A timed-out result has no return code; recording must not raise."""
        result = await self._run(["sleep", "1000"], 0.05)
        assert result["timeout_expired"] is True
        assert "returncode" not in result
        recorded.assert_called_once_with(
            ANY, return_code=None, mode="subprocess", timed_out=True
        )


@pytest.mark.usefixtures("telemetry_off")
class TestLiveTracking:
    def test_machine_is_tracked_until_released(self):
        from agentbox.actors.machine import Machine

        machine = Machine(proc_mesh=MagicMock(), _record_init=False)
        assert machine in telemetry._live_drainables()
        # No worker actor yet: nothing to drain.
        assert machine._telemetry_barrier("t") is False
        actor_mesh = MagicMock()
        machine._actor_mesh = actor_mesh
        assert machine._telemetry_barrier("t") is True
        actor_mesh.telemetry_barrier.choose.assert_called_once_with("t")
        machine.release()
        assert machine not in telemetry._live_drainables()

    def test_manager_is_tracked_until_shut_down(self):
        from agentbox.actors.manager import AgentBoxManager

        manager = AgentBoxManager(MagicMock(), None)
        assert manager in telemetry._live_drainables()
        assert manager._telemetry_barrier("t") is True
        manager._manager.telemetry_barrier.choose.assert_called_once_with("t")
        manager.shutdown()
        assert manager not in telemetry._live_drainables()
        assert manager._telemetry_barrier("t") is False

    def test_tracking_does_not_keep_objects_alive(self):
        class Drainable:
            def _telemetry_barrier(self, token: str) -> bool:
                return True

        obj = Drainable()
        ref = weakref.ref(obj)
        telemetry._track(obj)
        assert obj in telemetry._live_drainables()
        del obj
        gc.collect()
        assert ref() is None


class TestProfile:
    @pytest.fixture
    def fakes(self, monkeypatch):
        state: dict[str, Any] = {"enabled": 0, "drained": 0, "order": []}

        def enable(**_: Any) -> str:
            state["enabled"] += 1
            return "client"

        def drain_all(emits: list[Any]) -> None:
            state["drained"] += 1
            state["emits"] = emits
            state["order"].append("drain")

        def read(client: object, since_us: int) -> list[SpanRecord]:
            state["order"].append("read")
            return [_record("a", since_us, since_us + 5)]

        monkeypatch.setattr(telemetry, "enable_telemetry", enable)
        monkeypatch.setattr(telemetry, "disable_telemetry", MagicMock())
        monkeypatch.setattr(telemetry, "_drain_all", drain_all)
        monkeypatch.setattr(telemetry, "_live_drainables", list)
        monkeypatch.setattr(telemetry, "read_spans", read)
        return state

    def test_collects_spans_after_every_marker_arrives(self, fakes):
        with profile() as prof:
            with pytest.raises(RuntimeError):
                _ = prof.spans
        assert [s.name for s in prof.spans] == ["a"]
        assert prof.key_averages()[0].count == 1
        assert fakes["order"] == ["drain", "read"]

    def test_leaves_telemetry_on_for_the_next_profile(self, fakes):
        with profile() as first:
            pass
        with profile() as second:
            pass
        assert len(first.spans) == len(second.spans) == 1
        assert fakes["enabled"] == 2
        telemetry.disable_telemetry.assert_not_called()  # type: ignore[attr-defined]

    def test_collects_when_the_block_raises(self, fakes):
        with pytest.raises(KeyError):
            with profile() as prof:
                raise KeyError("boom")
        assert len(prof.spans) == 1

    def test_drains_this_process_and_every_live_process(self, fakes, monkeypatch):
        """A manager created before the block, still running at exit."""
        asked: list[str] = []

        class Drainable:
            def __init__(self, name: str) -> None:
                self.name = name

            def _telemetry_barrier(self, token: str) -> bool:
                asked.append(self.name)
                return True

        live = [Drainable("manager"), Drainable("machine")]
        monkeypatch.setattr(telemetry, "_live_drainables", lambda: live)
        emitted: list[str] = []
        monkeypatch.setattr(telemetry, "_emit_barrier", emitted.append)
        with profile():
            pass
        for emit in fakes["emits"]:
            assert emit("token") is True
        assert emitted == ["token"]
        assert asked == ["manager", "machine"]
