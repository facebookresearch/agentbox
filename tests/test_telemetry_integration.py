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

"""Telemetry against a real Monarch sidecar and real local workers.

These don't wait for time to pass: every process that recorded spans logs a
barrier marker before its spans are read, so a missing span is a bug, not a
race. A barrier that times out logs a warning, which fails the test.

Like a real program, the tests share one sidecar: Monarch connects a process
to its sidecar once, and it's stopped when the interpreter exits.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Iterator
from contextlib import ExitStack

import pytest
from agentbox import AgentBoxManager, telemetry
from agentbox.telemetry import (
    _process_label,
    enable_telemetry,
    profile,
    span,
    SpanRecord,
)

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> Iterator[None]:
    """Isolate each test, and fail on any lost-span warning.

    Only the machines and managers this test creates are drained: fakes other
    tests left for the garbage collector could never log a marker. And
    telemetry is off again afterwards, so later tests' fake managers don't
    wait on the real sidecar; the next profile() turns it back on.
    """
    monkeypatch.setattr(telemetry, "_live", weakref.WeakSet())
    monkeypatch.setattr(telemetry, "_query_client", None)
    caplog.set_level(logging.WARNING, logger="agentbox.telemetry")
    yield
    assert "spans may be lost" not in caplog.text


def _by_process(spans: list[SpanRecord]) -> dict[str, list[str]]:
    """Span names per process kind: client, resource manager, or worker."""
    kinds: dict[str, list[str]] = {}
    for s in spans:
        kind = _process_label(s.process).split(" ")[0]
        kinds.setdefault(kind, []).append(s.name)
    return kinds


def _one(spans: list[SpanRecord], name: str) -> SpanRecord:
    (match,) = [s for s in spans if s.name == name]
    return match


def test_profile_collects_spans_from_every_process() -> None:
    with profile() as prof:
        with AgentBoxManager.create_local(num_workers=1) as manager:
            with manager.acquire_machine() as machine:
                with span("test.outer", case=1):
                    machine.run(["true"])

    kinds = _by_process(prof.spans)
    assert set(kinds) == {"client", "resource", "worker"}
    assert {
        "test.outer",
        "agentbox.acquire_machine",
        "agentbox.machine.run",
        "agentbox.release_machine",
    } <= set(kinds["client"])
    assert {"agentbox.pool.acquire", "agentbox.pool.release"} <= set(kinds["resource"])
    assert "agentbox.machine.init" in kinds["worker"]

    outer = _one(prof.spans, "test.outer")
    run = _one(prof.spans, "agentbox.machine.run")
    assert outer.attributes == {"case": "1"}
    assert run.attributes == {"program": "true", "returncode": "0"}
    assert run.thread == outer.thread
    assert outer.start_us <= run.start_us <= run.end_us <= outer.end_us


def test_copy_spans_report_verified_bytes_and_transport(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTBOX_FILE_TRANSPORT", "ethernet")
    source = tmp_path / "source"
    source.write_bytes(b"test payload")
    uploaded = tmp_path / "uploaded"
    downloaded = tmp_path / "downloaded"

    with profile() as prof:
        with AgentBoxManager.create_local(num_workers=1) as manager:
            with manager.acquire_machine() as machine:
                assert machine.upload(str(source), str(uploaded)) is None
                assert machine.download(str(uploaded), str(downloaded)) is None

    assert downloaded.read_bytes() == source.read_bytes()
    assert _one(prof.spans, "agentbox.machine.upload").attributes == {
        "source": str(source),
        "dest": str(uploaded),
        "bytes_transferred": "12",
        "transport": "ethernet",
    }
    assert _one(prof.spans, "agentbox.machine.download").attributes == {
        "source": str(uploaded),
        "dest": str(downloaded),
        "bytes_transferred": "12",
        "transport": "ethernet",
    }


def test_profile_drains_processes_that_outlive_it() -> None:
    """The manager and a leased machine are still running when it exits."""
    enable_telemetry()
    with AgentBoxManager.create_local(num_workers=1) as manager:
        with manager.acquire_machine() as warmup:
            warmup.run(["true"])  # Before the profile: left out.
        with ExitStack() as lease:
            with profile() as prof:
                machine = lease.enter_context(manager.acquire_machine())
                machine.run(["true"])

    names = [s.name for s in prof.spans]
    # Recorded by processes still running at exit, each exactly once.
    for name in (
        "agentbox.pool.acquire",
        "agentbox.machine.init",
        "agentbox.machine.run",
    ):
        assert names.count(name) == 1, name
    # The lease ended after the profile.
    assert "agentbox.release_machine" not in names


def test_back_to_back_profiles_each_collect_their_own_spans() -> None:
    with profile() as first:
        with span("test.first"):
            pass
    with profile() as second:
        with span("test.second"):
            pass
    assert [s.name for s in first.spans] == ["test.first"]
    assert [s.name for s in second.spans] == ["test.second"]


def test_spans_survive_a_configured_log_handler() -> None:
    """With a handler configured, Monarch prefixes "[actor=...]" to messages."""
    handler = logging.StreamHandler()
    logging.getLogger().addHandler(handler)
    try:
        with profile() as prof:
            with AgentBoxManager.create_local(num_workers=1) as manager:
                with manager.acquire_machine() as machine:
                    machine.run(["true"])
    finally:
        logging.getLogger().removeHandler(handler)
    assert "agentbox.machine.run" in [s.name for s in prof.spans]
