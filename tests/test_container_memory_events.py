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

"""Tests for a container's cgroup memory events (no Apptainer needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentbox.actors import container as ctr


def test_read_memory_events(tmp_path: Path) -> None:
    (tmp_path / "memory.events").write_text(
        "low 0\nhigh 0\nmax 36\noom 1\noom_kill 1\noom_group_kill 0\n"
    )
    events = ctr._read_memory_events(str(tmp_path))
    assert events["oom_kill"] == 1 and events["max"] == 36
    assert ctr._read_memory_events(str(tmp_path / "gone")) == {}
    (tmp_path / "memory.events").write_text("oom_kill one\n")
    assert ctr._read_memory_events(str(tmp_path)) == {}


def test_process_cgroup(monkeypatch: Any, tmp_path: Path) -> None:
    import builtins

    real_open = builtins.open
    proc = tmp_path / "cgroup"
    proc.write_text("0::/system.slice/job_1/agentbox-abc\n")

    def fake_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if path == "/proc/42/cgroup":
            return real_open(proc, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert ctr._process_cgroup(42) == "/sys/fs/cgroup/system.slice/job_1/agentbox-abc"
    assert ctr._process_cgroup(10**9) is None


def test_no_events_without_limits() -> None:
    from agentbox import ApptainerOptions

    container = ctr.Container(object(), "docker://x", options=ApptainerOptions())  # type: ignore[arg-type]
    assert container.memory_events() == {}  # no limits: no cgroup of its own
    capped = ctr.Container(
        object(), "docker://x", options=ApptainerOptions(memory="1G")
    )  # type: ignore[arg-type]
    assert capped.memory_events() == {}  # not started
