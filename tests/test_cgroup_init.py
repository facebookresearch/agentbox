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

"""Rootless native Apptainer environment discovery and lifecycle behavior."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from _endpoints import endpoint_method
from agentbox.actors.container import _ContainerActor, _discover_apptainer_environment
from agentbox.env import discover_systemd_user_environment


@pytest.fixture
def user_runtime(monkeypatch):
    # Keep the path within macOS's Unix socket path limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        runtime = Path(directory)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(runtime / "bus"))
            monkeypatch.setattr(sys, "platform", "linux")
            monkeypatch.setattr(os, "geteuid", lambda: 1234)
            monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
            monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
            yield runtime


@pytest.fixture
def fake_apptainer(tmp_path, monkeypatch):
    records = tmp_path / "launches.jsonl"
    executable = tmp_path / "apptainer"
    executable.write_text(
        f"#!{sys.executable}\n"
        + """import json
import os
import sys
import time

stage = "exec" if sys.argv[1] == "exec" else sys.argv[2]
environment = {
    key: os.environ.get(key)
    for key in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "HOST_SETTING")
}
with open(os.environ["FAKE_APPTAINER_LOG"], "a") as output:
    output.write(json.dumps({"stage": stage, "env": environment}) + "\\n")
if stage == "start" and os.environ.get("SIMULATE_BOOT_TIMEOUT"):
    time.sleep(60)
if stage == "list":
    print(json.dumps({"instances": []}))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.defpath}")
    monkeypatch.setenv("HOST_SETTING", "worker setup")
    monkeypatch.setenv("FAKE_APPTAINER_LOG", str(records))
    return records


@pytest.mark.parametrize(
    "limits, address",
    [
        (None, None),
        ((0.5, None, None), None),
        ((0.5, None, None), "unix:abstract=custom-bus"),
    ],
)
def test_launcher_environment_reaches_lifecycle_processes(
    user_runtime, fake_apptainer, monkeypatch, limits, address
):
    monkeypatch.setattr("agentbox.cgroups.preflight_native_limits", lambda _env: None)
    if address is not None:
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", address)
    before = dict(os.environ)
    actor = _ContainerActor()

    prefix = endpoint_method(_ContainerActor, "start_instance")(
        actor, "image.sif", "inst", [], {}, [], 5, limits=limits
    )
    subprocess.run(
        [*prefix, "apptainer", "exec", "instance://inst", "true"], check=True
    )
    endpoint_method(_ContainerActor, "stop_instance")(actor, "inst")

    launches = [json.loads(line) for line in fake_apptainer.read_text().splitlines()]
    assert [launch["stage"] for launch in launches] == ["start", "exec", "stop", "list"]
    if limits is not None and address is None:
        address = f"unix:path={user_runtime}/bus"
    for launch in launches:
        assert launch["env"] == {
            "XDG_RUNTIME_DIR": str(user_runtime),
            "DBUS_SESSION_BUS_ADDRESS": address,
            "HOST_SETTING": "worker setup",
        }
    assert dict(os.environ) == before


def test_timeout_cleanup_uses_discovered_environment(
    user_runtime, fake_apptainer, monkeypatch
):
    monkeypatch.setenv("SIMULATE_BOOT_TIMEOUT", "1")
    monkeypatch.setattr("agentbox.cgroups.preflight_native_limits", lambda _env: None)
    before = dict(os.environ)
    actor = _ContainerActor()
    with pytest.raises(RuntimeError, match="timed out"):
        endpoint_method(_ContainerActor, "start_instance")(
            actor, "image.sif", "inst", [], {}, [], 1, limits=(0.5, None, None)
        )

    launches = [json.loads(line) for line in fake_apptainer.read_text().splitlines()]
    assert [launch["stage"] for launch in launches] == ["start", "stop"]
    assert (
        launches[1]["env"]["DBUS_SESSION_BUS_ADDRESS"]
        == f"unix:path={user_runtime}/bus"
    )
    assert dict(os.environ) == before


@pytest.mark.parametrize("address", ["unix:abstract=custom-bus", "unix:path=/missing"])
def test_explicit_bus_address_survives_discovery(user_runtime, monkeypatch, address):
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", address)
    assert _discover_apptainer_environment()["DBUS_SESSION_BUS_ADDRESS"] == address
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == address


def test_systemd_discovery_reads_supplied_environment(user_runtime, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/ambient-runtime")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:abstract=ambient")

    additions = discover_systemd_user_environment(
        {"XDG_RUNTIME_DIR": str(user_runtime)}
    )

    assert additions == {"DBUS_SESSION_BUS_ADDRESS": f"unix:path={user_runtime}/bus"}
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == "unix:abstract=ambient"


def test_regular_file_cannot_replace_user_bus(user_runtime):
    bus = user_runtime / "bus"
    bus.unlink()
    bus.write_text("a regular file")

    assert "DBUS_SESSION_BUS_ADDRESS" not in _discover_apptainer_environment()
    assert "DBUS_SESSION_BUS_ADDRESS" not in os.environ


@pytest.mark.parametrize("platform, uid", [("darwin", 1234), ("linux", 0)])
def test_discovery_skips_unsupported_hosts(platform, uid):
    with (
        patch("agentbox.actors.container.sys.platform", platform),
        patch("os.geteuid", return_value=uid),
    ):
        assert _discover_apptainer_environment() == {}
