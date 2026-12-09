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

"""Native Apptainer CPU and memory argument handling."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from agentbox import ApptainerOptions, Container


@pytest.mark.parametrize("cpus", [True, 0, -1, 0.001, float("nan"), float("inf"), "1"])
def test_invalid_cpu_limit(cpus):
    with pytest.raises(ValueError, match="cpus"):
        ApptainerOptions(cpus=cpus)


@pytest.mark.parametrize("memory", ["", " ", 64, False])
def test_invalid_memory_limit(memory):
    with pytest.raises(ValueError, match="memory"):
        ApptainerOptions(memory=memory)


@pytest.mark.parametrize(
    "limits, flags",
    [
        ({}, []),
        ({"cpus": 0.01}, ["--cpus", "0.01"]),
        ({"memory": "512M"}, ["--memory", "512M"]),
        ({"cpus": 2, "memory": "1G"}, ["--cpus", "2", "--memory", "1G"]),
    ],
)
def test_native_limits_are_only_passed_at_instance_startup(limits, flags):
    options = ApptainerOptions(**limits)
    assert options.to_start_args() == ["--no-home", "--containall", *flags]
    assert options.to_exec_args() == ["--no-home", "--containall"]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_container_uses_native_startup_flags_and_plain_instance_execs(
    asynchronous,
):
    container = Container(
        MagicMock(), "image.sif", options=ApptainerOptions(cpus=0.5, memory="128M")
    )
    actor = MagicMock()
    container._actor_mesh = actor
    if asynchronous:
        actor.create_staging_dir.choose = AsyncMock(return_value="/tmp/staging")
        actor.start_instance.choose = AsyncMock()
        actor.stop_instance.choose = AsyncMock()
        actor.cleanup_staging_dir.choose = AsyncMock()
        await container.astart()
    else:
        actor.create_staging_dir.choose.return_value.get.return_value = "/tmp/staging"
        container.start()
    assert actor.start_instance.choose.call_args.args[2][-4:] == [
        "--cpus",
        "0.5",
        "--memory",
        "128M",
    ]
    prefix = container._exec_prefix()
    assert prefix[:2] == ["apptainer", "exec"]
    assert prefix[-1] == f"instance://{container.instance_name}"
    assert "--cpus" not in prefix
    assert "--memory" not in prefix
    if asynchronous:
        await container.astop()
    else:
        container.stop()
