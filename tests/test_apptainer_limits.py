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


@pytest.mark.parametrize("memory", ["", " ", 64, False, "0", "0.5", "0G", "-1", "8E"])
def test_invalid_memory_limit(memory):
    with pytest.raises(ValueError, match="memory"):
        ApptainerOptions(memory=memory)


@pytest.mark.parametrize(
    "limits, flags",
    [
        ({}, []),
        ({"cpus": 0.01}, ["--cpus", "0.01"]),
        ({"memory": "512M"}, ["--memory", "536870912", "--memory-swap", "1073741824"]),
        (
            {"cpus": 2, "memory": "1G"},
            ["--cpus", "2", "--memory", "1073741824", "--memory-swap", "2147483648"],
        ),
    ],
)
def test_native_limits_are_only_passed_at_instance_startup(limits, flags):
    options = ApptainerOptions(**limits)
    binds = ["--bind", "/sys/fs/cgroup:/sys/fs/cgroup:ro"] if flags else []
    assert options.to_start_args() == [*binds, "--no-home", "--containall", *flags]
    assert options.to_exec_args() == ["--no-home", "--containall"]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_container_sends_limits_to_worker_without_choosing_a_strategy(
    asynchronous,
):
    container = Container(
        MagicMock(), "image.sif", options=ApptainerOptions(cpus=0.5, memory="128M")
    )
    actor = MagicMock()
    container._actor_mesh = actor
    if asynchronous:
        actor.create_staging_dir.choose = AsyncMock(return_value="/tmp/staging")
        actor.start_instance.choose = AsyncMock(return_value=[])
        actor.stop_instance.choose = AsyncMock()
        actor.cleanup_staging_dir.choose = AsyncMock()
        await container.astart()
    else:
        actor.create_staging_dir.choose.return_value.get.return_value = "/tmp/staging"
        actor.start_instance.choose.return_value.get.return_value = []
        container.start()
    assert actor.start_instance.choose.call_args.args[2] == [
        "--no-home",
        "--containall",
    ]
    assert actor.start_instance.choose.call_args.args[-1] == (0.5, 128 << 20, None)
    assert actor.start_instance.choose.call_args.args[4][0] == (
        "/sys/fs/cgroup:/sys/fs/cgroup:ro"
    )
    prefix = container._exec_prefix()
    assert prefix[:2] == ["apptainer", "exec"]
    assert prefix[-1] == f"instance://{container.instance_name}"
    assert "--cpus" not in prefix
    assert "--memory" not in prefix
    assert prefix[prefix.index("--bind") + 1] == "/sys/fs/cgroup:/sys/fs/cgroup:ro"
    if asynchronous:
        await container.astop()
    else:
        container.stop()


@pytest.mark.parametrize(
    "swap, total", [(None, 1 << 30), ("0", 1 << 30), ("768M", 768 << 20), ("-1", -1)]
)
def test_memory_flags_use_normalized_binary_bytes(swap, total):
    options = ApptainerOptions(memory="0.5GiB", memory_swap=swap)
    assert options.to_start_args()[-4:] == [
        "--memory",
        str(512 << 20),
        "--memory-swap",
        str(total),
    ]


def test_memory_swap_requires_memory_and_must_be_at_least_memory():
    with pytest.raises(ValueError, match="memory_swap requires memory"):
        ApptainerOptions(memory_swap="1G")
    with pytest.raises(ValueError, match="memory_swap"):
        ApptainerOptions(memory="512M", memory_swap=" ")
    with pytest.raises(ValueError, match="at least memory"):
        ApptainerOptions(memory="512M", memory_swap="256M")


@pytest.mark.parametrize(
    "limits, extra_args",
    [
        ({"cpus": 1}, ["--cpus", "2"]),
        ({"memory": "1G"}, ["--memory=2G"]),
        ({"memory": "1G", "memory_swap": "2G"}, ["--memory-swap", "3G"]),
        ({"memory": "1G"}, ["--memory-swap", "3G"]),
    ],
)
def test_limit_options_reject_duplicate_extra_args(limits, extra_args):
    with pytest.raises(ValueError, match="duplicates limit flags"):
        ApptainerOptions(**limits, extra_args=extra_args)


def test_limit_flags_in_extra_args_alone_are_kept():
    options = ApptainerOptions(extra_args=["--cpus", "2"])
    assert options.to_start_args()[-2:] == ["--cpus", "2"]
