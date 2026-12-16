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


"""Tests for the container pool's StockContainerHooks (stand-in Machine and network)."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from agentbox import ApptainerOptions
from agentbox.applications.container_pool import _stock_hooks, ContainerSpec
from agentbox.applications.container_pool._stock_hooks import StockContainerHooks

IMAGE = "alexgshaw/fix-git:20251031"


@dataclasses.dataclass
class Result:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


class FakeMachine:
    def __init__(self, arch: str = "aarch64") -> None:
        self.arch = arch
        self.commands: list[list[str]] = []
        self.rm_fails = False  # both of _remove_tree's attempts fail
        self.sees_sifs = True  # the shared SIF directory is mounted here

    async def arun(self, cmd: list[str], **kwargs: Any) -> Result:
        self.commands.append(cmd)
        if cmd == ["uname", "-m"]:
            return Result(stdout=f"{self.arch}\n")
        if cmd[:2] == ["mktemp", "-d"]:
            return Result(stdout=cmd[2].replace("XXXXXXXX", "a1b2c3d4") + "\n")
        if cmd[:2] == ["test", "-d"] and not self.sees_sifs:
            return Result(returncode=1)
        if self.rm_fails and "rm -rf" in cmd[-1]:
            return Result(
                returncode=1, stderr="rm: cannot remove 'x': Permission denied"
            )
        return Result()


class FakeNetwork:
    instances: list[FakeNetwork] = []

    def __init__(self, machine: Any) -> None:
        self.machine = machine
        self.started = self.closed = False
        self.attached: list[Any] = []
        self.detached: list[Any] = []
        FakeNetwork.instances.append(self)

    async def __aenter__(self) -> FakeNetwork:
        self.started = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    def container_options(self, options: ApptainerOptions) -> ApptainerOptions:
        if not (options.fakeroot or options.userns):  # as PrivateNetwork requires
            raise ValueError("set fakeroot=True or userns=True")
        return dataclasses.replace(options, network="none")

    def container_env(self, env: dict[str, str]) -> dict[str, str]:
        return {**env, "HTTPS_PROXY": "http://127.0.0.1:3128"}

    async def aattach(self, container: Any) -> None:
        self.attached.append(container)

    async def adetach(self, container: Any) -> None:
        self.detached.append(container)


@pytest.fixture(autouse=True)
def fake_network() -> Any:
    FakeNetwork.instances.clear()
    with patch.object(_stock_hooks, "PrivateNetwork", FakeNetwork):
        yield


@pytest.fixture
def sifs(tmp_path: Path) -> Path:
    sif = StockContainerHooks.sif_path(tmp_path, "aarch64", IMAGE)
    sif.parent.mkdir(parents=True)
    sif.write_text("sif")
    sif.with_suffix(".json").write_text(json.dumps({"workdir": "/app"}))
    return tmp_path


def test_sif_path() -> None:
    sif = StockContainerHooks.sif_path("/s", "x86_64", "docker://" + IMAGE)
    assert sif == Path("/s/x86_64/alexgshaw_fix-git_20251031-15072d7d.sif")
    assert sif == StockContainerHooks.sif_path("/s", "x86_64", IMAGE)
    # References that read the same get different files.
    one, other = (
        StockContainerHooks.sif_path("/s", "x86_64", image)
        for image in ("team/tool:v1", "team_tool:v1")
    )
    assert one.name.startswith("team_tool_v1-") and one != other


async def test_container_setup_lifecycle(sifs: Path) -> None:
    hooks = StockContainerHooks(sif_dir=str(sifs))
    machine = FakeMachine()
    await hooks.setup_host(machine)  # type: ignore[arg-type]
    network = FakeNetwork.instances[0]
    assert network.started

    result = await hooks.prepare(
        machine,  # type: ignore[arg-type]
        ContainerSpec(image=IMAGE, cpus=2.0, memory_gb=4.0),
    )
    assert result.image == str(StockContainerHooks.sif_path(sifs, "aarch64", IMAGE))
    assert result.workdir == "/app" and result.info["image_path"] == result.image
    options = result.options
    assert options is not None and options.fakeroot and options.network == "none"
    overlay = result.state["overlay"]
    assert options.overlay == [overlay]
    # Under a private directory of this service on the host (mktemp -d).
    assert overlay.startswith("/tmp/agentbox-overlays.a1b2c3d4/")
    assert ["mkdir", "-p", overlay] in machine.commands
    assert result.env == {"HTTPS_PROXY": "http://127.0.0.1:3128"}

    container = object()
    await hooks.started(machine, container, result)  # type: ignore[arg-type]
    assert network.attached == [container]
    await hooks.cleanup(machine, result)  # type: ignore[arg-type]
    assert network.detached == [container]
    assert any("rm -rf" in cmd[-1] and overlay in cmd[-1] for cmd in machine.commands)
    await hooks.teardown_host(machine)  # type: ignore[arg-type]
    assert network.closed
    assert "/tmp/agentbox-overlays.a1b2c3d4" in machine.commands[-1][-1]  # removed
    # A given overlay root gets a directory per service and host under it.
    rooted = StockContainerHooks(sif_dir=str(sifs), overlay_root="/scratch/ov")
    await rooted.setup_host(machine)  # type: ignore[arg-type]
    assert machine.commands[-1][:2] == ["mkdir", "-p"]
    assert machine.commands[-1][2].startswith("/scratch/ov/")


async def test_task_workdir_wins_and_missing_sif(sifs: Path) -> None:
    hooks = StockContainerHooks(sif_dir=str(sifs), private_network=False)
    machine = FakeMachine()
    await hooks.setup_host(machine)  # type: ignore[arg-type]
    result = await hooks.prepare(
        machine,  # type: ignore[arg-type]
        ContainerSpec(image=IMAGE, workdir="/task"),
    )
    assert result.workdir == "/task" and result.options.network is None  # type: ignore[union-attr]
    assert not result.options.userns  # type: ignore[union-attr]
    with pytest.raises(FileNotFoundError, match="no prebuilt SIF"):
        await hooks.prepare(machine, ContainerSpec(image="other:1"))  # type: ignore[arg-type]
    # Without sif_dir, images are pulled on the host.
    pulling = StockContainerHooks(private_network=False)
    await pulling.setup_host(machine)  # type: ignore[arg-type]
    pulled = await pulling.prepare(machine, ContainerSpec(image="other:1"))  # type: ignore[arg-type]
    assert pulled.image == "docker://other:1" and pulled.workdir == "/"


async def test_limits_cap_cpus_and_memory_when_asked(sifs: Path) -> None:
    machine = FakeMachine()
    default = StockContainerHooks(sif_dir=str(sifs))
    await default.setup_host(machine)  # type: ignore[arg-type]
    spec = ContainerSpec(image=IMAGE, cpus=2.0, memory_gb=4.0)
    plain = (await default.prepare(machine, spec)).options  # type: ignore[arg-type]
    assert plain is not None and plain.cpus is None and plain.memory is None

    hooks = StockContainerHooks(sif_dir=str(sifs), limits=True)
    await hooks.setup_host(machine)  # type: ignore[arg-type]
    capped = (await hooks.prepare(machine, spec)).options  # type: ignore[arg-type]
    # 4 GB x 1.5 + 4 GB headroom, swap off; the network wiring keeps the caps.
    assert capped is not None and capped.network == "none"
    assert (capped.cpus, capped.memory, capped.memory_swap) == (2.0, "10240M", "10240M")
    undeclared = (await hooks.prepare(machine, ContainerSpec(image=IMAGE))).options  # type: ignore[arg-type]
    assert undeclared is not None and undeclared.cpus is None
    assert undeclared.memory == "7168M"  # the 2 GB default x 1.5 + 4 GB

    tight = StockContainerHooks(
        sif_dir=str(sifs), limits=True, memory_factor=1.0, memory_headroom_gb=0.5
    )
    await tight.setup_host(machine)  # type: ignore[arg-type]
    options = (await tight.prepare(machine, spec)).options  # type: ignore[arg-type]
    assert options is not None and options.memory == "4608M"
    with pytest.raises(ValueError, match="memory_factor"):
        StockContainerHooks(sif_dir=str(sifs), memory_factor=0)


async def test_private_network_without_fakeroot_uses_a_user_namespace(
    sifs: Path,
) -> None:
    hooks = StockContainerHooks(sif_dir=str(sifs), fakeroot=False)
    machine = FakeMachine()
    await hooks.setup_host(machine)  # type: ignore[arg-type]
    options = (await hooks.prepare(machine, ContainerSpec(image=IMAGE))).options  # type: ignore[arg-type]
    assert options is not None and options.userns and not options.fakeroot
    assert options.network == "none"


async def test_failed_overlay_removal_is_logged(
    sifs: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = StockContainerHooks(sif_dir=str(sifs), private_network=False)
    machine = FakeMachine()
    await hooks.setup_host(machine)  # type: ignore[arg-type]
    plan = await hooks.prepare(machine, ContainerSpec(image=IMAGE))  # type: ignore[arg-type]
    machine.rm_fails = True
    await hooks.cleanup(machine, plan)  # type: ignore[arg-type]
    assert f"removing {plan.state['overlay']} failed" in caplog.text
    assert "Permission denied" in caplog.text


async def test_the_service_and_each_host_must_see_sif_dir(sifs: Path) -> None:
    hooks = StockContainerHooks(sif_dir=str(sifs), private_network=False)
    machine = FakeMachine()
    machine.sees_sifs = False
    with pytest.raises(FileNotFoundError, match="sif_dir must be shared"):
        await hooks.setup_host(machine)  # type: ignore[arg-type]
    # The service has no <sif_dir>/x86_64 either.
    with pytest.raises(FileNotFoundError, match="service can't see"):
        await hooks.setup_host(FakeMachine(arch="x86_64"))  # type: ignore[arg-type]


def test_hooks_copy_per_host() -> None:
    hooks = StockContainerHooks(sif_dir="/s")
    clone = copy.deepcopy(hooks)
    assert clone.sif_dir == "/s" and clone is not hooks
    assert StockContainerHooks().sif_dir is None  # pulls images
