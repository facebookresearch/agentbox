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


"""The container pool with real Monarch actors (commands run on this host)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from pathlib import Path
from typing import Any

import pytest
from agentbox.actors.machine import Machine
from agentbox.applications.container_pool import (
    ContainerPlan,
    ContainerPoolClient,
    ContainerPoolConfig,
    ContainerSpec,
    ContainerStartError,
    server as server_module,
    start_container_pool,
)

pytestmark = pytest.mark.integration


class HostContainer:
    """Stands in for a Container without Apptainer: commands run on the host,
    through the Machine's task pool, in a per-container directory."""

    def __init__(
        self, machine: Machine, plan: ContainerPlan, spec: ContainerSpec, name: str
    ) -> None:
        self._machine = machine
        self.dir = f"/tmp/agentbox-host-container-{name}"

    async def astart(self) -> None:
        await self._machine.arun(["mkdir", "-p", self.dir], check=True)

    async def arun(self, argv: list[str], **kwargs: Any) -> Any:
        kwargs["cwd"] = kwargs.get("cwd") or self.dir
        return await self._machine.arun(argv, **kwargs)

    async def astop(self) -> None:
        await self._machine.arun(["rm", "-rf", self.dir])


async def until(condition: Any, timeout: float = 10.0) -> None:
    for _ in range(int(timeout / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition never held")


@pytest.fixture
def fault_hook(monkeypatch: Any) -> None:
    """Let start_container_pool install its fault hook; restore Monarch's after."""
    import monarch.actor

    monkeypatch.setattr(server_module, "_fault_hook_installed", False)
    monkeypatch.setattr(
        monarch.actor, "unhandled_fault_hook", monarch.actor.unhandled_fault_hook
    )


async def test_service_with_real_actors(fault_hook: None, tmp_path: Path) -> None:
    import monarch.actor
    from monarch.actor import this_host

    hosts = [this_host().spawn_procs(name=f"agentbox_test_h{i}") for i in range(2)]
    machines = [await Machine.acreate(procs, task_pool_capacity=12) for procs in hosts]
    handle = await start_container_pool(
        machines,
        config=ContainerPoolConfig(max_containers_per_host=2),
        host="127.0.0.1",
        _container_factory=HostContainer,
    )
    # The fault hook (it claims AgentBox actor failures) is what Monarch calls now.
    assert monarch.actor.unhandled_fault_hook.__name__ == "_fault_hook"
    client = ContainerPoolClient(handle.url, handle.token)
    try:
        a, b = await asyncio.gather(
            *(client.aacquire_container(ContainerSpec(image="x")) for _ in range(2))
        )
        assert sorted(h.containers for h in handle.status().hosts.values()) == [1, 1]
        await a.awrite_bytes("f/x.bin", b"\x00data")
        assert await a.aread_bytes("f/x.bin") == b"\x00data"
        # Cancelling a command kills its process on the host.
        pidfile = tmp_path / "pid"
        task = asyncio.ensure_future(b.arun(f"echo $$ > {pidfile}; exec sleep 30"))
        await until(lambda: pidfile.exists() and pidfile.read_text().strip())
        pid = int(pidfile.read_text())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await until(lambda: not os.path.exists(f"/proc/{pid}"))
        await client.arelease_all()
        await until(lambda: handle.status().in_use == 0)
    finally:
        await client.aclose()
        await handle.ashutdown()
        for machine in machines:
            try:
                await machine.arelease()
            except Exception:
                pass
        for procs in hosts:
            try:
                await procs.stop()
            except Exception:
                pass


async def test_dead_worker_is_left_out(monkeypatch: Any) -> None:
    from monarch.actor import this_host

    # The pool's fault hook stays installed after this test, as in a program:
    # Monarch reports the dead worker's other actors about 30 s later.
    monkeypatch.setattr(server_module, "_fault_hook_installed", False)

    procs = this_host().spawn_procs(name="agentbox_test_dead")
    machine = await Machine.acreate(procs, task_pool_capacity=4)
    # Real Containers: the start fails at the container's actor, before Apptainer.
    handle = await start_container_pool([machine], host="127.0.0.1")
    client = ContainerPoolClient(handle.url, handle.token)
    try:
        worker = int(
            (await machine.arun(["sh", "-c", "echo $PPID"], check=True)).stdout
        )
        assert worker != os.getpid()  # the worker proc, not this test
        os.kill(worker, signal.SIGKILL)
        with pytest.raises(ContainerStartError):
            await client.aacquire_container(ContainerSpec(image="docker://x"))
        assert not handle.status().hosts  # no new containers go there
    finally:
        await client.aclose()
        await handle.ashutdown(5.0)
        with contextlib.suppress(Exception):  # the Machine's proc is dead
            await asyncio.wait_for(procs.stop(), 10)
