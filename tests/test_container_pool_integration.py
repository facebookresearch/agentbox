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
import os
from pathlib import Path
from typing import Any

import pytest
from agentbox.actors.machine import Machine
from agentbox.applications.container_pool import (
    ContainerPlan,
    ContainerPoolClient,
    ContainerPoolConfig,
    ContainerSpec,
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


async def test_service_with_real_actors(monkeypatch: Any, tmp_path: Path) -> None:
    from agentbox.actors.manager import _monarch_client_hooks
    from monarch.actor import this_host

    monkeypatch.setattr(server_module, "_fault_hook_installed", False)
    previous_hooks = _monarch_client_hooks().get_client_hooks()
    hosts = [this_host().spawn_procs(name=f"agentbox_test_h{i}") for i in range(2)]
    machines = [await Machine.acreate(procs, task_pool_capacity=12) for procs in hosts]
    handle = await start_container_pool(
        machines,
        config=ContainerPoolConfig(max_containers_per_host=2),
        host="127.0.0.1",
        _container_factory=HostContainer,
    )
    # The fault hook (it claims AgentBox actor failures) is what Monarch calls now.
    assert type(_monarch_client_hooks().get_client_hooks()).__name__ == "_FaultHook"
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
    finally:
        await client.aclose()
        await handle.ashutdown()
        _monarch_client_hooks().set_client_hooks(previous_hooks)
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
