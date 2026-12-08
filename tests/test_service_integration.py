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


"""The container service with real Monarch actors (commands run on this host)."""

from __future__ import annotations

import asyncio
import os
import time

import pytest
from agentbox.service import (
    AgentBoxClient,
    ContainerSpec,
    ContainerUnavailableError,
    ServiceConfig,
    start_container_service,
)
from agentbox.service._testing import host_container

pytestmark = pytest.mark.integration


async def test_service_with_real_actors(tmp_path: object) -> None:
    from monarch.actor import this_host

    hosts = [this_host().spawn_procs(name=f"agentbox_test_h{i}") for i in range(2)]
    handle = await start_container_service(
        hosts,
        config=ServiceConfig(max_containers_per_host=2),
        _container_factory=host_container,
    )
    try:
        client = AgentBoxClient.connect(handle.token)
        a, b = await asyncio.gather(
            *(
                client.aacquire_container(ContainerSpec(image="x", group_key="g"))
                for _ in range(2)
            )
        )
        result = await a.arun(["sh", "-c", "echo $PPID"])
        assert result.returncode == 0
        await a.awrite_bytes("f/x.bin", b"\x00data")
        assert await a.aread_bytes("f/x.bin") == b"\x00data"

        # Cancelling a command kills it on the host.
        probe = f"/tmp/agentbox-cancel-probe-{os.getpid()}"
        task = asyncio.ensure_future(a.arun(f"sleep 3; touch {probe}"))
        await asyncio.sleep(1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(3)
        assert not os.path.exists(probe)

        # One host's proc goes away: exactly one container is lost.
        await hosts[0].stop()
        lost: set[str] = set()
        deadline = time.monotonic() + 60
        while not lost and time.monotonic() < deadline:
            for ref in (a, b):
                try:
                    await asyncio.wait_for(ref.arun("true"), 10)
                except (ContainerUnavailableError, TimeoutError):
                    lost.add(ref.container_id)
            await asyncio.sleep(1)
        assert len(lost) == 1
        survivor = b if a.container_id in lost else a
        assert (await survivor.arun("echo ok")).stdout.strip() == "ok"
        status = await client.astatus()
        assert sum(host.live for host in status.hosts.values()) == 1
        await client.arelease_all()
    finally:
        await handle.ashutdown()
        for procs in hosts:
            try:
                await procs.stop()
            except Exception:
                pass
