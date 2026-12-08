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


"""Test helpers for the container service; not part of the public API."""

from __future__ import annotations

import asyncio
from typing import Any

from agentbox.actors.machine import Machine
from agentbox.service._types import ContainerSpec
from agentbox.service.hooks import ContainerPlan


class HostContainer:
    """Stands in for a ``Container`` where Apptainer isn't available.

    Commands run directly on the host, in a per-container directory. Pass
    :func:`host_container` as the service's container factory.
    """

    def __init__(
        self, machine: Machine, plan: ContainerPlan, spec: ContainerSpec
    ) -> None:
        self._machine = machine
        self.instance_name = plan.instance_name
        self.env = dict(plan.env)
        self.dir = f"/tmp/agentbox-host-container-{plan.instance_name}"
        self.start_delay = float(spec.labels.get("start_delay", "0"))
        self.fail_start = spec.labels.get("fail_start") == "1"

    async def astart(self) -> None:
        if self.start_delay:
            await asyncio.sleep(self.start_delay)
        if self.fail_start:
            raise RuntimeError("start failed on purpose")
        await self._machine.arun(["mkdir", "-p", self.dir], check=True)

    async def arun(self, argv: list[str], **kwargs: Any) -> Any:
        cwd = kwargs.pop("cwd", None) or self.dir
        env = {**self.env, **(kwargs.pop("env", None) or {})}
        return await self._machine.arun(argv, cwd=cwd, env=env, **kwargs)

    async def astop(self) -> None:
        await self._machine.arun(["rm", "-rf", self.dir])


def host_container(
    machine: Machine, plan: ContainerPlan, spec: ContainerSpec
) -> HostContainer:
    """Container factory for :class:`HostContainer`."""
    return HostContainer(machine, plan, spec)
