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


"""Hooks that customize how the container service starts containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from agentbox.actors.container import ApptainerOptions

if TYPE_CHECKING:
    from agentbox.actors.container import Container
    from agentbox.actors.machine import Machine
    from agentbox.service._types import ContainerSpec


@dataclass
class ContainerPlan:
    """How the service will start one container; hooks may change it.

    Attributes:
        image: Image to start (SIF path or ``docker://`` reference).
        options: Apptainer options.
        env: Environment variables of the instance.
        instance_name: Apptainer instance name; also reported to the client.
        workdir: Default working directory for the container's commands.
        info: Reported to the client in ``ContainerRef.info``.
        state: Private to the hooks; passed back to ``started`` and ``cleanup``.
    """

    image: str
    options: ApptainerOptions | None
    env: dict[str, str]
    instance_name: str
    workdir: str | None = None
    info: dict[str, str] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)


class ContainerHooks:
    """Customize container setup on the service's hosts; every method is optional.

    The service works on a copy of the hooks per host, so a hooks object must
    be picklable and keep per-host state only. Hooks run in the service's
    event loop: push blocking work to ``asyncio.to_thread``.
    """

    async def setup_host(self, machine: Machine) -> None:
        """Prepare a new host before any container starts on it.

        Raising marks the host dead.
        """

    async def prepare(
        self, machine: Machine, spec: ContainerSpec, plan: ContainerPlan
    ) -> ContainerPlan:
        """Return the plan for *spec* on *machine*, starting from the default.

        Raising fails the acquire with ``ContainerStartError``.
        """
        return plan

    async def started(
        self, machine: Machine, container: Container, plan: ContainerPlan
    ) -> None:
        """Called after the container started, before the client gets it."""

    async def cleanup(self, machine: Machine, plan: ContainerPlan) -> None:
        """Called after the container stopped or failed to start.

        Runs once for every successful :meth:`prepare`, unless the host died.
        """

    async def teardown_host(self, machine: Machine) -> None:
        """Undo :meth:`setup_host` when the service shuts down (not for dead hosts)."""
