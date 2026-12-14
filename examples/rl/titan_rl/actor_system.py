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


"""Colocated AgentBox for TitanRL: a container pool on the generator hosts.

In colocated mode (mode B) the containers run on the RL job's generator hosts,
using the CPUs vLLM leaves idle. :class:`ColocatedActorSystem` spawns one
AgentBox proc per generator host (or on this host in a single-host run), builds
a ``Machine`` on each, runs an AgentBox container pool over them from the
controller's event loop (``agentbox.applications.container_pool``) with its
:class:`~agentbox.applications.container_pool.StockContainerHooks`, and gives
the rollout workers its URL and token. The service's Monarch client hook keeps failures of
the AgentBox procs from ending the job and passes other failures on to the
hooks installed before.

The standalone mode (mode A) needs no actor system subclass: rollout workers
connect to a separately started service through its service file.

Select this one with ``Controller.Config.actor_system =
ColocatedActorSystem.Config(...)`` and use
:class:`rl.titan_rl.worker.AgentBoxVerifiersRolloutWorker` as the rollout
worker. Requires TitanRL (``torchtitan``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, replace
from typing import Any

from agentbox.actors.machine import Machine
from agentbox.applications.container_pool import (
    ContainerPoolConfig,
    ContainerPoolHandle,
    start_container_pool,
    StockContainerHooks,
)
from rl.titan_rl.wiring import AGENTBOX_PROCS, host_slices, unique_by_identity
from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker
from torchtitan.rl.actors.monarch.provisioning import HostMeshes
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker


logger = logging.getLogger(__name__)

_SERVICE_SHUTDOWN_TIMEOUT = 600.0
_MACHINE_TIMEOUT = 300.0
_LAG_REPORT_INTERVAL = 300.0


async def _report_loop_lag() -> None:
    """Log how late the controller's event loop runs (it also serves the containers)."""
    loop = asyncio.get_running_loop()
    worst, reported = 0.0, loop.time()
    while True:
        before = loop.time()
        await asyncio.sleep(1.0)
        worst = max(worst, loop.time() - before - 1.0)
        if loop.time() - reported > _LAG_REPORT_INTERVAL:
            logger.info("controller event loop: worst lag %.3f s", worst)
            worst, reported = 0.0, loop.time()


class ColocatedActorSystem(MonarchActorSystem):
    """``MonarchActorSystem`` plus a colocated AgentBox service; see the module."""

    @dataclass(kw_only=True, slots=True)
    class Config(MonarchActorSystem.Config):
        sif_dir: str = ""
        """Root of the task SIFs (see ``examples/rl/README.md``; required)."""

        require_sif: bool = True
        private_network: bool = True
        trainer_hosts: bool = False
        """Also run containers on the trainer's hosts (when they aren't
        generator hosts too): more hosts, so fewer containers on each and more in
        flight. Off by default: containers there share the trainer's CPUs and
        memory, so a runaway container can slow or kill the trainer."""

        container_limits: bool = True
        """Cap each container at its task's CPUs and memory (``StockContainerHooks``'
        ``limits``). The generator hosts must be able to enforce them: Apptainer's
        native limits, or a cgroup v2 subtree delegated to the job's steps (some
        Slurm sites need a setting for that; see ``AGENTBOX_LAUNCHER_ENV``)."""

        memory_factor: float = 1.5
        memory_headroom_gb: float = 4.0
        max_containers_per_host: int = 64
        task_pool_capacity: int | None = None
        install_fault_hook: bool = True
        """Keep failures of AgentBox procs the controller owns from ending the job."""

        def __post_init__(self) -> None:
            MonarchActorSystem.Config.__post_init__(self)
            if self.require_sif and not self.sif_dir:
                raise ValueError(
                    "ColocatedActorSystem needs sif_dir (AGENTBOX_SIF_DIR)"
                )

    def __init__(self, config: Config, *, host_meshes: HostMeshes | None = None):
        super().__init__(config, host_meshes=host_meshes)
        self.config: ColocatedActorSystem.Config = config
        self._agentbox_meshes: list[Any] = []
        self._machines: list[Machine] = []
        self._service: ContainerPoolHandle | None = None
        self._lag_task: asyncio.Task[None] | None = None

    def _agentbox_host_meshes(self) -> list[Any]:
        """Each generator host once (and the trainer's, with ``trainer_hosts``),
        or this host in a single-host run."""
        if self._host_meshes is None:
            from monarch.actor import this_host

            return [this_host()]
        meshes = list(self._host_meshes.generators)
        if self.config.trainer_hosts:
            meshes.append(self._host_meshes.trainer)
        return unique_by_identity(meshes)

    async def _machines_on(self, slices: list[Any], capacity: int) -> list[Machine]:
        """A Machine per host; hosts that fail are logged and left out."""
        results = await asyncio.gather(
            *(
                asyncio.wait_for(
                    Machine.acreate(procs, task_pool_capacity=capacity),
                    _MACHINE_TIMEOUT,
                )
                for procs in slices
            ),
            return_exceptions=True,
        )
        machines = []
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("an AgentBox host failed to start: %s", result)
            else:
                machines.append(result)
        return machines

    async def spawn_rollout_workers(
        self,
        config: BaseRolloutWorker.Config,
        *,
        num_workers: int,
        num_threads: int,
    ) -> Any:
        if not isinstance(config, AgentBoxVerifiersRolloutWorker.Config):
            raise TypeError(
                "ColocatedActorSystem needs AgentBoxVerifiersRolloutWorker.Config as "
                f"the rollout worker config, got {type(config).__name__}"
            )
        c = self.config
        service_config = ContainerPoolConfig(
            max_containers_per_host=c.max_containers_per_host,
            task_pool_capacity=c.task_pool_capacity,
        )
        provisioner = StockContainerHooks(
            sif_dir=c.sif_dir or None,
            require_sif=c.require_sif,
            private_network=c.private_network,
            limits=c.container_limits,
            memory_factor=c.memory_factor,
            memory_headroom_gb=c.memory_headroom_gb,
        )
        # The service (and its fault hook) first, so a failing AgentBox proc
        # can't end the job while the hosts come up.
        self._service = await start_container_pool(
            provision_hooks=provisioner,
            config=service_config,
            install_fault_hook=c.install_fault_hook,
        )
        self._agentbox_meshes = [
            host_mesh.spawn_procs(per_host={"procs": 1}, name=f"{AGENTBOX_PROCS}_{i}")
            for i, host_mesh in enumerate(self._agentbox_host_meshes())
        ]
        self._machines = await self._machines_on(
            host_slices(self._agentbox_meshes),
            service_config.effective_task_pool_capacity,
        )
        results = await asyncio.gather(
            *(self._service.aadd_machine(machine) for machine in self._machines),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("an AgentBox host was left out: %s", result)
        status = self._service.status()
        if not status.hosts:
            raise RuntimeError("no AgentBox host came up")
        logger.info(
            "AgentBox service on %d hosts, %d slots, at %s",
            len(status.hosts),
            status.total,
            self._service.url,
        )
        self._lag_task = asyncio.get_running_loop().create_task(_report_loop_lag())
        worker_config = replace(
            config, service_url=self._service.url, service_token=self._service.token
        )
        return await super().spawn_rollout_workers(
            worker_config, num_workers=num_workers, num_threads=num_threads
        )

    async def stop_rollout_workers(self) -> None:
        """Stop the rollout workers, the service (and its containers), then procs."""
        try:
            await super().stop_rollout_workers()
        finally:
            await self._stop_agentbox()

    async def _stop_agentbox(self) -> None:
        if self._lag_task is not None:
            self._lag_task.cancel()
            self._lag_task = None
        service, self._service = self._service, None
        try:
            if service is not None:
                started = time.monotonic()
                try:
                    await asyncio.wait_for(
                        service.ashutdown(), _SERVICE_SHUTDOWN_TIMEOUT
                    )
                except Exception:
                    logger.exception("shutting down the AgentBox service failed")
                logger.info(
                    "AgentBox service stopped in %.0f s", time.monotonic() - started
                )
        finally:  # even if cancelled: release the Machines, then stop the procs
            machines, self._machines = self._machines, []
            for machine in machines:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(machine.arelease(), 60)
            meshes, self._agentbox_meshes = self._agentbox_meshes, []
            for mesh in meshes:
                try:
                    await mesh.stop()
                except Exception:
                    logger.exception("stopping AgentBox procs failed")

    async def stop(self) -> None:
        try:
            await self.stop_rollout_workers()
        finally:
            await super().stop()
