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


"""Colocated AgentBox for TitanRL: a container pool on the RL job's own hosts.

In TitanRL, the actor system holds the job's hosts and starts and stops the
rollout workers, so a colocated pool has to come from it.
:class:`ColocatedActorSystem` starts the pool before the rollout workers, on the
generator hosts (and, with ``trainer_hosts``, the trainer's), gives the workers
its URL and token, and stops it after them. The pool runs on the controller's
event loop, with one AgentBox proc per host and
:class:`~agentbox.applications.container_pool.StockContainerHooks`. A standalone
pool needs none of this: rollout workers find it through its service file.

Select it with ``Controller.Config.actor_system = ColocatedActorSystem.Config(...)``
and :class:`rl.titan_rl.worker.AgentBoxVerifiersRolloutWorker` as the rollout
worker. Requires TitanRL (``torchtitan``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import resource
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
from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker
from torchtitan.rl.actors.monarch.provisioning import HostMeshes
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker


logger = logging.getLogger(__name__)

#: Name of the AgentBox proc meshes; ``agentbox_``-prefixed, so AgentBox's
#: failure filters (``is_agentbox_failure``) recognize them.
AGENTBOX_PROCS = "agentbox_procs_titanrl"

_SERVICE_SHUTDOWN_TIMEOUT = 600.0
# The pool's own budget for stopping containers and hosts, within the timeout
# above; the rest is for closing its HTTP server.
_SERVICE_SHUTDOWN_BUDGET = 540.0
_MACHINE_TIMEOUT = 300.0
_OPEN_FILE_LIMIT = 65536


def _raise_open_file_limit() -> int:
    """Raise this process's soft open-file limit toward the hard one, as the pool's
    ``serve`` does: the pool serves on this process, and every in-flight request
    holds a socket (a common default of 1024 is below the recipe's 1248 slots)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = (
        _OPEN_FILE_LIMIT
        if hard == resource.RLIM_INFINITY
        else min(hard, _OPEN_FILE_LIMIT)
    )
    if soft < wanted:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
            soft = wanted
    return soft


class ColocatedActorSystem(MonarchActorSystem):
    """``MonarchActorSystem`` plus a colocated container pool; see the module."""

    @dataclass(kw_only=True, slots=True)
    class Config(MonarchActorSystem.Config):
        sif_dir: str = ""
        """Root of the task SIFs (``StockContainerHooks.sif_path``); empty: pull each
        task's ``docker://`` image on the hosts."""

        private_network: bool = True
        trainer_hosts: bool = False
        """Also run containers on the trainer's hosts (when they aren't
        generator hosts too): more hosts, so fewer containers on each and more in
        flight. Off by default: containers there share the trainer's CPUs and
        memory. ``container_limits`` caps each container's CPUs and memory but not
        its processes, so a runaway container can still slow or kill the trainer."""

        container_limits: bool = True
        """Cap each container at its task's CPUs and memory (``StockContainerHooks``'
        ``limits``). The container hosts must be able to enforce them: in a Slurm
        job, a cgroup v2 subtree delegated to the job's steps (some Slurm sites need
        a setting for that; see ``AGENTBOX_LAUNCHER_ENV``); elsewhere, Apptainer's
        native limits."""

        memory_factor: float = 1.5
        """With ``container_limits``: memory cap as a multiple of the task's declared
        memory (``StockContainerHooks``' ``memory_factor``)."""

        memory_headroom_gb: float = 4.0
        """With ``container_limits``: memory added to the cap for the agent's harness
        and its installs, which run in the container too and spike by GBs
        (``StockContainerHooks``' ``memory_headroom_gb``)."""

        max_containers_per_host: int = 64
        """Containers (starting or running) per host."""
        task_pool_capacity: int | None = None
        install_fault_hook: bool = True
        """Keep failures of AgentBox procs the controller owns from ending the job."""

    def __init__(self, config: Config, *, host_meshes: HostMeshes | None = None):
        super().__init__(config, host_meshes=host_meshes)
        self.config: ColocatedActorSystem.Config = config
        self._agentbox_meshes: list[Any] = []
        self._machines: list[Machine] = []
        self._service: ContainerPoolHandle | None = None

    def _agentbox_host_meshes(self) -> list[Any]:
        """Each generator host once (and the trainer's, with ``trainer_hosts``),
        or this host in a single-host run."""
        if self._host_meshes is None:
            from monarch.actor import this_host

            return [this_host()]
        meshes = list(self._host_meshes.generators)
        if self.config.trainer_hosts:
            meshes.append(self._host_meshes.trainer)
        # Generators that share a node share its HostMesh: each node once.
        return list({id(mesh): mesh for mesh in meshes}.values())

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
            private_network=c.private_network,
            limits=c.container_limits,
            memory_factor=c.memory_factor,
            memory_headroom_gb=c.memory_headroom_gb,
        )
        logger.info("open file limit: %d", _raise_open_file_limit())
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
        # One single-proc slice per host (one proc per host above).
        flat = [mesh.flatten("rank") for mesh in self._agentbox_meshes]
        self._machines = await self._machines_on(
            [procs.slice(rank=r) for procs in flat for r in range(procs.size())],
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
            "AgentBox container pool on %d hosts, %d slots, at %s",
            len(status.hosts),
            status.total,
            self._service.url,
        )
        worker_config = replace(
            config, service_url=self._service.url, service_token=self._service.token
        )
        return await super().spawn_rollout_workers(
            worker_config, num_workers=num_workers, num_threads=num_threads
        )

    async def stop_rollout_workers(self) -> None:
        """Stop the rollout workers, the pool (and its containers), then procs."""
        try:
            await super().stop_rollout_workers()
        finally:
            await self._stop_agentbox()

    async def _stop_agentbox(self) -> None:
        service, self._service = self._service, None
        try:
            if service is not None:
                started = time.monotonic()
                try:
                    await asyncio.wait_for(
                        service.ashutdown(_SERVICE_SHUTDOWN_BUDGET),
                        _SERVICE_SHUTDOWN_TIMEOUT,
                    )
                except Exception:
                    logger.exception("shutting down the AgentBox container pool failed")
                else:
                    logger.info(
                        "AgentBox container pool stopped in %.0f s",
                        time.monotonic() - started,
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
