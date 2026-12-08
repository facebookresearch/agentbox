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


"""Plain data shared by the container service and its clients."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from agentbox.actors.container import ApptainerOptions


@dataclass(frozen=True)
class ContainerSpec:
    """What container to start; see :meth:`AgentBoxClient.aacquire_container`.

    Args:
        image: A SIF path, a ``docker://`` reference, or a name the service's
            hooks resolve (e.g. to a prebuilt SIF for the host's architecture).
        options: Apptainer options for the container.
        env: Environment variables of the container instance.
        group_key: Containers with the same key are spread across hosts.
        cpus: CPUs the container needs; counted against the service's
            per-host CPU budget and available to hooks (e.g. for cgroup caps).
        memory_gb: Memory the container needs, likewise.
        workdir: Default working directory for commands; hooks may set it.
        labels: Free-form hints for the service's hooks.
        start_timeout: Seconds to wait for the container to start.
        max_age: Seconds after which the service stops the container;
            ``None`` uses the service's default.
    """

    image: str
    options: ApptainerOptions | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    group_key: str | None = None
    cpus: float | None = None
    memory_gb: float | None = None
    workdir: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    start_timeout: float | None = None
    max_age: float | None = None

    def __post_init__(self) -> None:
        if not self.image:
            raise ValueError("ContainerSpec.image is empty")
        for name in ("cpus", "memory_gb", "start_timeout", "max_age"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"ContainerSpec.{name} must be positive, got {value}")


@dataclass
class ServiceConfig:
    """Limits and defaults of a container service.

    Args:
        max_containers_per_host: Live containers per host.
        max_cpus_per_host: Sum of ``ContainerSpec.cpus`` per host; ``None``
            doesn't limit it.
        max_memory_gb_per_host: Sum of ``ContainerSpec.memory_gb`` per host;
            ``None`` doesn't limit it.
        task_pool_capacity: Concurrent commands per host, counting the
            service's own commands; ``None`` uses
            ``2 * max_containers_per_host + 8``. A long-running command (such
            as an agent harness) holds its slot until it exits.
        max_dead_fraction: When more than this fraction of the hosts the
            service has had are dead, acquires fail.
        default_max_age: ``max_age`` for specs that don't set one.
        instance_prefix: Prefix of the Apptainer instance names; the default
            is unique per service, so leftovers can be found and stopped.
    """

    max_containers_per_host: int = 16
    max_cpus_per_host: float | None = None
    max_memory_gb_per_host: float | None = None
    task_pool_capacity: int | None = None
    max_dead_fraction: float = 0.5
    default_max_age: float | None = None
    instance_prefix: str | None = None

    def __post_init__(self) -> None:
        if self.max_containers_per_host < 1:
            raise ValueError("max_containers_per_host must be at least 1")
        if not 0 < self.max_dead_fraction <= 1:
            raise ValueError("max_dead_fraction must be in (0, 1]")
        if self.task_pool_capacity is not None and self.task_pool_capacity < 1:
            raise ValueError("task_pool_capacity must be at least 1")

    @property
    def effective_task_pool_capacity(self) -> int:
        """``task_pool_capacity``, or its default."""
        if self.task_pool_capacity is not None:
            return self.task_pool_capacity
        return 2 * self.max_containers_per_host + 8


@dataclass(frozen=True)
class HostStatus:
    """One host of a container service."""

    hostname: str
    live: bool
    containers: int


@dataclass(frozen=True)
class ServiceStatus:
    """A snapshot of a container service.

    Attributes:
        total: Container slots on live hosts.
        in_use: Containers starting or running.
        available: ``total - in_use``.
        hosts: Every host the service has had, by host key.
        waiting: Acquires waiting for capacity.
        requests: Requests served so far.
        idle_seconds: Seconds since the last request; ``None`` before the first.
        shutting_down: The service was asked to shut down.
    """

    total: int
    in_use: int
    available: int
    hosts: Mapping[str, HostStatus]
    waiting: int
    requests: int
    idle_seconds: float | None
    shutting_down: bool = False
