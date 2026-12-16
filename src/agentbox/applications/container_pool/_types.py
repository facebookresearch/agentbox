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


"""Plain data and errors shared by the container pool, its REST API and its clients."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


class ContainerPoolError(RuntimeError):
    """Base class for container pool errors (picklable from their message)."""


class ContainerStartError(ContainerPoolError):
    """A container could not be started (image, provision hooks, or Apptainer)."""


class ContainerUnavailableError(ContainerPoolError):
    """The container is gone (released, stopped by the service, or its host's
    worker died) or unknown."""


class PoolUnavailableError(ContainerPoolError):
    """The service is unreachable, shutting down, or refused the token."""


class AcquireTimeoutError(ContainerPoolError, TimeoutError):
    """No host had room for a container within the acquire timeout."""


class ContainerFileError(ContainerPoolError):
    """Writing or reading a file in the container failed."""


class ContainerFileNotFoundError(ContainerFileError, FileNotFoundError):
    """The file to read doesn't exist in the container."""


def is_number(value: Any) -> bool:
    """A finite JSON number (not a bool)."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def is_str_map(value: Any) -> bool:
    return isinstance(value, Mapping) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )


@dataclass(frozen=True)
class ContainerSpec:
    """What container to start; see :meth:`ContainerPoolClient.aacquire_container`.

    Apptainer options are not part of the spec: the service's provision hooks
    set them.

    Args:
        image: A SIF path, a ``docker://`` reference, or a name the service's
            provision hooks resolve (e.g. to a prebuilt SIF for the host's
            architecture).
        env: Environment variables of the container instance.
        cpus: CPUs the container needs; a hint for the provision hooks
            (without hooks it is ignored: no caps, no placement budgets).
        memory_gb: Memory the container needs in GiB (2^30 bytes, as Docker
            and Verifiers count it), likewise.
        workdir: Default working directory for commands (it must exist in the
            container); the provision hooks may set it.
        labels: Free-form strings for the provision hooks.
        start_timeout: Seconds to wait for the container to start; ``None``
            means 600.
    """

    image: str
    env: Mapping[str, str] = field(default_factory=dict)
    cpus: float | None = None
    memory_gb: float | None = None
    workdir: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    start_timeout: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image:
            raise ValueError("ContainerSpec.image must be a non-empty string")
        if not isinstance(self.workdir, str | None):
            raise ValueError("ContainerSpec.workdir must be a string")
        for name in ("cpus", "memory_gb", "start_timeout"):
            value = getattr(self, name)
            if value is not None and not (is_number(value) and value > 0):
                raise ValueError(
                    f"ContainerSpec.{name} must be positive, got {value!r}"
                )
        for name in ("env", "labels"):
            if not is_str_map(getattr(self, name)):
                raise ValueError(f"ContainerSpec.{name} must map strings to strings")

    def to_json(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["env"] = dict(self.env)
        data["labels"] = dict(self.labels)
        return data

    @classmethod
    def from_json(cls, data: Any) -> ContainerSpec:
        """Build a spec from a JSON object, rejecting unknown fields."""
        if not isinstance(data, dict):
            raise ValueError("the container spec must be a JSON object")
        unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown container spec fields: {', '.join(unknown)}")
        if "image" not in data:
            raise ValueError("the container spec needs an 'image'")
        return cls(**data)


@dataclass
class ContainerPoolConfig:
    """Limits of a container pool.

    Args:
        max_containers_per_host: Containers (starting or running) per host;
            further acquires wait for room.
        task_pool_capacity: Concurrent commands per host, counting the
            service's own; ``None`` uses ``2 * max_containers_per_host + 8``.
            A long-running command holds its slot until it exits. ``serve``
            leases workers with it; callers of ``start_container_pool``
            pass it to the Machines they build.
        max_output_bytes: Command output returned per stream; the rest is
            dropped (and the result says so). It doesn't bound memory: the
            host's worker and the service hold a command's whole output.
        max_request_bytes: Largest request body (file uploads, command input).
    """

    max_containers_per_host: int = 16
    task_pool_capacity: int | None = None
    max_output_bytes: int = 64 * 1024 * 1024
    max_request_bytes: int = 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.max_containers_per_host < 1:
            raise ValueError("max_containers_per_host must be at least 1")
        if self.task_pool_capacity is not None and self.task_pool_capacity < 1:
            raise ValueError("task_pool_capacity must be at least 1")
        if self.max_output_bytes < 1 or self.max_request_bytes < 1:
            raise ValueError("max_output_bytes and max_request_bytes must be positive")

    @property
    def effective_task_pool_capacity(self) -> int:
        """``task_pool_capacity``, or its default."""
        if self.task_pool_capacity is not None:
            return self.task_pool_capacity
        return 2 * self.max_containers_per_host + 8


@dataclass(frozen=True)
class HostStatus:
    """One host of a container pool."""

    hostname: str
    containers: int


@dataclass(frozen=True)
class ContainerPoolStatus:
    """A snapshot of a container pool.

    Hosts whose worker died aren't counted.

    Attributes:
        total: Container slots.
        in_use: Containers holding a slot (starting, running or stopping).
        available: ``total - in_use``.
        hosts: The service's live hosts, by host key.
        waiting: Acquires waiting for room.
    """

    total: int
    in_use: int
    available: int
    hosts: Mapping[str, HostStatus]
    waiting: int

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)  # hosts too (a dict of dataclasses)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ContainerPoolStatus:
        """Build a status from JSON, ignoring fields a newer service may add."""
        names = {f.name for f in dataclasses.fields(cls)}
        known = {k: v for k, v in data.items() if k in names}
        known["hosts"] = {
            key: HostStatus(hostname=host["hostname"], containers=host["containers"])
            for key, host in data.get("hosts", {}).items()
        }
        return cls(**known)
