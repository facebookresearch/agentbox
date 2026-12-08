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


"""Where the next container goes: host budgets and spreading groups."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from agentbox.service._types import ContainerSpec, ServiceConfig


@dataclass
class _HostLoad:
    containers: int = 0
    cpus: float = 0.0
    memory_gb: float = 0.0
    groups: Counter[str] = field(default_factory=Counter)
    live: bool = True


class Placement:
    """Book-keeping of what runs where; pure, so the service can test it alone."""

    def __init__(self, config: ServiceConfig) -> None:
        self._config = config
        self._hosts: dict[str, _HostLoad] = {}

    def add_host(self, key: str, *, live: bool = True) -> None:
        """Track a host; a host that isn't live yet gets no containers."""
        self._hosts[key] = _HostLoad(live=live)

    def mark_dead(self, key: str) -> None:
        if key in self._hosts:
            self._hosts[key] = _HostLoad(live=False)

    def is_live(self, key: str) -> bool:
        load = self._hosts.get(key)
        return load is not None and load.live

    @property
    def num_hosts(self) -> int:
        return len(self._hosts)

    @property
    def num_live(self) -> int:
        return sum(load.live for load in self._hosts.values())

    def dead_fraction(self) -> float:
        if not self._hosts:
            return 0.0
        return 1.0 - self.num_live / len(self._hosts)

    def containers(self, key: str) -> int:
        load = self._hosts.get(key)
        return load.containers if load is not None else 0

    def total_slots(self) -> int:
        return self._config.max_containers_per_host * self.num_live

    def in_use(self) -> int:
        return sum(load.containers for load in self._hosts.values() if load.live)

    def _fits(self, load: _HostLoad, spec: ContainerSpec) -> bool:
        config = self._config
        if load.containers >= config.max_containers_per_host:
            return False
        if config.max_cpus_per_host is not None and spec.cpus is not None:
            # A container larger than the budget still runs alone on a host.
            if load.containers and load.cpus + spec.cpus > config.max_cpus_per_host:
                return False
        if config.max_memory_gb_per_host is not None and spec.memory_gb is not None:
            if (
                load.containers
                and load.memory_gb + spec.memory_gb > config.max_memory_gb_per_host
            ):
                return False
        return True

    def pick(self, spec: ContainerSpec) -> str | None:
        """Return the best live host for *spec*, or ``None`` if none fits now."""
        group = spec.group_key
        candidates = [
            (load.groups[group] if group is not None else 0, load.containers, key)
            for key, load in self._hosts.items()
            if load.live and self._fits(load, spec)
        ]
        if not candidates:
            return None
        return min(candidates)[2]

    def reserve(self, key: str, spec: ContainerSpec) -> None:
        load = self._hosts[key]
        load.containers += 1
        load.cpus += spec.cpus or 0.0
        load.memory_gb += spec.memory_gb or 0.0
        if spec.group_key is not None:
            load.groups[spec.group_key] += 1

    def release(self, key: str, spec: ContainerSpec) -> None:
        load = self._hosts.get(key)
        if load is None or not load.live:
            return
        load.containers = max(0, load.containers - 1)
        load.cpus = max(0.0, load.cpus - (spec.cpus or 0.0))
        load.memory_gb = max(0.0, load.memory_gb - (spec.memory_gb or 0.0))
        if spec.group_key is not None:
            load.groups[spec.group_key] -= 1
            if load.groups[spec.group_key] <= 0:
                del load.groups[spec.group_key]
