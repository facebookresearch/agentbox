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


"""Wiring between TitanRL's actors and AgentBox that doesn't need TitanRL.

:mod:`rl.titan_rl.worker` and :mod:`rl.titan_rl.actor_system` subclass TitanRL
classes, so they import TitanRL. The decisions they make live here, so they can
be tested without it:

* :func:`host_slices`: one single-proc slice per host of the AgentBox proc
  meshes, the hosts of the colocated container pool.
* :func:`interception_for_rank`: the Verifiers interception server each
  rollout worker runs, reachable from containers on other hosts.
* :func:`unique_by_identity`: TitanRL hands generators that share a node the
  same ``HostMesh`` object; AgentBox procs go on each node once.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any, TypeVar


logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Name of the AgentBox proc meshes; ``agentbox_``-prefixed, so AgentBox's
#: failure filters (``is_agentbox_failure``) recognize them.
AGENTBOX_PROCS = "agentbox_procs_titanrl"


def unique_by_identity(items: Iterable[T]) -> list[T]:
    """Drop repeats of the same object, keeping first-seen order."""
    seen: set[int] = set()
    out: list[T] = []
    for item in items:
        if id(item) not in seen:
            seen.add(id(item))
            out.append(item)
    return out


def host_slices(meshes: Sequence[Any]) -> list[Any]:
    """One single-proc slice per proc of *meshes*.

    The AgentBox meshes have one proc per host (``spawn_procs(per_host={"procs":
    1})``), so that is one slice per host.
    """
    slices: list[Any] = []
    for mesh in meshes:
        flat = mesh.flatten("rank")
        slices += [flat.slice(rank=rank) for rank in range(flat.size())]
    return slices


def interception_for_rank(
    environment: Any, *, host: str, base_port: int, rank: int
) -> Any:
    """Return *environment* with one interception server containers can reach.

    Verifiers' default interception pool binds servers on loopback, which
    containers on other hosts (or in their own network namespace) can't reach. A
    single server with a custom tunnel binds ``0.0.0.0:<port>`` and tells
    containers to call ``http://<host>:<port>``. Rollout workers on one host need
    different ports, so the port is ``base_port + rank``.

    Containers on an AgentBox private network reach this URL through their
    proxy, so the rollout worker's host must be reachable from the AgentBox hosts.
    """
    from verifiers.v1.configs.interception import (
        CustomTunnelConfig,
        InterceptionServerConfig,
    )

    port = base_port + rank
    if not 1 <= port <= 65535:
        raise ValueError(f"interception port {port} out of range")
    interception = InterceptionServerConfig(
        tunnel=CustomTunnelConfig(url=f"http://{host}:{port}", port=port)
    )
    return environment.model_copy(update={"interception": interception})
