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

:mod:`rl.titan_rl.worker` subclasses a TitanRL class, so it imports TitanRL.
The decisions it makes live here, so they can be tested without it:

* :func:`interception_for_rank`: the Verifiers interception server each
  rollout worker runs, reachable from containers on other hosts.
"""

from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)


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
