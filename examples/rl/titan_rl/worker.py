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


"""A TitanRL Verifiers rollout worker leasing containers from a container pool.

TitanRL's ``VerifiersRolloutWorker`` runs one Verifiers env per rollout worker
process; with ``AgentBoxRuntimeConfig`` as the agent's runtime, every rollout
leases a container from an AgentBox container pool
(``agentbox.applications.container_pool``).
This subclass adds what that needs:

* **The pool.** Its URL and token come from the actor system (colocated) or
  from the service file a standalone pool writes.
  ``setup_async`` puts them in the process environment, where the runtime
  backend finds them, and connects. The worker owns no AgentBox actors; on
  close it releases the containers its rollouts left.
* **Interception.** Containers call the model through Verifiers' interception
  server in this process. Verifiers' default binds on loopback, which containers
  on other hosts (or in their own network namespace) can't reach; this worker
  runs one server on ``0.0.0.0:<interception_base_port + rank>`` (workers on one
  host need different ports), and containers call this host's routable address.

Requires TitanRL (``torchtitan``) and Verifiers 0.5.0, which are not AgentBox
dependencies.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, replace
from typing import Any

from agentbox.applications import verifiers_runtime
from agentbox.applications.container_pool import (
    POOL_FILE_ENV,
    POOL_TOKEN_ENV,
    POOL_URL_ENV,
)
from torchtitan.rl.examples.verifiers.rollouter import VerifiersRolloutWorker
from verifiers.v1.configs.interception import (
    CustomTunnelConfig,
    InterceptionServerConfig,
)


logger = logging.getLogger(__name__)

_HOST_POLL_INTERVAL = 10.0


async def _await_hosts(client: Any, deadline: float) -> Any:
    """The pool's status once it has a host; ``RuntimeError`` at *deadline*
    (``time.monotonic()``). A standalone pool writes its service file before its
    workers, separate Slurm jobs, join."""
    while not (status := await client.astatus()).hosts:
        left = deadline - time.monotonic()
        if left <= 0:
            raise RuntimeError(
                "the AgentBox container pool has no hosts yet; its workers may "
                "still be queued (raise service_wait to wait longer)"
            )
        await asyncio.sleep(min(_HOST_POLL_INTERVAL, left))
    return status


def _current_worker_rank() -> int:
    """This rollout worker's rank in the rollout worker mesh."""
    from monarch.actor import current_rank

    return int(current_rank().rank)


def _routable_host() -> str:
    from agentbox.port_server import routable_ipv4

    return str(routable_ipv4())


class AgentBoxVerifiersRolloutWorker(VerifiersRolloutWorker):
    """``VerifiersRolloutWorker`` leasing containers from an AgentBox container pool."""

    @dataclass(kw_only=True, slots=True)
    class Config(VerifiersRolloutWorker.Config):
        interception_base_port: int = 30100
        """Worker rank ``r`` binds its interception server on this port plus ``r``
        (below Linux's ephemeral port range, so nothing else takes it first).
        Containers call the model there, so the container hosts must reach these
        ports on the rollout workers' hosts (in standalone mode, across the cluster
        network)."""

        interception_host: str | None = None
        """Address containers use to reach this worker; default: its routable IPv4."""

        service_url: str | None = None
        """URL of a colocated pool, set by ``ColocatedActorSystem``."""

        service_token: str | None = None
        """Token of that pool. Not serialized."""

        service_file: str | None = None
        """Service file a standalone container pool's ``serve`` writes."""

        service_wait: float = 1800.0
        """Seconds to wait for the pool and its first host, e.g. while its workers
        start."""

        def to_dict(self) -> dict[str, Any]:
            data: dict[str, Any] = VerifiersRolloutWorker.Config.to_dict(self)
            data.update(
                interception_base_port=self.interception_base_port,
                interception_host=self.interception_host,
                service_url=self.service_url,
                service_file=self.service_file,
                service_wait=self.service_wait,
            )
            return data

    def __init__(self, config: Config) -> None:
        # The base class loads the Verifiers env in __init__, so the interception
        # server must be configured before that.
        self._rank = _current_worker_rank()
        host = config.interception_host or _routable_host()
        port = config.interception_base_port + self._rank
        interception = InterceptionServerConfig(
            tunnel=CustomTunnelConfig(url=f"http://{host}:{port}", port=port)
        )
        environment = config.environment.model_copy(
            update={"interception": interception}
        )
        # ``environment`` is a field of TitanRL's Config, which mypy sees only
        # with TitanRL installed.
        config = replace(config, environment=environment)  # type: ignore[call-arg]
        super().__init__(config)
        self._agentbox_config = config

    async def setup_async(self, **kwargs: Any) -> None:
        """Connect to the container pool, then start the Verifiers env."""
        config = self._agentbox_config
        if config.service_url and config.service_token:
            os.environ[POOL_URL_ENV] = config.service_url
            os.environ[POOL_TOKEN_ENV] = config.service_token
        elif config.service_file:
            os.environ.pop(POOL_URL_ENV, None)
            os.environ.pop(POOL_TOKEN_ENV, None)
            os.environ[POOL_FILE_ENV] = config.service_file
        elif not os.environ.get(POOL_FILE_ENV):
            raise RuntimeError(
                "no AgentBox container pool: set service_file (standalone pool) "
                "or use ColocatedActorSystem"
            )
        # A client cached on this loop may be for another pool: build one from the above.
        deadline = time.monotonic() + config.service_wait
        await verifiers_runtime.aclose_client()
        client = await verifiers_runtime.get_client(config.service_wait)
        status = await _await_hosts(client, deadline)
        logger.info(
            "rollout worker %d: AgentBox container pool with %d hosts, %d slots",
            self._rank,
            len(status.hosts),
            status.total,
        )
        await super().setup_async(**kwargs)

    async def close(self) -> None:
        """Cancel rollouts (releasing their containers), then release leftovers."""
        try:
            await super().close()
        finally:
            try:
                client = verifiers_runtime.cached_client()
                if client is not None:
                    await client.arelease_all()
            except Exception:
                logger.warning(
                    "releasing leftover AgentBox containers failed", exc_info=True
                )
            await verifiers_runtime.aclose_client()
