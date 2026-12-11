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


"""A TitanRL Verifiers rollout worker whose containers come from an AgentBox service.

TitanRL's ``VerifiersRolloutWorker`` runs one Verifiers env per rollout worker
process; with ``AgentBoxRuntimeConfig`` as the agent's runtime, every rollout
leases a container from an AgentBox container pool
(``agentbox.applications.container_pool``).
This subclass adds what that needs:

* **The service.** Its URL and token come from the service file the standalone
  service writes (or from the actor system, when the service runs inside the
  job). ``setup_async`` puts them in the process environment, where the runtime
  backend finds them, and connects. The worker owns no AgentBox actors; on
  close it releases the containers its rollouts left.
* **Interception.** Containers call the model through Verifiers' interception
  server in this process. It binds ``0.0.0.0:<interception_base_port + rank>``
  and containers call this host's routable address (see
  :func:`rl.titan_rl.wiring.interception_for_rank`).

Requires TitanRL (``torchtitan``) and Verifiers 0.5.0, which are not AgentBox
dependencies.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from typing import Any

from agentbox.applications import verifiers_runtime
from agentbox.applications.container_pool import (
    POOL_FILE_ENV,
    POOL_TOKEN_ENV,
    POOL_URL_ENV,
)
from rl.titan_rl.wiring import interception_for_rank
from torchtitan.rl.examples.verifiers.rollouter import VerifiersRolloutWorker


logger = logging.getLogger(__name__)


def _current_worker_rank() -> int:
    """This rollout worker's rank in the rollout worker mesh."""
    from monarch.actor import current_rank

    return int(current_rank().rank)


def _routable_host() -> str:
    from agentbox.port_server import routable_ipv4

    return str(routable_ipv4())


class AgentBoxVerifiersRolloutWorker(VerifiersRolloutWorker):
    """``VerifiersRolloutWorker`` leasing containers from an AgentBox service."""

    @dataclass(kw_only=True, slots=True)
    class Config(VerifiersRolloutWorker.Config):
        interception_base_port: int = 30100
        """Worker rank ``r`` binds its interception server on this port plus ``r``
        (below Linux's ephemeral port range, so nothing else takes it first)."""

        interception_host: str | None = None
        """Address containers use to reach this worker; default: its routable IPv4."""

        service_url: str | None = None
        """URL of a service started inside this job by its actor system."""

        service_token: str | None = None
        """Token of that service. Not serialized."""

        service_file: str | None = None
        """Service file of a standalone container pool (its ``serve`` command)."""

        service_wait: float = 1800.0
        """Seconds to wait for the service, e.g. while its workers start."""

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
        environment = interception_for_rank(
            config.environment,
            host=config.interception_host or _routable_host(),
            base_port=config.interception_base_port,
            rank=self._rank,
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
                "no AgentBox service: set service_file (the service file of "
                "python -m agentbox.applications.container_pool serve)"
            )
        await verifiers_runtime.aclose_client()
        client = await verifiers_runtime.get_client(config.service_wait)
        status = await client.astatus()
        logger.info(
            "rollout worker %d: AgentBox service with %d hosts, %d slots",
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
