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


"""A container pool: lease AgentBox containers to any process over a REST API.

One process runs the pool's service (``python -m
agentbox.applications.container_pool serve``, or :func:`start_container_pool`
from a Monarch program); any process with its URL and token leases containers
through :class:`ContainerPoolClient` and runs commands in them through
:class:`ContainerRef`. See ``README.md`` in this directory.

Importing the client side doesn't load the server side (Monarch actors, the
HTTP server): ``ContainerPlan``, ``ContainerPoolHandle``, ``ProvisionHooks``,
``StockSandboxHooks`` and ``start_container_pool`` load on first use.
"""

from typing import Any, TYPE_CHECKING

from agentbox.applications.container_pool._types import (
    AcquireTimeoutError,
    ContainerFileError,
    ContainerPoolConfig,
    ContainerPoolError,
    ContainerPoolStatus,
    ContainerSpec,
    ContainerStartError,
    ContainerUnavailableError,
    HostStatus,
    PoolUnavailableError,
)
from agentbox.applications.container_pool.client import (
    ContainerPoolClient,
    ContainerRef,
    POOL_FILE_ENV,
    POOL_TOKEN_ENV,
    POOL_URL_ENV,
)

if TYPE_CHECKING:
    from agentbox.applications.container_pool._service import (
        ContainerPlan,
        ProvisionHooks,
    )
    from agentbox.applications.container_pool._stock_hooks import StockSandboxHooks
    from agentbox.applications.container_pool.server import (
        ContainerPoolHandle,
        start_container_pool,
    )

_SERVER_SIDE = {
    "ContainerPlan": "_service",
    "ProvisionHooks": "_service",
    "StockSandboxHooks": "_stock_hooks",
    "ContainerPoolHandle": "server",
    "start_container_pool": "server",
}


def __getattr__(name: str) -> Any:
    if name in _SERVER_SIDE:
        import importlib

        module = importlib.import_module(f"{__name__}.{_SERVER_SIDE[name]}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AcquireTimeoutError",
    "ContainerFileError",
    "ContainerPlan",
    "ContainerPoolClient",
    "ContainerPoolConfig",
    "ContainerPoolError",
    "ContainerPoolHandle",
    "ContainerPoolStatus",
    "ContainerRef",
    "ContainerSpec",
    "ContainerStartError",
    "ContainerUnavailableError",
    "HostStatus",
    "POOL_FILE_ENV",
    "POOL_TOKEN_ENV",
    "POOL_URL_ENV",
    "PoolUnavailableError",
    "ProvisionHooks",
    "start_container_pool",
    "StockSandboxHooks",
]
