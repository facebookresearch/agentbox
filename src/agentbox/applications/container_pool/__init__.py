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
"""

from agentbox.applications.container_pool._service import ContainerPlan, ProvisionHooks
from agentbox.applications.container_pool._stock_hooks import StockContainerHooks
from agentbox.applications.container_pool._types import (
    AcquireTimeoutError,
    ContainerFileError,
    ContainerFileNotFoundError,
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
from agentbox.applications.container_pool.server import (
    ContainerPoolHandle,
    start_container_pool,
)

__all__ = [
    "AcquireTimeoutError",
    "ContainerFileError",
    "ContainerFileNotFoundError",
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
    "StockContainerHooks",
]
