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


"""Lease AgentBox containers from a shared service.

One process starts a container service (``python -m agentbox.service serve``,
or :func:`start_container_service` from a Monarch program); any process with
its token leases containers through :class:`AgentBoxClient` and runs commands
in them through :class:`ContainerRef`, without touching Monarch. See
``docs/service.md``.
"""

from agentbox.service._types import (
    ContainerSpec,
    HostStatus,
    ServiceConfig,
    ServiceStatus,
)
from agentbox.service.client import (
    AgentBoxClient,
    ContainerRef,
    TOKEN_ENV,
    TOKEN_FILE_ENV,
)
from agentbox.service.errors import (
    AcquireTimeoutError,
    ContainerNotFoundError,
    ContainerServiceError,
    ContainerStartError,
    ContainerUnavailableError,
    ServiceUnavailableError,
)
from agentbox.service.hooks import ContainerHooks, ContainerPlan
from agentbox.service.runner import ContainerServiceHandle, start_container_service

__all__ = [
    "AcquireTimeoutError",
    "AgentBoxClient",
    "ContainerHooks",
    "ContainerNotFoundError",
    "ContainerPlan",
    "ContainerRef",
    "ContainerServiceError",
    "ContainerServiceHandle",
    "ContainerSpec",
    "ContainerStartError",
    "ContainerUnavailableError",
    "HostStatus",
    "ServiceConfig",
    "ServiceStatus",
    "ServiceUnavailableError",
    "TOKEN_ENV",
    "TOKEN_FILE_ENV",
    "start_container_service",
]
