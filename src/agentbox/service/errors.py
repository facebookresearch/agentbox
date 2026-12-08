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


"""Errors raised by :class:`~agentbox.service.AgentBoxClient` and container refs.

Every error is picklable from its arguments, so it can cross process
boundaries (Monarch, Ray, ``multiprocessing``) unchanged.
"""

from __future__ import annotations


class ContainerServiceError(RuntimeError):
    """Base class for container service errors."""


class ContainerStartError(ContainerServiceError):
    """A container could not be started (image, hooks, or Apptainer)."""


class ContainerNotFoundError(ContainerServiceError):
    """The service has never seen this container id."""


class ContainerUnavailableError(ContainerServiceError):
    """The container is gone: released, expired, its host died, or the service did."""


class ServiceUnavailableError(ContainerServiceError):
    """The service is gone, unreachable, shutting down, or has no healthy hosts."""


class AcquireTimeoutError(ContainerServiceError, TimeoutError):
    """No host had capacity for a container within the acquire timeout."""
