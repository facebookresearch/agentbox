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


"""A Verifiers runtime whose boxes are containers leased from an AgentBox container pool.

See ``README.md`` in this directory. Needs ``verifiers==0.5.0``.
"""

from agentbox.applications.verifiers_runtime._backend import (
    aclose_client,
    AgentBoxBackend,
    AgentBoxRuntimeConfig,
    cached_client,
    get_client,
)

__all__ = [
    "AgentBoxBackend",
    "AgentBoxRuntimeConfig",
    "aclose_client",
    "cached_client",
    "get_client",
]
