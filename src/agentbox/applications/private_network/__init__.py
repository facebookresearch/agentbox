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


"""Private networks for AgentBox containers: their own ports and ``localhost``,
with internet access through a forward proxy on the worker host.

See ``README.md`` in this directory.
"""

from agentbox.applications.private_network._network import PrivateNetwork
from agentbox.applications.private_network._pasta import PastaNetwork

__all__ = ["PastaNetwork", "PrivateNetwork"]
