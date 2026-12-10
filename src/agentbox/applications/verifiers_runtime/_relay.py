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

"""Rollouts on AgentBox boxes behind a proxy skip Verifiers' in-box relay.

Verifiers 0.5.0 starts a relay in every remote box: the harness calls the relay
on the box's ``127.0.0.1``, and the relay forwards to the interception server
with plain ``http.client``, which ignores ``HTTP(S)_PROXY``, the only way out of
a box on a proxy network
(:class:`~agentbox.applications.private_network.PrivateNetwork`). Verifiers has
no setting to turn it off, so :func:`install` replaces
``verifiers.v1.rollout.Relay`` with a factory that gives those rollouts a
:class:`_DirectRoute` instead: the harness then calls the interception server's
URL itself, through the box's proxy, as with Verifiers 0.4.1. Rollouts on other
runtimes keep the relay, and so do AgentBox boxes whose network reaches the
server directly (``ContainerRef.info["network"]`` ``pasta``, ``pasta+proxy`` or
``host``): ``AgentBoxBackend.run_background`` starts it as a detached process.

``AgentBoxBackend.__init__`` installs it, so it is in place before any rollout
on an AgentBox box creates its relay.
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Networks (``ContainerRef.info["network"]``) in which the relay reaches the
# interception server by itself.
_DIRECT = ("pasta", "pasta+proxy", "host")

# The Verifiers version the stand-in was checked against.
CHECKED_VERSION = "0.5.0"
_used: list[bool] = []


class _DirectRoute:
    """Stands in for a rollout's ``Relay``: the harness reaches the interception
    server's URL directly. Implements what ``verifiers.v1.rollout`` uses of its
    relay; duck-typed, not a ``Relay`` subclass, so a use it lacks fails loudly."""

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime
        self.url = ""

    async def installed(self) -> None:
        pass

    async def connect(self, upstream: str, tokens: dict[str, str]) -> str:
        # The rollout's own model secret goes straight to the server: no swap.
        self.url = self._runtime.host_url(upstream)
        return self.url

    async def wait_connected(self) -> None:
        pass

    async def reroute(
        self, upstream: str | None = None, tokens: dict[str, str] | None = None
    ) -> None:
        if upstream is not None and upstream != self.url:
            from verifiers.v1.errors import TunnelError

            raise TunnelError(
                "the interception server moved to a new tunnel; a rollout on an "
                "AgentBox box has no relay to follow it"
            )

    async def failure(self) -> str | None:
        return None

    async def stop(self) -> None:
        pass

    @property
    def state(self) -> dict[str, Any]:
        from verifiers.v1.errors import RelayError

        raise RelayError("AgentBox boxes take no memory snapshots")


def install() -> None:
    """Make rollouts on AgentBox boxes use :class:`_DirectRoute`; idempotent.

    Does nothing on a Verifiers without the relay (before 0.5.0).
    """
    from verifiers.v1 import rollout

    original = getattr(rollout, "Relay", None)
    if original is None or getattr(original, "agentbox_direct_route", False):
        return
    version = importlib.metadata.version("verifiers")
    if version != CHECKED_VERSION:
        logger.warning(
            "AgentBox boxes skip Verifiers' in-box relay; checked against "
            "Verifiers %s, not %s",
            CHECKED_VERSION,
            version,
        )
    from agentbox.applications.verifiers_runtime._backend import AgentBoxBackend

    def relay(runtime: Any, *args: Any, **kwargs: Any) -> Any:
        # Boxes with direct connectivity (pasta, or the host's network) run the
        # relay: it starts as a background process and dials the server itself.
        backend = getattr(runtime, "backend", None)
        ref = backend.ref if isinstance(backend, AgentBoxBackend) else None
        network = ref.info.get("network") if ref is not None else None
        behind_proxy = isinstance(backend, AgentBoxBackend) and network not in _DIRECT
        # Tool server relays (direct=True) and restored relays (running=) need
        # memory snapshots, which AgentBox boxes never take.
        if behind_proxy and not kwargs.get("direct") and kwargs.get("running") is None:
            if not _used:
                _used.append(True)
                logger.info(
                    "Rollouts on AgentBox boxes call the interception server "
                    "directly (no in-box relay)"
                )
            return _DirectRoute(runtime)
        return original(runtime, *args, **kwargs)

    relay.agentbox_direct_route = True  # type: ignore[attr-defined]
    relay.__wrapped__ = original  # type: ignore[attr-defined]
    rollout.Relay = relay  # type: ignore[misc]
