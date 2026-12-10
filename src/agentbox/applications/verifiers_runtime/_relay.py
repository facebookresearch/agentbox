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

"""Verifiers 0.5.0's in-box relay connects through the box's proxy.

Verifiers 0.5.0 starts a relay in every remote box: the harness calls the relay
on the box's ``127.0.0.1``, and the relay forwards to the interception server.
The relay is a program Verifiers uploads into the box (``RELAY_SOURCE``, its
``server.py``), and it opens its upstream connections with plain
``http.client``, which ignores ``HTTP(S)_PROXY``: in a box with a private
network, whose only way out is its proxy, it can't reach the server.

:func:`install` swaps ``RELAY_SOURCE`` for a copy with a wrapper around its
``Config.connection``: when ``HTTP(S)_PROXY`` applies to the upstream (and
``NO_PROXY`` doesn't), the connection goes to the proxy and tunnels to the
upstream with ``CONNECT``; otherwise it is the stock one. That is what the
relay would do if it honored the proxy variables, so the swap applies to every
relay in the process, not only on AgentBox boxes.

With the relay running, an agent's ``pkill -f python`` also kills the relay,
and Verifiers then records the harness's death as the relay's failure ("the
relay exited", a ``RelayError``) rather than a ``HarnessError``.
:func:`install` keeps the harness's error in that case; a relay that gave up
on a request (``upstream unreachable ...``) is still reported.

``AgentBoxBackend.__init__`` installs it, so it is in place before any rollout
on an AgentBox box creates its relay.
"""

from __future__ import annotations

import functools
import importlib.metadata
import logging
from typing import Any

logger = logging.getLogger(__name__)

# The Verifiers version the patch was checked against.
CHECKED_VERSION = "0.5.0"

MARKER = "# --- agentbox: connect upstream through the box's proxy ---"

# The patch goes right before the relay program's entry point, after its
# Config class.
_ANCHOR = '\nif __name__ == "__main__":\n'

# Appended to the relay program, which runs in the box with the box's
# environment.
_WRAPPER = (
    MARKER
    + '''
# HTTP(S)_PROXY and NO_PROXY, as urllib reads them; CONNECT through the proxy.
import urllib.request as _agentbox_urllib
from urllib.parse import urlsplit as _agentbox_urlsplit


class _AgentBoxTunnel:
    """Names the proxy in connection errors; still OSError, which the relay
    retries."""

    agentbox_proxy = ""

    def connect(self):
        try:
            super().connect()
        except OSError as error:
            raise OSError(f"via proxy {self.agentbox_proxy}: {error}") from error


class _AgentBoxHTTPTunnel(_AgentBoxTunnel, http.client.HTTPConnection):
    pass


class _AgentBoxHTTPSTunnel(_AgentBoxTunnel, http.client.HTTPSConnection):
    pass


def _agentbox_proxy_for(scheme, host):
    """The proxy (host, port) for an upstream, or None to connect directly."""
    proxies = _agentbox_urllib.getproxies_environment()
    url = proxies.get(scheme)
    if not url or _agentbox_urllib.proxy_bypass_environment(host, proxies):
        return None
    parts = _agentbox_urlsplit(url if "://" in url else f"http://{url}")
    if parts.scheme != "http" or not parts.hostname or parts.username:
        raise OSError(f"unsupported {scheme} proxy {url!r}: use http://host:port")
    return parts.hostname, parts.port or 80


_agentbox_stock_connection = Config.connection


def _agentbox_connection(self):
    connection = _agentbox_stock_connection(self)
    proxy = _agentbox_proxy_for(self.scheme, self.host)
    if proxy is None:
        return connection
    https = isinstance(connection, http.client.HTTPSConnection)
    connection.set_tunnel(self.host, self.port or connection.default_port)
    connection.host, connection.port = proxy
    connection.__class__ = _AgentBoxHTTPSTunnel if https else _AgentBoxHTTPTunnel
    connection.agentbox_proxy = f"{proxy[0]}:{proxy[1]}"
    return connection


Config.connection = _agentbox_connection
'''
)

_RELAY_EXITED = "the relay exited"


def patched_source(source: str) -> str:
    """Return the relay program *source* with the proxy wrapper; unchanged if
    it already has it."""
    if MARKER in source:
        return source
    if source.count(_ANCHOR) != 1 or "    def connection(self)" not in source:
        raise RuntimeError(
            "Verifiers' relay program changed (no single entry point or "
            "Config.connection); agentbox's relay patch "
            "(agentbox.applications.verifiers_runtime._relay) needs updating"
        )
    return source.replace(_ANCHOR, "\n\n" + _WRAPPER + _ANCHOR, 1)


def install() -> None:
    """Swap in the patched relay program and keep the harness's error when the
    relay just died with it; idempotent. Does nothing on a Verifiers without
    the relay (before 0.5.0)."""
    try:
        from verifiers.v1.interception import relay
    except ImportError:
        return
    if MARKER not in relay.RELAY_SOURCE:
        version = importlib.metadata.version("verifiers")
        if version != CHECKED_VERSION:
            logger.warning(
                "Patching Verifiers' in-box relay to use HTTP(S)_PROXY; checked "
                "against Verifiers %s, not %s",
                CHECKED_VERSION,
                version,
            )
        relay.RELAY_SOURCE = patched_source(relay.RELAY_SOURCE)
        logger.info("Verifiers' in-box relay connects through HTTP(S)_PROXY")
    failure = relay.Relay.failure
    if getattr(failure, "agentbox_keeps_harness_error", False):
        return

    @functools.wraps(failure)
    async def keep_harness_error(self: Any) -> Any:
        error = await failure(self)
        # Only "the relay exited", no request it gave up on: the harness died
        # with it (an agent's pkill), so let the harness's own error stand.
        if error is not None and str(error) == _RELAY_EXITED:
            return None
        return error

    keep_harness_error.agentbox_keeps_harness_error = True  # type: ignore[attr-defined]
    relay.Relay.failure = keep_harness_error  # type: ignore[method-assign]
