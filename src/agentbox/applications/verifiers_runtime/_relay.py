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

"""Verifiers 0.5.0's in-container relay connects through the container's proxy.

Verifiers 0.5.0 starts a relay in every remote container: the harness calls the
relay on the container's ``127.0.0.1``, and the relay forwards to the
interception server. The relay is a program Verifiers uploads into the container
(``RELAY_SOURCE``, its ``server.py``), and it opens its upstream connections
with plain ``http.client``, which ignores ``HTTP(S)_PROXY``: in a container with
a private network, whose only way out is its proxy, it can't reach the server.

:func:`install` swaps ``RELAY_SOURCE`` for a copy whose ``Config.connection``
honors ``HTTP(S)_PROXY`` and ``NO_PROXY``: when a proxy applies to the upstream,
the connection goes to the proxy and tunnels to the upstream with ``CONNECT``;
otherwise it is the stock direct connection. The copy is the change we would
propose to Verifiers itself (a ``proxy_for`` helper and the new
``Config.connection``), so it can go once Verifiers has it; like any relay that
honors the proxy variables, it applies to every relay in the process, not only
on AgentBox containers.

With the relay running, an agent's ``pkill -f python`` also kills the relay,
and Verifiers then records the harness's death as the relay's failure ("the
relay exited", a ``RelayError``) rather than a ``HarnessError``.
:func:`install` keeps the harness's error in that case; a relay that gave up
on a request (``upstream unreachable ...``) is still reported.

``AgentBoxBackend.__init__`` installs it, so it is in place before any rollout
on an AgentBox container creates its relay.
"""

from __future__ import annotations

import functools
import importlib.metadata
import logging
from typing import Any

logger = logging.getLogger(__name__)

# The Verifiers version the patch was checked against.
CHECKED_VERSION = "0.5.0"

# The change to the relay program (``server.py``) that would go to Verifiers:
# Config.connection honors HTTP(S)_PROXY and NO_PROXY. Each edit replaces one
# exact piece of the stock program; patched_source applies them.
_IMPORT = (
    "import time\nimport uuid\n",
    "import time\nimport urllib.request\nimport uuid\n",
)

_PROXY_FOR = """def proxy_for(scheme: str, host: str) -> tuple[str, int] | None:
    \"\"\"The proxy (host, port) for an upstream on `host`, from HTTP(S)_PROXY and
    NO_PROXY as urllib reads them; None to connect directly.\"\"\"
    proxies = urllib.request.getproxies_environment()
    url = proxies.get(scheme)
    if not url or urllib.request.proxy_bypass_environment(host, proxies):
        return None
    parts = urlsplit(url if "://" in url else f"http://{url}")
    if parts.scheme != "http" or not parts.hostname or parts.username:
        raise OSError(f"unsupported {scheme} proxy {url!r}: use http://host:port")
    return parts.hostname, parts.port or 80


"""
_CONFIG = ("\n\nclass Config:\n", "\n\n" + _PROXY_FOR + "class Config:\n")

_CONNECTION = (
    """    def connection(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=CONNECT_TIMEOUT_SECONDS,
                context=SSL_CONTEXT,
            )
        return http.client.HTTPConnection(
            self.host, self.port, timeout=CONNECT_TIMEOUT_SECONDS
        )
""",
    """    def connection(self) -> http.client.HTTPConnection:
        proxy = proxy_for(self.scheme, self.host)
        host, port = proxy or (self.host, self.port)
        connection: http.client.HTTPConnection
        if self.scheme == "https":
            connection = http.client.HTTPSConnection(
                host,
                port,
                timeout=CONNECT_TIMEOUT_SECONDS,
                context=SSL_CONTEXT,
            )
        else:
            connection = http.client.HTTPConnection(
                host, port, timeout=CONNECT_TIMEOUT_SECONDS
            )
        if proxy is not None:
            # Through the proxy: CONNECT to the upstream, then talk to it as usual.
            connection.set_tunnel(self.host, self.port or connection.default_port)
        return connection
""",
)

_EDITS = (_IMPORT, _CONFIG, _CONNECTION)

# A patched program has proxy_for; the stock one doesn't.
MARKER = "\ndef proxy_for("

_RELAY_EXITED = "the relay exited"


def patched_source(source: str) -> str:
    """Return the relay program *source* with its upstream connection honoring
    HTTP(S)_PROXY and NO_PROXY; unchanged if it already does."""
    if MARKER in source:
        return source
    for stock, _ in _EDITS:
        if source.count(stock) != 1:
            raise RuntimeError(
                "Verifiers' relay program changed (its imports, Config class or "
                "Config.connection); agentbox's relay patch "
                "(agentbox.applications.verifiers_runtime._relay) needs updating"
            )
    for stock, patched in _EDITS:
        source = source.replace(stock, patched, 1)
    return source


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
                "Patching Verifiers' in-container relay to use HTTP(S)_PROXY; checked "
                "against Verifiers %s, not %s",
                CHECKED_VERSION,
                version,
            )
        relay.RELAY_SOURCE = patched_source(relay.RELAY_SOURCE)
        logger.info("Verifiers' in-container relay connects through HTTP(S)_PROXY")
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
