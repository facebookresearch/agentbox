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


"""Service tokens: Monarch's actor-mesh token plus the versions that must match.

Monarch's token API (``monarch._src.actor.token``) is private in torchmonarch
0.8.1; this module is the only place AgentBox touches it.
"""

from __future__ import annotations

import base64
import json
import logging
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any, TypeVar

from agentbox.service.errors import ServiceUnavailableError

logger = logging.getLogger(__name__)

_PREFIX = "agentbox-service:1:"

T = TypeVar("T")


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _versions() -> dict[str, str]:
    """Versions a client must share with the service (wire format, pickling)."""
    return {
        "torchmonarch": _version("torchmonarch"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def publish(mesh: Any) -> str:
    """Publish an initialized actor mesh and return an AgentBox service token."""
    from monarch._src.actor.token import publish as _publish

    payload = {
        "token": _publish(mesh).token,
        "agentbox": _version("fair-agentbox"),
        **_versions(),
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return _PREFIX + encoded


def decode(token: str) -> str:
    """Return the Monarch token inside *token*; fail fast on a version mismatch."""
    token = token.strip()
    if not token.startswith(_PREFIX):
        raise ServiceUnavailableError("not an AgentBox service token")
    try:
        payload = json.loads(base64.urlsafe_b64decode(token[len(_PREFIX) :]))
        monarch_token = payload["token"]
        if not isinstance(monarch_token, str):
            raise ValueError("no Monarch token")
    except (ValueError, KeyError, TypeError) as error:
        raise ServiceUnavailableError(
            f"malformed AgentBox service token: {error}"
        ) from None
    mismatched = {
        key: (payload.get(key), mine)
        for key, mine in _versions().items()
        if payload.get(key) != mine
    }
    if payload.get("agentbox") != _version("fair-agentbox"):
        logger.warning(
            "AgentBox %s here, %s in the service",
            _version("fair-agentbox"),
            payload.get("agentbox"),
        )
    if mismatched:
        detail = ", ".join(
            f"{k} {v[0]} (service) vs {v[1]} (here)" for k, v in mismatched.items()
        )
        raise ServiceUnavailableError(f"version mismatch with the service: {detail}")
    return monarch_token


def connect(monarch_token: str, cls: type[T], *, timeout: float) -> T:
    """Connect to the published mesh; returns before the join completes."""
    from monarch._src.actor.token import connect as _connect

    mesh: T = _connect(  # type: ignore[type-var]
        monarch_token, cls, name="agentbox_service_client", timeout=timeout
    )
    return mesh
