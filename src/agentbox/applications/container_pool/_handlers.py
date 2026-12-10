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


"""The container pool's REST API (aiohttp): routes, auth and JSON errors.

Every request carries ``Authorization: Bearer <token>``. Errors are JSON
``{"error": kind, "message": ...}``; clients dispatch on the kind (listed
below). Clients choose container and command ids (e.g. UUIDs): 1 to 128
letters, digits, ``_``, ``.`` or ``-``, not starting with ``.``. So a request
whose answer is lost can be undone by id.

* ``POST /v1/containers`` ``{"id", "wait_timeout", <ContainerSpec fields>}``:
  201 ``{"id", "hostname", "workdir", "info"}`` once the container has
  started, which can take minutes (it waits up to ``wait_timeout`` s for
  room; ``null`` waits).
* ``DELETE /v1/containers/{id}``: 204, unknown ids too; a container still
  starting is stopped once it has started.
* ``POST /v1/containers/{id}/exec`` ``{"id", "argv", "cwd", "env",
  "input_b64", "timeout"}``: 202; the command runs in the service.
* ``GET /v1/containers/{id}/exec/{exec_id}?wait=S`` (``S`` at most
  :data:`MAX_WAIT`): ``{"done": false}``, or ``{"done": true, "exit_code"
  (null if timed out), "stdout_b64", "stderr_b64", "timed_out",
  "stdout_truncated", "stderr_truncated"}``, kept 4 minutes after it is
  first returned (for retried polls).
* ``DELETE /v1/containers/{id}/exec/{exec_id}``: 204, unknown ids too; kills
  the command and forgets its result.
* ``PUT /v1/containers/{id}/files?path=``: the file's bytes; 204.
* ``GET /v1/containers/{id}/files?path=&max_bytes=``: 200, the file's bytes.
* ``GET /v1/containers/{id}/memory_events``: 200, the counters of the
  container's cgroup ``memory.events`` (e.g. ``{"oom_kill": 1, ...}``; ``{}``
  without CPU or memory limits).
* ``GET /v1/status``: 200, a :class:`ContainerPoolStatus` as JSON.

Command ``env`` adds to the container's environment, and ``cwd`` defaults to
the container's working directory (pass an absolute ``cwd``: a relative one
isn't resolved against it); relative file paths are relative to it, and files
must be regular files.

Errors by kind: ``bad_request`` (400; 413 for a body over
``max_request_bytes``, 404 or 405 for an unknown route or method),
``unauthorized`` (401), ``not_found`` (404: an unknown or released container,
or one whose host's worker died; an unknown, killed or expired command),
``conflict`` (409: an id in use), ``start_failed`` (500), ``acquire_timeout``
(503, ``Retry-After``), ``service_unavailable`` (503: shutting down), ``file``
(400), ``file_not_found`` (404) and ``internal`` (500).
"""

from __future__ import annotations

import base64
import binascii
import hmac
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from agentbox.applications.container_pool._service import ContainerPool, ServiceFailure
from agentbox.applications.container_pool._types import (
    ContainerSpec,
    is_number,
    is_str_map,
)
from aiohttp import web

logger = logging.getLogger(__name__)

# REST error kind -> HTTP status. Clients dispatch on the kind, not the status.
STATUS = {
    "bad_request": 400,
    "unauthorized": 401,
    "not_found": 404,
    "conflict": 409,
    "start_failed": 500,
    "file": 400,
    "file_not_found": 404,
    "internal": 500,
    "acquire_timeout": 503,
    "service_unavailable": 503,
}

MAX_WAIT = 60.0
"""Longest a command poll waits for the command (``?wait=``)."""

_EXEC_FIELDS = {"id", "argv", "cwd", "env", "input_b64", "timeout"}
_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")  # no "." or ".." (paths)

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


def _error(kind: str, message: str, status: int | None = None) -> web.Response:
    response = web.json_response(
        {"error": kind, "message": message}, status=status or STATUS.get(kind, 500)
    )
    if kind == "acquire_timeout":
        response.headers["Retry-After"] = "5"
    return response


def make_app(service: ContainerPool, token: str) -> web.Application:
    """The aiohttp application serving *service*, requiring *token*."""
    expected = f"Bearer {token}".encode()

    @web.middleware
    async def middleware(request: web.Request, handler: Handler) -> web.StreamResponse:
        given = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(given, expected):
            return _error("unauthorized", "missing or wrong bearer token")
        service.note_request()
        try:
            return await handler(request)
        except ServiceFailure as failure:
            return _error(failure.kind, failure.message)
        except ValueError as error:
            return _error("bad_request", str(error))
        except web.HTTPException as error:
            # aiohttp's own (413 too large, 404 no route, 405 ...), as JSON.
            return _error("bad_request", error.text or error.reason, error.status)
        except Exception as error:  # noqa: BLE001 - every failure gets a JSON body
            logger.exception("request %s %s failed", request.method, request.path)
            return _error("internal", f"{type(error).__name__}: {error}")

    app = web.Application(
        middlewares=[middleware], client_max_size=service.config.max_request_bytes
    )

    async def body(request: web.Request, allowed: set[str]) -> dict[str, Any]:
        try:
            data = await request.json()
        except ValueError:
            raise ValueError("the request body must be JSON") from None
        if not isinstance(data, dict):
            raise ValueError("the request body must be a JSON object")
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"unknown fields: {', '.join(unknown)}")
        return data

    def optional(data: dict[str, Any], name: str, valid: Callable[[Any], bool]) -> Any:
        value = data.pop(name, None)
        if value is not None and not valid(value):
            raise ValueError(f"invalid {name!r}: {value!r}")
        return value

    def valid_id(value: Any, what: str) -> str:
        if not isinstance(value, str) or not _ID.fullmatch(value):
            raise ValueError(
                f"'id' must be a {what} id: up to 128 letters, digits, '-', '_' or '.', not starting with '.'"
            )
        return value

    def container_id(request: web.Request) -> str:
        return request.match_info["id"]

    async def create(request: web.Request) -> web.Response:
        data = await body(
            request, {"id", "wait_timeout", *ContainerSpec.__dataclass_fields__}
        )
        lease_id = valid_id(data.pop("id", None), "container")
        wait_timeout = optional(data, "wait_timeout", lambda v: is_number(v) and v >= 0)
        reply = await service.acquire(
            lease_id, ContainerSpec.from_json(data), wait_timeout
        )
        return web.json_response(reply, status=201)

    async def release(request: web.Request) -> web.Response:
        service.release(container_id(request))
        return web.Response(status=204)

    # TODO: stream command output (e.g. GET .../exec/{exec_id}/output?offset=).
    async def start_exec(request: web.Request) -> web.Response:
        data = await body(request, _EXEC_FIELDS)
        exec_id = valid_id(data.get("id"), "command")
        argv = data.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(a, str) for a in argv)
        ):
            raise ValueError("'argv' must be a non-empty list of strings")
        try:
            stdin = (
                base64.b64decode(data["input_b64"], validate=True)
                if data.get("input_b64") is not None
                else None
            )
        except (binascii.Error, TypeError):
            raise ValueError("'input_b64' must be base64") from None
        service.start_exec(
            container_id(request),
            exec_id,
            argv,
            cwd=optional(data, "cwd", lambda v: isinstance(v, str)),
            env=optional(data, "env", is_str_map),
            input=stdin,
            timeout=optional(data, "timeout", lambda v: is_number(v) and v > 0),
        )
        return web.Response(status=202)

    async def wait_exec(request: web.Request) -> web.Response:
        wait = min(MAX_WAIT, max(0.0, float(request.query.get("wait", "0"))))
        result = await service.wait_exec(
            container_id(request), request.match_info["exec_id"], wait
        )
        if result is None:
            return web.json_response({"done": False})
        return web.json_response(
            {
                "done": True,
                "exit_code": result["exit_code"],
                "stdout_b64": base64.b64encode(result["stdout"]).decode(),
                "stderr_b64": base64.b64encode(result["stderr"]).decode(),
                "timed_out": result["timed_out"],
                "stdout_truncated": result["stdout_truncated"],
                "stderr_truncated": result["stderr_truncated"],
            }
        )

    async def kill_exec(request: web.Request) -> web.Response:
        service.kill_exec(container_id(request), request.match_info["exec_id"])
        return web.Response(status=204)

    def file_path(request: web.Request) -> str:
        path = request.query.get("path")
        if not path:
            raise ValueError("pass ?path=")
        return path

    async def write_file(request: web.Request) -> web.Response:
        await service.write_file(
            container_id(request), file_path(request), await request.read()
        )
        return web.Response(status=204)

    async def read_file(request: web.Request) -> web.Response:
        raw = request.query.get("max_bytes")
        max_bytes = int(raw) if raw is not None else None
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        data = await service.read_file(
            container_id(request), file_path(request), max_bytes
        )
        return web.Response(body=data, content_type="application/octet-stream")

    async def memory_events(request: web.Request) -> web.Response:
        return web.json_response(await service.memory_events(container_id(request)))

    async def status(request: web.Request) -> web.Response:
        return web.json_response(service.status().to_json())

    app.router.add_post("/v1/containers", create)
    app.router.add_delete("/v1/containers/{id}", release)
    app.router.add_post("/v1/containers/{id}/exec", start_exec)
    app.router.add_get("/v1/containers/{id}/exec/{exec_id}", wait_exec)
    app.router.add_delete("/v1/containers/{id}/exec/{exec_id}", kill_exec)
    app.router.add_put("/v1/containers/{id}/files", write_file)
    app.router.add_get("/v1/containers/{id}/files", read_file)
    app.router.add_get("/v1/containers/{id}/memory_events", memory_events)
    app.router.add_get("/v1/status", status)
    return app
