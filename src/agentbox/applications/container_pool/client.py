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


"""The container pool's client: :class:`ContainerPoolClient` and :class:`ContainerRef`."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import logging
import os
import socket
import subprocess
import time
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import aiohttp
from agentbox.applications.container_pool._types import (
    AcquireTimeoutError,
    ContainerFileError,
    ContainerFileNotFoundError,
    ContainerPoolError,
    ContainerPoolStatus,
    ContainerSpec,
    ContainerStartError,
    ContainerUnavailableError,
    PoolUnavailableError,
)

logger = logging.getLogger(__name__)

POOL_URL_ENV = "AGENTBOX_CONTAINER_POOL_URL"
POOL_TOKEN_ENV = "AGENTBOX_CONTAINER_POOL_TOKEN"
POOL_FILE_ENV = "AGENTBOX_CONTAINER_POOL_FILE"
"""A JSON file ``{"url": ..., "token": ...}`` the service writes once it listens."""

_SHORT_TIMEOUT = aiohttp.ClientTimeout(total=30)
# Acquires wait for room, and files can be large.
_LONG_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=30)
_DELETE_TIMEOUT = aiohttp.ClientTimeout(total=5)  # best-effort cleanups
_POLL_WAIT = 30.0  # seconds a command poll waits on the service
# Keep polling through connection errors this long, counted from the start of
# the first failed poll (less than the service keeps a fetched result: see
# _service.RESULT_TTL).
_POLL_RETRY_FOR = 120.0
_RETRY_DELAY = 2.0  # after a failed poll, and while the service starts


def _keepalive_socket(addr_info: Any) -> socket.socket:
    """TCP keepalive, so a crashed service host fails a long acquire within minutes."""
    family, type_, proto, _, _ = addr_info
    sock = socket.socket(family=family, type=type_, proto=proto)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for name, value in (
        ("TCP_KEEPIDLE", 30),
        ("TCP_KEEPINTVL", 10),
        ("TCP_KEEPCNT", 6),
    ):
        if hasattr(socket, name):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
    return sock


class _Lost(PoolUnavailableError):
    """The service didn't answer: the request's outcome is unknown."""


class _Unauthorized(PoolUnavailableError):
    """The service refused the token."""


_ERRORS: dict[str, type[ContainerPoolError]] = {  # REST error kind -> exception
    "not_found": ContainerUnavailableError,
    "start_failed": ContainerStartError,
    "acquire_timeout": AcquireTimeoutError,
    "service_unavailable": PoolUnavailableError,
    "unauthorized": _Unauthorized,
    "file": ContainerFileError,
    "file_not_found": ContainerFileNotFoundError,
}


def _read_service_file(path: str) -> tuple[str, str]:
    """Return ``(url, token)`` from a service file."""
    with open(path) as file:
        data = json.load(file)
    return data["url"], data["token"]


@dataclass(frozen=True)
class ContainerRef:
    """A container leased from a pool, used through the client that leased it.

    Get one from :meth:`ContainerPoolClient.aacquire_container` and give it back
    with :meth:`ContainerPoolClient.arelease_container`. Calls may run
    concurrently; once the container is released, they raise
    :class:`ContainerUnavailableError`. A ref pickles without its client (and
    holds no token); in another process, bind it to a client there with
    :meth:`ContainerPoolClient.attach`.

    Attributes:
        container_id: The id the client chose for it.
        hostname: The host it runs on.
        workdir: Default working directory of :meth:`arun`.
        info: What the service reports (``instance_name``, and whatever its
            provision hooks add).
    """

    container_id: str  # a ref compares and hashes by it alone
    hostname: str = field(compare=False)
    workdir: str | None = field(compare=False)
    info: Mapping[str, str] = field(compare=False)
    _client: ContainerPoolClient | None = field(default=None, repr=False, compare=False)

    def __reduce__(self) -> Any:
        return (
            ContainerRef,
            (self.container_id, self.hostname, self.workdir, dict(self.info)),
        )

    def __copy__(self) -> ContainerRef:  # copies keep the client (pickles don't)
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ContainerRef:
        return self

    @property
    def _url(self) -> str:
        """The container's endpoint on its client's service."""
        return self._require_client()._container_url(self.container_id)

    def _require_client(self) -> ContainerPoolClient:
        if self._client is None:
            raise ContainerPoolError(
                f"container {self.container_id} has no client in this process; "
                "use ContainerPoolClient.attach(ref)"
            )
        return self._client

    async def arun(
        self,
        cmd: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        input: str | bytes | None = None,
        timeout: float | None = None,
        check: bool = False,
        text: bool = True,
    ) -> subprocess.CompletedProcess[Any]:
        """Run *cmd* in the container, like :func:`subprocess.run`.

        ``cwd=None`` runs in :attr:`workdir` (pass an absolute *cwd*); a
        ``str`` command runs through ``/bin/sh -c``. The command runs in the
        service: this call waits for it in short polls, so a dropped
        connection doesn't lose it. Cancelling
        the call kills the command. Output beyond the service's limit is
        dropped (and logged). With ``text=False`` the output is bytes.

        Raises:
            subprocess.TimeoutExpired: If the command outlives *timeout*
                seconds (its output so far is bytes).
            subprocess.CalledProcessError: If *check* is set and the command
                fails.
            ContainerUnavailableError: If the container is gone.
            PoolUnavailableError: If the service stayed unreachable.
        """
        client = self._require_client()
        data = input.encode() if isinstance(input, str) else input
        exec_id = uuid.uuid4().hex
        exec_url = f"{self._url}/exec/{exec_id}"
        body = {
            "id": exec_id,
            "argv": ["/bin/sh", "-c", cmd] if isinstance(cmd, str) else list(cmd),
            "cwd": cwd,
            "env": env,
            "input_b64": None if data is None else base64.b64encode(data).decode(),
            "timeout": timeout,
        }
        try:
            await client._request("POST", f"{self._url}/exec", json=body)
            reply = await client._poll(exec_url)
        except (asyncio.CancelledError, PoolUnavailableError):
            # Cancelled, or the command's fate is unknown: kill it if it runs.
            await asyncio.shield(client._delete_quietly(exec_url))
            raise
        # Got it: let the service drop the result now rather than in minutes.
        await client._delete_quietly(exec_url, quiet=True)

        def output(name: str) -> Any:  # as subprocess.run decodes
            data = base64.b64decode(reply[f"{name}_b64"])
            if reply["timed_out"] or not text:  # timed out: bytes, even with text=True
                return data
            # Truncation can split a character.
            errors = "replace" if reply[f"{name}_truncated"] else "strict"
            return data.decode(errors=errors).replace("\r\n", "\n").replace("\r", "\n")

        stdout, stderr = output("stdout"), output("stderr")
        if reply["stdout_truncated"] or reply["stderr_truncated"]:
            logger.warning(
                "output of a command in container %s was cut at the service's limit",
                self.container_id,
            )
        if reply["timed_out"]:
            raise subprocess.TimeoutExpired(cmd, timeout or 0.0, stdout, stderr)
        result = subprocess.CompletedProcess(cmd, reply["exit_code"], stdout, stderr)
        if check:
            result.check_returncode()
        return result

    async def awrite_bytes(self, path: str, data: bytes) -> None:
        """Write *data* to *path* in the container, creating parent directories.

        A relative *path* is relative to :attr:`workdir`; an existing *path*
        must be a regular file.

        Raises:
            ContainerFileError: If the write fails.
            ContainerPoolError: If *data* is larger than the service's
                ``max_request_bytes``.
        """
        await self._require_client()._request(
            "PUT",
            f"{self._url}/files",
            params={"path": path},
            data=bytes(data),
            timeout=_LONG_TIMEOUT,
        )

    async def aread_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
        """Return the contents of *path* in the container, at most *max_bytes*.

        *path* must be a regular file; a relative one is relative to :attr:`workdir`.

        Raises:
            ContainerFileNotFoundError: If the file doesn't exist.
            ContainerFileError: If the file can't be read.
        """
        params = {"path": path}
        if max_bytes is not None:
            params["max_bytes"] = str(max_bytes)
        data = await self._require_client()._request(
            "GET", f"{self._url}/files", params=params, timeout=_LONG_TIMEOUT
        )
        return bytes(data)

    async def amemory_events(self) -> dict[str, int]:
        """The kernel's memory event counters of the container's cgroup.

        Its cgroup v2 ``memory.events``, e.g. ``{"oom": 1, "oom_kill": 1,
        ...}``: ``oom_kill`` counts processes the OOM killer killed, e.g. at
        the container's memory cap. Empty if the pool gives it no CPU or memory
        limits (then it has no cgroup of its own).
        """
        events = await self._require_client()._request(
            "GET", f"{self._url}/memory_events"
        )
        return {str(key): int(value) for key, value in events.items()}


class ContainerPoolClient:
    """Lease containers from a container pool; see ``README.md`` in this package.

    Use it from one event loop, and close it with :meth:`aclose` (or
    ``async with``) when done::

        async with ContainerPoolClient.from_file(path) as client:
            ref = await client.aacquire_container(spec)
            try:
                await ref.arun(["make", "test"])
            finally:
                await client.arelease_container(ref)
    """

    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self._token = token
        self._refs: dict[str, ContainerRef] = {}
        self._http: aiohttp.ClientSession | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def __repr__(self) -> str:
        return f"ContainerPoolClient({self.url!r})"

    async def __aenter__(self) -> ContainerPoolClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    @classmethod
    def from_file(cls, path: str) -> ContainerPoolClient:
        """A client for the service that wrote the service file *path*."""
        return cls(*_read_service_file(path))

    @classmethod
    async def afrom_env(cls, *, wait: float = 0.0) -> ContainerPoolClient:
        """Connect with ``$AGENTBOX_CONTAINER_POOL_URL`` and
        ``$AGENTBOX_CONTAINER_POOL_TOKEN``, or the service file in
        ``$AGENTBOX_CONTAINER_POOL_FILE``.

        Waits up to *wait* seconds for the service to answer, re-reading the
        file meanwhile (the service writes it once it listens; a file left by
        an earlier run points at a dead service). A token from the environment
        that the service refuses fails at once.

        Raises:
            ValueError: If none of these variables is set.
            PoolUnavailableError: If no service answered in time, or it
                refused the environment's token.
        """
        url, token = os.environ.get(POOL_URL_ENV), os.environ.get(POOL_TOKEN_ENV)
        path = os.environ.get(POOL_FILE_ENV)
        if not (url and token) and not path:
            raise ValueError(
                f"set {POOL_URL_ENV} and {POOL_TOKEN_ENV}, or {POOL_FILE_ENV}"
            )
        deadline = time.monotonic() + wait
        while True:
            client = None
            try:
                client = cls(url, token) if url and token else cls.from_file(path or "")
                await client.astatus()
                return client
            except (OSError, ValueError, KeyError, PoolUnavailableError) as error:
                if client is not None:
                    await client.aclose()
                if url and token and isinstance(error, _Unauthorized):
                    raise  # the environment's token is wrong: waiting won't help
                if time.monotonic() >= deadline:
                    raise PoolUnavailableError(
                        f"no container pool answered: {error}"
                    ) from None
            await asyncio.sleep(
                min(_RETRY_DELAY, max(0.0, deadline - time.monotonic()))
            )

    def attach(self, ref: ContainerRef) -> ContainerRef:
        """*ref* (e.g. unpickled from another process) bound to this client."""
        return dataclasses.replace(ref, _client=self)

    def _session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        if self._closed:
            raise PoolUnavailableError("the ContainerPoolClient is closed")
        if self._http is None:
            connector = aiohttp.TCPConnector(limit=0, socket_factory=_keepalive_socket)
            # trust_env=False: shells on clusters export proxies compute nodes can't use.
            self._http = aiohttp.ClientSession(connector=connector, trust_env=False)
            self._loop = loop
        elif self._loop is not loop:
            raise ContainerPoolError(
                "a ContainerPoolClient is used from one event loop; create one per loop"
            )
        return self._http

    async def _request(
        self,
        method: str,
        url: str,
        *,
        timeout: aiohttp.ClientTimeout = _SHORT_TIMEOUT,
        **kwargs: Any,
    ) -> Any:
        """Send a request; return its JSON or bytes, or raise the error it reports.

        Raises:
            _Lost: If the service didn't answer.
        """
        headers = {"Authorization": f"Bearer {self._token}"}
        try:
            async with self._session().request(
                method, url, headers=headers, timeout=timeout, **kwargs
            ) as response:
                is_json = response.content_type == "application/json"
                payload: Any = await (response.json() if is_json else response.read())
                status = response.status
        except (aiohttp.ClientError, OSError, TimeoutError) as error:
            raise _Lost(
                f"the container pool is unreachable ({type(error).__name__}: {error})"
            ) from None
        if status >= 400:
            kind = payload.get("error") if isinstance(payload, dict) else None
            if not isinstance(kind, str):  # not the service (a proxy, another server)
                raise _Lost(f"the container pool answered HTTP {status}")
            raise _ERRORS.get(kind, ContainerPoolError)(payload.get("message", ""))
        return payload

    def _container_url(self, container_id: str) -> str:
        return f"{self.url}/v1/containers/{container_id}"

    async def _poll(self, exec_url: str) -> dict[str, Any]:
        """Wait for a command's result, retrying through connection errors."""
        failing_since: float | None = None
        while True:
            sent = time.monotonic()
            try:
                reply = await self._request(
                    "GET",
                    exec_url,
                    params={"wait": str(_POLL_WAIT)},
                    timeout=aiohttp.ClientTimeout(total=_POLL_WAIT + 30),
                )
            except _Lost as error:
                failing_since = failing_since or sent
                if time.monotonic() - failing_since > _POLL_RETRY_FOR:
                    raise PoolUnavailableError(f"lost the command: {error}") from None
                await asyncio.sleep(_RETRY_DELAY)
                continue
            failing_since = None
            if reply["done"]:
                result: dict[str, Any] = reply
                return result

    async def _delete_quietly(self, url: str, *, quiet: bool = False) -> None:
        """Best-effort DELETE for cleanups; never raises."""
        try:
            await self._request("DELETE", url, timeout=_DELETE_TIMEOUT)
        except Exception:
            (logger.debug if quiet else logger.warning)(
                "could not delete %s", url, exc_info=True
            )

    async def aacquire_container(
        self, spec: ContainerSpec, *, wait_timeout: float | None = None
    ) -> ContainerRef:
        """Start a container for *spec* on some host and return its ref.

        Args:
            spec: What to start.
            wait_timeout: Seconds to wait for a host with room; ``None``
                waits. The start itself is bounded by ``spec.start_timeout``.

        Raises:
            AcquireTimeoutError: If no host had room in time.
            ContainerStartError: If the container failed to start.
            PoolUnavailableError: If the service is gone or shutting down.
        """
        container_id = uuid.uuid4().hex
        body = {"id": container_id, "wait_timeout": wait_timeout, **spec.to_json()}
        try:
            reply = await self._request(
                "POST", f"{self.url}/v1/containers", json=body, timeout=_LONG_TIMEOUT
            )
        except (_Lost, asyncio.CancelledError):
            # The container may start anyway: release it (the service stops a
            # container released while it starts once it has started).
            await asyncio.shield(
                self._delete_quietly(self._container_url(container_id))
            )
            raise
        ref = ContainerRef(
            container_id=container_id,
            hostname=reply["hostname"],
            workdir=reply["workdir"],
            info=dict(reply["info"]),
            _client=self,
        )
        self._refs[container_id] = ref
        return ref

    async def arelease_container(self, ref: ContainerRef) -> None:
        """Stop *ref*'s container; releasing it again does nothing.

        Raises:
            PoolUnavailableError: If the service is gone.
        """
        # Shielded: a release must not be lost to the caller's cancellation.
        url = self._container_url(ref.container_id)
        task = asyncio.ensure_future(self._request("DELETE", url))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        await asyncio.shield(task)
        self._refs.pop(ref.container_id, None)

    def release_container(self, ref: ContainerRef, timeout: float = 2.0) -> None:
        """Stop *ref*'s container from sync code (e.g. an atexit backstop); never raises."""
        self._refs.pop(ref.container_id, None)
        request = urllib.request.Request(
            self._container_url(ref.container_id),
            method="DELETE",
            headers={"Authorization": f"Bearer {self._token}"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            opener.open(request, timeout=timeout).close()
        except Exception:
            logger.debug("releasing %s failed", ref.container_id, exc_info=True)

    async def arelease_all(self) -> None:
        """Release every container this client acquired and hasn't released."""
        refs, self._refs = list(self._refs.values()), {}
        results = await asyncio.gather(
            *(self.arelease_container(ref) for ref in refs), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("releasing a container failed: %s", result)

    async def astatus(self) -> ContainerPoolStatus:
        """Return a snapshot of the service."""
        reply = await self._request("GET", f"{self.url}/v1/status")
        return ContainerPoolStatus.from_json(reply)

    async def aclose(self) -> None:
        """Close the connection pool for good; containers stay leased.

        Close it once its calls are done: calls still in flight, and calls
        made afterwards, fail with :class:`PoolUnavailableError`
        (:meth:`release_container` still works).
        """
        self._closed = True
        http, self._http, self._loop = self._http, None, None
        if http is not None:
            await http.close()
