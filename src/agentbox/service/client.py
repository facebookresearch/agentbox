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


"""Lease containers from a container service: :class:`AgentBoxClient`.

A client talks to one service, identified by its token. Refs carry the token
too, so a :class:`ContainerRef` pickled to another process keeps working
there; every process connects to a service at most once.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, overload, TYPE_CHECKING

from agentbox.actors.target import _argv, Command
from agentbox.remote.file_transfer import FileCopyError
from agentbox.remote.subprocess import CompletedProcess, TimeoutExpired
from agentbox.service import _token
from agentbox.service.errors import (
    AcquireTimeoutError,
    ContainerNotFoundError,
    ContainerServiceError,
    ContainerStartError,
    ContainerUnavailableError,
    ServiceUnavailableError,
)

if TYPE_CHECKING:
    from agentbox.service._types import ContainerSpec, ServiceStatus

logger = logging.getLogger(__name__)

TOKEN_ENV = "AGENTBOX_SERVICE_TOKEN"
"""Environment variable holding a service token."""
TOKEN_FILE_ENV = "AGENTBOX_SERVICE_TOKEN_FILE"
"""Environment variable naming a file that holds a service token."""

_JOIN_TIMEOUT = 60.0


class _CommandTimeout(Exception):
    def __init__(self, timeout: float, output: Any, stderr: Any) -> None:
        super().__init__(timeout, output, stderr)
        self.timeout = timeout
        self.output = output
        self.stderr = stderr


def _ensure_transport() -> None:
    """Give a plain process a TCP transport the service can reply to."""
    from agentbox.port_server import routable_ipv4
    from monarch.actor import enable_transport

    address = f"tcp://{routable_ipv4()}:0"
    try:
        enable_transport(address)
    except RuntimeError as error:
        # An actor's process, or a process that already configured Monarch:
        # its transport must already reach the service (TCP across hosts).
        logger.info("keeping this process's Monarch transport (%s)", error)


class _Connection:
    def __init__(self, token: str) -> None:
        self._monarch_token = _token.decode(token)
        self._mesh: Any = None
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Forget the joined mesh, so the next call joins again."""
        with self._lock:
            self._mesh = None

    def mesh(self) -> Any:
        if self._mesh is None:
            with self._lock:
                if self._mesh is None:
                    from agentbox.service._service import ContainerService

                    _ensure_transport()
                    self._mesh = _token.connect(
                        self._monarch_token, ContainerService, timeout=_JOIN_TIMEOUT
                    )
        return self._mesh


_connections: dict[str, _Connection] = {}
_connections_lock = threading.Lock()


def _connection(token: str) -> _Connection:
    with _connections_lock:
        connection = _connections.get(token)
        if connection is None:
            connection = _connections[token] = _Connection(token)
        return connection


def _decode(reply: Any) -> Any:
    status, *rest = reply
    if status == "ok":
        return rest[0]
    kind, details = rest
    if kind == "timeout":
        raise _CommandTimeout(*details)
    error_type: type[Exception] = {
        "start": ContainerStartError,
        "not_found": ContainerNotFoundError,
        "unavailable": ContainerUnavailableError,
        "service": ServiceUnavailableError,
        "acquire_timeout": AcquireTimeoutError,
        "file": FileCopyError,
    }.get(kind, ContainerServiceError)
    raise error_type(*details)


async def _call(token: str, endpoint: str, *args: Any, ref: bool) -> Any:
    """Call a service endpoint; Monarch errors become AgentBox errors.

    *ref* selects the error for a lost service: a ref's container is then
    unavailable; a client method finds the service unavailable.
    """
    connection = _connection(token)
    try:
        reply = await getattr(connection.mesh(), endpoint).call_one(*args)
    except (ContainerServiceError, asyncio.CancelledError):
        raise
    except Exception as error:
        # A failed join would otherwise fail every later call in this process.
        connection.reset()
        message = (
            f"the container service is unreachable ({type(error).__name__}: {error})"
        )
        raise (ContainerUnavailableError if ref else ServiceUnavailableError)(
            message
        ) from None
    return _decode(reply)


def _send(token: str, endpoint: str, *args: Any) -> None:
    """Fire-and-forget; safe from sync code and while an event loop shuts down."""
    try:
        getattr(_connection(token).mesh(), endpoint).broadcast(*args)
    except Exception:
        logger.debug(
            "sending %s to the container service failed", endpoint, exc_info=True
        )


@dataclass(frozen=True, eq=False)
class ContainerRef:
    """A container leased from a service; picklable, usable from any process.

    Get one from :meth:`AgentBoxClient.aacquire_container` and give it back
    with :meth:`AgentBoxClient.arelease_container`. Calls may run
    concurrently. Once the container is released, expires, or loses its host,
    calls raise :class:`ContainerUnavailableError`.

    Attributes:
        container_id: The lease id.
        hostname: The host the container runs on.
        workdir: Default working directory of :meth:`arun`.
        info: What the service's hooks report (e.g. ``instance_name``).
    """

    container_id: str
    hostname: str
    workdir: str | None
    info: Mapping[str, str]
    _token: str = field(repr=False)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ContainerRef) and other.container_id == self.container_id
        )

    def __hash__(self) -> int:
        return hash(self.container_id)

    @overload
    async def arun(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        input: str | bytes | None = None,
        timeout: float | None = None,
        check: bool = False,
        text: Literal[True] = True,
    ) -> CompletedProcess[str]: ...

    @overload
    async def arun(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        input: str | bytes | None = None,
        timeout: float | None = None,
        check: bool = False,
        text: Literal[False],
    ) -> CompletedProcess[bytes]: ...

    async def arun(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        input: str | bytes | None = None,
        timeout: float | None = None,
        check: bool = False,
        text: bool = True,
    ) -> CompletedProcess[str] | CompletedProcess[bytes]:
        """Run *cmd* in the container, as :meth:`ExecutionTarget.arun` does.

        ``cwd=None`` runs in :attr:`workdir`. Cancelling the call kills the
        command.

        Raises:
            TimeoutExpired: If the command outlives *timeout* seconds.
            CalledProcessError: If *check* is set and the command fails.
            ContainerUnavailableError: If the container is gone.
        """
        call_id = uuid.uuid4().hex
        args = (call_id, self.container_id, _argv(cmd), cwd, env, input, timeout, text)
        try:
            returncode, stdout, stderr = await _call(
                self._token, "run", *args, ref=True
            )
        except asyncio.CancelledError:
            _send(self._token, "cancel", call_id)
            raise
        except _CommandTimeout as error:
            raise TimeoutExpired(
                cmd, error.timeout, error.output, error.stderr
            ) from None
        result: CompletedProcess[Any] = CompletedProcess(
            cmd, returncode, stdout, stderr
        )
        if check:
            result.check_returncode()
        return result

    async def awrite_bytes(self, path: str, data: bytes) -> None:
        """Write *data* to *path* in the container, creating parent directories.

        Raises:
            FileCopyError: If the write fails.
        """
        call_id = uuid.uuid4().hex
        try:
            await _call(
                self._token,
                "write_bytes",
                call_id,
                self.container_id,
                path,
                bytes(data),
                ref=True,
            )
        except asyncio.CancelledError:
            _send(self._token, "cancel", call_id)
            raise

    async def aread_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
        """Return the contents of *path* in the container.

        Raises:
            FileCopyError: If the file can't be read or exceeds *max_bytes*.
        """
        call_id = uuid.uuid4().hex
        try:
            data: bytes = await _call(
                self._token,
                "read_bytes",
                call_id,
                self.container_id,
                path,
                max_bytes,
                ref=True,
            )
        except asyncio.CancelledError:
            _send(self._token, "cancel", call_id)
            raise
        return data


class AgentBoxClient:
    """Lease containers from a container service.

    Get a client with :meth:`connect` (from a token) or :meth:`afrom_env`.
    Connecting is lazy; the first call joins the service.
    """

    def __init__(self, token: str) -> None:
        self._token = token.strip()
        _connection(self._token)  # validate the token now
        self._refs: dict[str, ContainerRef] = {}

    @classmethod
    def connect(cls, token: str) -> AgentBoxClient:
        """Return a client for the service behind *token*.

        Raises:
            ServiceUnavailableError: If the token is malformed or the service
                runs a different torchmonarch or Python version.
        """
        return cls(token)

    @classmethod
    async def afrom_env(cls, *, wait: float = 0.0) -> AgentBoxClient:
        """Connect with ``$AGENTBOX_SERVICE_TOKEN`` or ``$AGENTBOX_SERVICE_TOKEN_FILE``.

        Waits up to *wait* seconds for the token file to appear (the service
        writes it once it is up).
        """
        token = os.environ.get(TOKEN_ENV, "").strip()
        if token:
            return cls(token)
        path = os.environ.get(TOKEN_FILE_ENV, "")
        if not path:
            raise ServiceUnavailableError(f"set {TOKEN_ENV} or {TOKEN_FILE_ENV}")
        deadline = time.monotonic() + wait
        while True:
            try:
                with open(path) as file:
                    token = file.read().strip()
            except FileNotFoundError:
                token = ""
            except OSError as error:
                raise ServiceUnavailableError(
                    f"can't read the service token in {path}: {error}"
                ) from None
            if token:
                return cls(token)
            if time.monotonic() >= deadline:
                raise ServiceUnavailableError(f"no service token in {path}")
            await asyncio.sleep(min(2.0, max(0.0, deadline - time.monotonic())))

    async def aacquire_container(
        self, spec: ContainerSpec, *, timeout: float | None = None
    ) -> ContainerRef:
        """Start a container for *spec* on some host and return its ref.

        Args:
            spec: What to start.
            timeout: Seconds to wait for a host with capacity; ``None`` waits
                indefinitely. The start itself is bounded by
                ``spec.start_timeout``.

        Raises:
            AcquireTimeoutError: If no host had capacity in time.
            ContainerStartError: If the container failed to start.
            ContainerUnavailableError: If its host died while it started.
            ServiceUnavailableError: If the service is gone, shutting down, or
                has too many dead hosts.
        """
        lease_id = uuid.uuid4().hex
        try:
            reply = await _call(
                self._token, "acquire", lease_id, spec, timeout, ref=False
            )
        except BaseException:
            # Covers cancellation mid-start: the service stops it once started.
            _send(self._token, "release", lease_id)
            raise
        ref = ContainerRef(
            container_id=lease_id,
            hostname=reply["hostname"],
            workdir=reply["workdir"],
            info=dict(reply["info"]),
            _token=self._token,
        )
        self._refs[lease_id] = ref
        return ref

    async def arelease_container(self, ref: ContainerRef) -> None:
        """Stop *ref*'s container; releasing it again does nothing.

        Raises:
            ServiceUnavailableError: If the service is gone.
        """
        self._refs.pop(ref.container_id, None)
        try:
            await _call(ref._token, "release", ref.container_id, ref=False)
        except asyncio.CancelledError:
            _send(ref._token, "release", ref.container_id)
            raise

    def release_container_nowait(self, ref: ContainerRef) -> None:
        """Ask the service to stop *ref*'s container without waiting (sync code)."""
        self._refs.pop(ref.container_id, None)
        _send(ref._token, "release", ref.container_id)

    async def arelease_all(self) -> None:
        """Release every container this client acquired and hasn't released."""
        refs, self._refs = list(self._refs.values()), {}
        results = await asyncio.gather(
            *(self.arelease_container(ref) for ref in refs), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("releasing a container failed: %s", result)

    async def astatus(self) -> ServiceStatus:
        """Return a snapshot of the service."""
        status: ServiceStatus = await _call(self._token, "status", ref=False)
        return status

    async def ashutdown(self) -> None:
        """Stop every container of the service and end it."""
        await _call(self._token, "shutdown", ref=False)
