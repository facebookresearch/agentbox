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


"""An AgentBox runtime for Verifiers 0.5.0: each runtime is a container leased from a pool.

Verifiers runs an environment's agent and grader in a runtime and
loads third-party runtimes by dotted path, so swapping ``vf.DockerConfig()``
for :class:`AgentBoxRuntimeConfig` puts every rollout in an AgentBox
container leased from a container pool (``agentbox.applications.container_pool``);
the environment, taskset, harness and grading stay stock. Per rollout,
:class:`AgentBoxBackend`:

1. leases a container for the task's image and declared resources (the pool's
   provision hooks decide how the image becomes a container, e.g. a prebuilt
   SIF; with no hooks the pool pulls ``docker://<image>``),
2. runs the harness and grader commands in it, and
3. releases it.

The pool's URL and token come from ``$AGENTBOX_CONTAINER_POOL_URL`` and
``$AGENTBOX_CONTAINER_POOL_TOKEN``, or from the service file named by
``$AGENTBOX_CONTAINER_POOL_FILE``, which the pool's service writes: on a
filesystem both see (e.g. NFS) when they run on different machines. They are
never stored in the runtime config, which Verifiers copies into traces.
Verifiers' in-container relay runs on these containers, started detached, and
connects through the container's proxy; see ``_relay.py``.

Verifiers is not an AgentBox dependency; this module needs ``verifiers==0.5.0``
installed.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import posixpath
from typing import ClassVar

from agentbox.applications.container_pool import (
    ContainerFileError,
    ContainerPoolClient,
    ContainerRef,
    ContainerSpec,
)
from agentbox.applications.verifiers_runtime import _relay
from verifiers.v1.configs.runtime import CustomRuntimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
from verifiers.v1.runtimes.base import ProgramResult, RuntimeBackend
from verifiers.v1.runtimes.runtime import Runtime

logger = logging.getLogger(__name__)

# Starts "$@" in the background with its output appended to the log ($1) and
# returns: the job gets its own session (setsid, when the image has it) and none
# of this command's pipes, which the pool waits on until they close.
_DETACH = (
    'log=$1; shift; : >> "$log" || exit 1; '
    "if command -v setsid >/dev/null 2>&1; "
    'then setsid "$@" >> "$log" 2>&1 < /dev/null & '
    'else "$@" >> "$log" 2>&1 < /dev/null & fi'
)

# Under --fakeroot the container's root can't chown to host uids it doesn't map, so
# GNU tar's default "restore ownership as root" fails; Harbor stages tests with
# tar. The task's own environment may still override it.
DEFAULT_COMMAND_ENV = {"TAR_OPTIONS": "--no-same-owner"}


class AgentBoxRuntimeConfig(CustomRuntimeConfig):
    """Verifiers runtime config for :class:`AgentBoxBackend`.

    ``image``, ``workdir``, ``cpu``, and ``memory`` are filled per task by
    Verifiers' ``resolve_runtime_config``; leave them at their defaults.
    """

    import_path: str = "agentbox.applications.verifiers_runtime.AgentBoxBackend"
    """The dotted path Verifiers imports the backend from (a ``CustomRuntimeConfig``
    field); keep the default."""
    image: str = ""
    """The task's image: a Docker reference, or anything the pool's hooks accept."""
    workdir: str | None = None
    """Working directory for commands; by default the one the pool gives the container."""
    cpu: float | None = None
    """CPU cores the task declares (a hint for the pool, e.g. for cgroup caps)."""
    memory: float | None = None
    """Memory in GB the task declares."""
    start_timeout: float | None = 600.0
    """Seconds for the container to start."""
    acquire_timeout: float | None = None
    """Seconds to wait for a host with capacity; ``None`` waits."""
    run_timeout: float | None = None
    """Seconds per command; ``None`` leaves it to Verifiers' own timeouts."""
    service_wait: float = 600.0
    """Seconds to wait for the pool's service to come up (its service file to appear)."""


# One client per event loop, as a client belongs to the loop it was created on
# (each asyncio.run of an evaluation is a new one). Concurrent first calls share
# one creation; a failed creation is forgotten, so the next call retries.
_clients: dict[asyncio.AbstractEventLoop, asyncio.Task[ContainerPoolClient]] = {}


def _creation() -> asyncio.Task[ContainerPoolClient] | None:
    """This event loop's client creation, if any; drops those of closed loops."""
    for loop in [loop for loop in _clients if loop.is_closed()]:
        del _clients[loop]
    try:
        return _clients.get(asyncio.get_running_loop())
    except RuntimeError:  # no running loop
        return None


def _forget_failure(
    loop: asyncio.AbstractEventLoop, creation: asyncio.Task[ContainerPoolClient]
) -> None:
    failed = creation.cancelled() or creation.exception() is not None
    if failed and _clients.get(loop) is creation:
        del _clients[loop]


async def get_client(wait: float = 0.0) -> ContainerPoolClient:
    """This event loop's client, created on first use from the environment."""
    creation = _creation()
    if creation is None:
        loop = asyncio.get_running_loop()
        creation = loop.create_task(ContainerPoolClient.afrom_env(wait=wait))
        creation.add_done_callback(functools.partial(_forget_failure, loop))
        _clients[loop] = creation
    # A caller that gives up doesn't cancel the creation the others wait on.
    return await asyncio.shield(creation)


def cached_client() -> ContainerPoolClient | None:
    """This event loop's client if it has one, without connecting."""
    creation = _creation()
    if creation is None or not creation.done() or creation.cancelled():
        return None
    return None if creation.exception() is not None else creation.result()


async def aclose_client() -> None:
    """Close and forget this event loop's client (at shutdown, or for a new
    service); a creation still in progress is cancelled."""
    creation = _creation()
    if creation is None:
        return
    del _clients[asyncio.get_running_loop()]
    creation.cancel()
    await asyncio.wait([creation])
    if not creation.cancelled() and creation.exception() is None:
        await creation.result().aclose()


class AgentBoxBackend(RuntimeBackend):
    """One Verifiers runtime is one AgentBox container leased from a container pool."""

    config_class = AgentBoxRuntimeConfig
    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    # The model endpoint is reached through Verifiers' tunnel, not loopback.
    is_local = False

    def __init__(self, config: AgentBoxRuntimeConfig, name: str | None = None) -> None:
        _relay.install()  # before this container's rollout creates its relay
        super().__init__(name)
        self.config = config
        self.info = CustomRuntimeInfo(**config.model_dump())
        self._client: ContainerPoolClient | None = None
        self._ref: ContainerRef | None = None
        self._workdir = config.workdir

    @property
    def ref(self) -> ContainerRef | None:
        """The leased container, from :meth:`start` until :meth:`teardown`."""
        return self._ref

    def spec(self) -> ContainerSpec:
        """The container this rollout needs."""
        image = self.config.image
        if not image:
            raise ValueError("AgentBoxRuntimeConfig.image is empty: no task image")
        if "://" not in image and not image.startswith("/"):
            image = f"docker://{image}"  # a bare Docker reference
        return ContainerSpec(
            image=image,
            cpus=self.config.cpu,
            memory_gb=self.config.memory,
            workdir=self.config.workdir,
            start_timeout=self.config.start_timeout,
        )

    async def start(self) -> None:
        """Lease a container for the task, waiting up to ``acquire_timeout`` for a
        host with room, and record its working directory and host in ``info``."""
        self._client = await get_client(self.config.service_wait)
        ref = await self._client.aacquire_container(
            self.spec(), wait_timeout=self.config.acquire_timeout
        )
        self._ref = ref
        self._workdir = ref.workdir or "/"
        self.info.workdir = self._workdir  # type: ignore[attr-defined]
        self.info.hostname = ref.hostname  # type: ignore[attr-defined]
        self.info.image_path = ref.info.get("image_path")  # type: ignore[attr-defined]

    def _require_ref(self) -> ContainerRef:
        if self._ref is None:
            raise RuntimeError("AgentBox runtime is not started")
        return self._ref

    async def run(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> ProgramResult:
        """Run *argv* in the container's working directory with the runtime's
        environment and *env*, and return its exit code and output."""
        result = await self._require_ref().arun(
            argv,
            cwd=self._workdir,
            env={**DEFAULT_COMMAND_ENV, **runtime.process_env(env)},
            timeout=self.config.run_timeout,
            text=False,
        )
        # Decode leniently, as Verifiers' own backends do: agent and grader
        # output may contain stray binary bytes.
        return ProgramResult(
            result.returncode,
            result.stdout.decode(errors="replace"),
            result.stderr.decode(errors="replace"),
        )

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        """Start *argv* detached in the container with its output in *log*, and
        return; it runs until it exits or the container is released (Verifiers
        starts its in-container relay and MCP tool servers this way)."""
        result = await self._require_ref().arun(
            ["sh", "-c", _DETACH, "sh", log, *argv],
            cwd=self._workdir,
            env={**DEFAULT_COMMAND_ENV, **runtime.process_env(env)},
            timeout=60,
            text=False,
        )
        if result.returncode != 0:
            detail = result.stderr.decode(errors="replace").strip()[-500:]
            raise RuntimeError(
                f"starting {argv[0]!r} in the background failed: {detail}"
            )

    async def exec(self, runtime: Runtime, argv: list[str], env: dict[str, str]):  # type: ignore[no-untyped-def]
        """Not supported: the pool runs commands to completion."""
        raise NotImplementedError(
            "AgentBoxBackend has no streaming exec (run_background starts "
            "detached processes); Terminus and Harbor grading don't need it"
        )

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        """Return the contents of *path* in the container, at most *max_bytes*,
        through the pool's file API; a relative *path* is relative to the working
        directory.

        Raises:
            SandboxError: If the file is missing or can't be read, or is larger
                than the service's output limit (Verifiers' default read goes
                through ``run``, whose output the pool cuts at that limit).
        """
        ref = self._require_ref()
        try:
            return await ref.aread_bytes(
                posixpath.join(self._workdir or "/", path), max_bytes=max_bytes
            )
        except ContainerFileError as error:
            raise SandboxError(str(error)) from None

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        """Write *data* to *path* in the container through the pool's file API,
        creating parent directories."""
        try:
            await self._require_ref().awrite_bytes(path, data)
        except ContainerFileError as error:
            raise RuntimeError(str(error)) from None

    async def teardown(self) -> None:
        """Release the container; the pool stops it."""
        # Keep the ref until it is released: if this is interrupted, Verifiers'
        # atexit backstop (cleanup) still releases it.
        if self._ref is not None and self._client is not None:
            await self._client.arelease_container(self._ref)
        self._ref = None

    def cleanup(self) -> None:
        """Best-effort synchronous release for Verifiers' atexit backstop."""
        ref, self._ref = self._ref, None
        if ref is not None and self._client is not None:
            self._client.release_container(ref)
