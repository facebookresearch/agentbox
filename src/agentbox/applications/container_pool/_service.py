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


"""The container pool core: hosts, containers and the commands running in them.

A plain asyncio object behind the HTTP handlers (:mod:`._handlers`), owned by
the process that holds the hosts' Machines (:mod:`.server`); it knows nothing
about HTTP. Clients own their
containers' lifecycles: the service starts a container when asked and stops
it when released, or when the service shuts down. Starts, stops and commands
run in tasks the service owns, so they don't depend on any HTTP connection.

A failure reaches the client whose call hit it, and the service doesn't retry
it elsewhere: a failed start fails its acquire (``ContainerStartError``; the
client can acquire again), and calls to a container whose host's worker died
fail with ``ContainerUnavailableError``. A host whose worker died is left out
once a container start, stop or command there fails (``_check_host``).

TODO: detect dead hosts sooner and replace them; stop containers by age or
idleness; per-host CPU/memory budgets (e.g. to leave a colocated program its
memory); spread copies of a task across hosts.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import itertools
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TYPE_CHECKING, TypeVar

from agentbox.actors.container import ApptainerOptions, Container
from agentbox.applications.container_pool._types import (
    ContainerPoolConfig,
    ContainerPoolStatus,
    ContainerSpec,
    HostStatus,
)
from agentbox.remote.subprocess import TimeoutExpired
from agentbox.tasks.pool import TaskPoolUnavailable
from monarch.actor import ActorError

if TYPE_CHECKING:
    from agentbox.actors.machine import Machine

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

_STOP_TIMEOUT = 120.0
_HOOK_TIMEOUT = 120.0
_SETUP_TIMEOUT = 300.0
_PROBE_TIMEOUT = 10.0
_DEFAULT_START_TIMEOUT = 600.0
# A fetched result stays this long, so a client that retries a poll whose answer
# it lost still gets it (longer than the client's retry window).
RESULT_TTL = 240.0

# Shell snippets for files; "$1" is the path. Regular files only: opening a
# FIFO (e.g. one an agent made) would block forever.
_NOT_REGULAR = 'echo "not a regular file" >&2; exit 1'
_WRITE = (
    f'{{ test ! -e "$1" || test -f "$1"; }} || {{ {_NOT_REGULAR}; }}; '
    'mkdir -p "$(dirname "$1")" && cat > "$1"'
)
_MISSING = 66  # the read snippet's exit code for a missing file
_READ = (
    f'test -e "$1" || exit {_MISSING}; test -f "$1" || {{ {_NOT_REGULAR}; }}; '
    'head -c "$2" -- "$1"'
)


class ServiceFailure(Exception):
    """A request failure with a REST API error kind (see ``_handlers.STATUS``)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind, self.message = kind, message


@dataclass
class ContainerPlan:
    """How to start one container: what :meth:`ProvisionHooks.prepare` returns.

    Attributes:
        image: Image to start (SIF path or ``docker://`` reference).
        options: Apptainer options; ``None``: AgentBox's defaults.
        env: Environment variables of the instance.
        workdir: Default working directory for the container's commands.
        info: Reported to the client in ``ContainerRef.info`` (the service
            adds ``instance_name``).
        state: Private to the hooks; passed back to ``started`` and
            ``cleanup``.
    """

    image: str
    options: ApptainerOptions | None = None
    env: dict[str, str] = field(default_factory=dict)
    workdir: str | None = None
    info: dict[str, str] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)


class ProvisionHooks:
    """Hooks for how the service provisions its hosts and containers.

    Why: the service is generic. Clients describe a container with a portable
    :class:`ContainerSpec` (image, env, cpus, memory, labels) and know nothing
    about the hosts. Whoever runs the service does, and decides how a spec
    becomes an Apptainer container there: which image file to start (e.g. a
    prebuilt SIF per architecture), Apptainer options, overlays, cgroup caps,
    networking, and per-host setup. These hooks are the only way to customize
    that.

    Use: subclass, override only the hooks you need, and pass an instance to
    :func:`start_container_pool` (``provision_hooks=``), or give ``python -m
    agentbox.applications.container_pool serve --provision-hooks module:attr``
    (a subclass, instance or factory; ``--provision-hooks-kwargs`` passes its
    arguments as JSON)::

        class WritableContainers(ProvisionHooks):
            async def prepare(self, machine, spec):
                return ContainerPlan(
                    image=spec.image,
                    options=ApptainerOptions(writable_tmpfs=True),
                    env=dict(spec.env),
                    workdir=spec.workdir,
                )

    Rules: the service deep-copies the hooks object for each host, so it must
    be picklable and keep per-host state only (e.g. set in ``setup_host``).
    Hooks run in the service's event loop with a timeout (5 min for
    ``setup_host``, 2 min for the others; at shutdown, stops and ``cleanup``
    share 70% of its budget and ``teardown_host`` gets the rest, about 5 s and
    3 s after a ``SIGTERM`` to ``serve``): push blocking work to
    ``asyncio.to_thread`` and keep it short (a shutdown can't interrupt a
    thread, and the process exits only once its threads have).
    """

    async def setup_host(self, machine: Machine) -> None:
        """Prepare a new host before any container starts on it.

        Raising keeps the host out of the service, and :meth:`teardown_host`
        won't run for it: undo partial setup before raising.
        """

    async def prepare(self, machine: Machine, spec: ContainerSpec) -> ContainerPlan:
        """Return how to start *spec* on *machine*.

        The default starts the spec as is: its image, env and workdir, with
        AgentBox's default Apptainer options. Raising fails the acquire with
        ``ContainerStartError``.
        """
        return ContainerPlan(image=spec.image, env=dict(spec.env), workdir=spec.workdir)

    async def started(
        self, machine: Machine, container: Container, plan: ContainerPlan
    ) -> None:
        """Called after the container started, before the client gets it."""

    async def cleanup(self, machine: Machine, plan: ContainerPlan) -> None:
        """Called after the container stopped or failed to start.

        Runs once for every successful :meth:`prepare`, except for containers
        that failed to stop (they may still run), containers on a host whose
        worker died, and containers abandoned at a shutdown past its budget
        (:meth:`teardown_host` must clean up what they leave).
        """

    async def teardown_host(self, machine: Machine) -> None:
        """Undo :meth:`setup_host` when the service shuts down (not for a host
        whose worker died)."""


ContainerFactory = Callable[["Machine", ContainerPlan, ContainerSpec, str], Any]


def _apptainer_container(
    machine: Machine, plan: ContainerPlan, spec: ContainerSpec, instance_name: str
) -> Container:
    return Container(
        machine,
        plan.image,
        instance_name=instance_name,
        options=plan.options,
        env=plan.env or None,
        start_timeout=spec.start_timeout or _DEFAULT_START_TIMEOUT,
    )


def _tail(data: bytes, limit: int = 300) -> str:
    return data.decode(errors="replace").strip()[-limit:]


class _State(Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"


@dataclass(eq=False)
class _Host:
    key: str
    machine: Machine
    hooks: ProvisionHooks
    hostname: str
    leases: set[str] = field(default_factory=set)  # holding a slot
    dead: bool = False  # its worker is gone: no new containers go there
    probing: int = 0  # checks of its worker under way: no new containers meanwhile


@dataclass(eq=False)
class _Exec:
    task: asyncio.Task[dict[str, Any]]
    expiry: asyncio.TimerHandle | None = None  # drops a fetched result

    def drop(self) -> None:
        """Kill the command if it still runs, and stop the expiry timer."""
        self.task.cancel()
        if self.expiry is not None:
            self.expiry.cancel()


@dataclass(eq=False)
class _Lease:
    lease_id: str
    spec: ContainerSpec
    state: _State = _State.STARTING
    host: _Host | None = None
    plan: ContainerPlan | None = None  # set once prepare() succeeded
    container: Any = None
    execs: dict[str, _Exec] = field(default_factory=dict)
    # Resolved when it was handed a slot (lease.host), released or timed out.
    waiter: asyncio.Future[None] | None = None


class ContainerPool:
    """Owns hosts, containers and commands; see the module docstring."""

    def __init__(
        self,
        config: ContainerPoolConfig | None = None,
        hooks: ProvisionHooks | None = None,
        container_factory: ContainerFactory | None = None,
    ) -> None:
        self.config = config or ContainerPoolConfig()
        self._hooks = hooks or ProvisionHooks()
        self._factory = container_factory or _apptainer_container
        self._prefix = f"ab-{uuid.uuid4().hex[:8]}-"  # unique per service
        self._names = itertools.count()
        self._hosts: dict[str, _Host] = {}
        self._leases: dict[str, _Lease] = {}
        self._waiting: dict[_Lease, None] = {}  # acquires waiting for room, in order
        self._tasks: set[asyncio.Task[Any]] = set()
        self._shutting_down = False
        self._shutdown_task: asyncio.Future[None] | None = None
        # Past the shutdown budget: skip RPCs and hook calls.
        self._abandoned = False
        self._last_activity: float | None = None
        self._starting = 0  # container starts holding a slot

    # Plumbing

    def _spawn(self, work: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
        task = asyncio.get_running_loop().create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            task.exception()  # failures nobody awaits are reported elsewhere

    def _wake(self) -> None:
        """Hand free slots to the waiting acquires, oldest first."""
        while self._waiting:
            host = self._pick_host()
            if host is None:
                return
            lease = next(iter(self._waiting))
            del self._waiting[lease]
            if lease.waiter is not None and not lease.waiter.done():  # not timed out
                self._take(host, lease)
                lease.waiter.set_result(None)

    @staticmethod
    def _take(host: _Host, lease: _Lease) -> None:
        host.leases.add(lease.lease_id)
        lease.host = host

    # Activity, for serve()'s idle exit

    def note_request(self) -> None:
        """Count a request (clients that run commands poll at least every minute)."""
        self._last_activity = time.monotonic()

    def idle_seconds(self) -> float | None:
        """Seconds since the last request started or container start ended (0
        while a container starts); None before the first request.

        Acquires still waiting for room don't count.
        """
        if self._last_activity is None:
            return None
        if self._starting:
            return 0.0
        return time.monotonic() - self._last_activity

    # Hosts

    async def add_host(self, key: str, machine: Machine) -> str:
        """Start placing containers on *machine*'s host; return its hostname.

        The caller owns *machine* and releases it after :meth:`shutdown`.
        """
        if key in self._hosts:
            raise ValueError(f"host {key} was already added")
        if self._shutting_down:
            raise RuntimeError("the service is shutting down")
        capacity = self.config.effective_task_pool_capacity
        if machine.task_pool_capacity < capacity:
            logger.warning(
                "host %s runs %d concurrent commands; ContainerPoolConfig expects %d "
                "(build its Machine with task_pool_capacity=%d)",
                key,
                machine.task_pool_capacity,
                capacity,
                capacity,
            )
        hostname = await asyncio.wait_for(machine.ahostname(), _SETUP_TIMEOUT)
        hooks = copy.deepcopy(self._hooks)
        await asyncio.wait_for(hooks.setup_host(machine), _SETUP_TIMEOUT)
        host = _Host(key, machine, hooks, hostname)
        if self._shutting_down:  # shutdown already tore the other hosts down
            await self._teardown_host(host)
            raise RuntimeError("the service is shutting down")
        self._hosts[key] = host
        logger.info("host %s (%s) added", key, hostname)
        self._wake()
        return hostname

    def dead_hosts(self) -> int:
        """Hosts left out because their worker is gone."""
        return sum(host.dead for host in self._hosts.values())

    def _pick_host(self) -> _Host | None:
        """The least loaded host with room, if any."""
        cap = self.config.max_containers_per_host
        candidates = [
            host
            for host in self._hosts.values()
            if not host.dead and not host.probing and len(host.leases) < cap
        ]
        return min(candidates, key=lambda host: len(host.leases), default=None)

    # Containers

    async def acquire(
        self, lease_id: str, spec: ContainerSpec, wait_timeout: float | None
    ) -> dict[str, Any]:
        """Start a container for *spec* under the client-chosen *lease_id*.

        The start runs in its own task: a caller that goes away doesn't stop it
        (the client releases the container instead).
        """
        if self._shutting_down:
            raise ServiceFailure("service_unavailable", "the service is shutting down")
        if lease_id in self._leases:
            raise ServiceFailure("conflict", f"container {lease_id} already exists")
        lease = _Lease(lease_id, spec)
        self._leases[lease_id] = lease
        return await asyncio.shield(self._spawn(self._start(lease, wait_timeout)))

    def _check_wanted(self, lease: _Lease) -> None:
        if self._shutting_down:
            raise ServiceFailure("service_unavailable", "the service is shutting down")
        if lease.state is _State.STOPPING:  # released while starting
            raise ServiceFailure(
                "not_found", f"container {lease.lease_id} was released"
            )

    async def _wait_for_slot(self, lease: _Lease, wait_timeout: float | None) -> _Host:
        """Take a slot on the least loaded host, or wait in line to be handed one."""
        self._check_wanted(lease)
        host = None if self._waiting else self._pick_host()  # no cutting in line
        if host is not None:
            self._take(host, lease)
            return host
        lease.waiter = asyncio.get_running_loop().create_future()
        self._waiting[lease] = None
        self._wake()
        try:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(lease.waiter, wait_timeout)
        finally:
            self._waiting.pop(lease, None)
        # Handed a slot (even if the timeout fired just after)?
        if lease.host is not None:
            return lease.host
        self._check_wanted(lease)
        raise ServiceFailure(
            "acquire_timeout", f"no host had room within {wait_timeout} s"
        )

    async def _start(self, lease: _Lease, wait_timeout: float | None) -> dict[str, Any]:
        spec = lease.spec
        host: _Host | None = None
        started = False
        try:
            host = await self._wait_for_slot(lease, wait_timeout)
            self._starting += 1
            lease.plan = plan = await asyncio.wait_for(
                host.hooks.prepare(host.machine, spec), _HOOK_TIMEOUT
            )
            self._check_wanted(lease)
            name = f"{self._prefix}{next(self._names)}-{lease.lease_id[:8]}"
            lease.container = self._factory(host.machine, plan, spec, name)
            await lease.container.astart()
            self._check_wanted(lease)
            await asyncio.wait_for(
                host.hooks.started(host.machine, lease.container, plan),
                _HOOK_TIMEOUT,
            )
            self._check_wanted(lease)
            started = True
        except asyncio.CancelledError:  # abandoned at shutdown
            raise ServiceFailure(
                "service_unavailable", "the service shut down"
            ) from None
        except ServiceFailure:
            raise
        except Exception as error:
            if host is not None:
                await self._check_host(host, error)  # before its slot frees
            logger.warning(
                "starting container %s failed", lease.lease_id, exc_info=True
            )
            # A remote traceback can be long; its end says why.
            message = f"{type(error).__name__}: {error}"[-2000:]
            raise ServiceFailure("start_failed", message) from None
        finally:
            if host is not None:  # it held a slot: it was counted as starting
                self._starting -= 1
                self._last_activity = time.monotonic()
            if not started:
                await self._teardown(lease)
        lease.state = _State.RUNNING
        return {
            "id": lease.lease_id,
            "hostname": host.hostname,
            "workdir": plan.workdir,
            "info": {**plan.info, "instance_name": name},
        }

    def release(self, lease_id: str) -> None:
        """Stop a container in the background; unknown ids are fine."""
        lease = self._leases.get(lease_id)
        if lease is None or lease.state is _State.STOPPING:
            return
        if lease.state is _State.RUNNING:
            self._spawn(self._teardown(lease))
        lease.state = _State.STOPPING  # a start gives up at its next check
        if lease.waiter is not None and not lease.waiter.done():
            lease.waiter.set_result(None)  # or now, if it waits for room

    async def _teardown(self, lease: _Lease) -> None:
        """Kill the commands, stop the container, free the slot; never raises.

        A container that fails to stop may still run: it keeps its slot, and
        the cleanup hook doesn't run for it (it could remove what the container
        still uses).
        """
        lease.state = _State.STOPPING
        execs, lease.execs = lease.execs, {}
        for running in execs.values():
            running.drop()
        host = lease.host
        stopped = True
        try:
            # Skip the RPCs to a dead host, or past the shutdown budget.
            if host is not None and not host.dead and not self._abandoned:
                if lease.container is not None:
                    stopped = await self._stop(lease, host)
                if stopped and lease.plan is not None:
                    await self._best_effort(
                        "the cleanup hook",
                        host.hooks.cleanup(host.machine, lease.plan),
                        _HOOK_TIMEOUT,
                    )
        finally:
            self._leases.pop(lease.lease_id, None)
            if host is not None and stopped:
                host.leases.discard(lease.lease_id)
            self._wake()

    async def _stop(self, lease: _Lease, host: _Host) -> bool:
        """Stop the container, trying twice; return whether it stopped.

        After the second failure, check the host: its worker may be gone.
        """
        for attempt in (1, 2):
            try:
                await asyncio.wait_for(lease.container.astop(), _STOP_TIMEOUT)
                return True
            except Exception as error:
                logger.warning(
                    "stopping container %s failed (attempt %d of 2)",
                    lease.lease_id,
                    attempt,
                    exc_info=True,
                )
                if attempt == 2:
                    await self._check_host(host, error)
        if not host.dead:
            logger.warning(
                "container %s may still run on host %s: its slot stays taken",
                lease.lease_id,
                host.key,
            )
        return False

    async def _check_host(self, host: _Host, error: Exception) -> None:
        """After a start or stop failed on *host*: leave the host out if its
        worker is gone.

        Otherwise the empty-looking host would draw every new container. Starts
        and stops reach the worker through the container's actor: unless the
        worker answered (an ``ActorError``), ask its task pool, with no new
        containers going to the host meanwhile.
        """
        if host.dead or self._abandoned or _in_chain(error, ActorError):
            return
        host.probing += 1
        try:
            await asyncio.wait_for(host.machine.arun(["true"]), _PROBE_TIMEOUT)
        except Exception as probe_error:  # busy or flaky unless the pool is gone
            if _in_chain(probe_error, TaskPoolUnavailable):
                self._mark_dead(host)
        finally:
            host.probing -= 1
        self._wake()

    def _mark_dead(self, host: _Host) -> None:
        if not host.dead:
            host.dead = True
            logger.warning(
                "host %s (%s) is gone: no new containers go there",
                host.key,
                host.hostname,
            )

    @staticmethod
    async def _best_effort(what: str, work: Awaitable[Any], timeout: float) -> None:
        try:
            await asyncio.wait_for(work, timeout)
        except Exception:
            logger.warning("%s failed", what, exc_info=True)

    def _running(self, lease_id: str) -> _Lease:
        lease = self._leases.get(lease_id)
        if lease is None or lease.state is not _State.RUNNING:
            raise ServiceFailure("not_found", f"container {lease_id} is not running")
        return lease

    # Commands

    def start_exec(
        self,
        lease_id: str,
        exec_id: str,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        input: bytes | None = None,
        timeout: float | None = None,
    ) -> None:
        """Start *argv* in a container under the client-chosen *exec_id*."""
        lease = self._running(lease_id)
        if exec_id in lease.execs:
            raise ServiceFailure("conflict", f"command {exec_id} already exists")
        task = self._spawn(self._run(lease, argv, cwd, env, input, timeout))
        lease.execs[exec_id] = _Exec(task)

    async def wait_exec(
        self, lease_id: str, exec_id: str, wait: float
    ) -> dict[str, Any] | None:
        """The command's result, waiting up to *wait* seconds; None if it still runs.

        A result (or error) stays available for a retried poll for :data:`RESULT_TTL`
        seconds after it is first returned, and until the container stops if
        it is never fetched.
        """
        lease = self._running(lease_id)
        running = lease.execs.get(exec_id)
        if running is None:
            raise ServiceFailure("not_found", f"no command {exec_id} in {lease_id}")
        task = running.task
        if not task.done():
            await asyncio.wait({task}, timeout=wait)
            if not task.done():
                return None
        if task.cancelled():
            raise ServiceFailure("not_found", f"command {exec_id} was killed")
        if running.expiry is None:
            running.expiry = asyncio.get_running_loop().call_later(
                RESULT_TTL, self._forget_exec, lease, exec_id, running
            )
        error = task.exception()
        if isinstance(error, ServiceFailure):
            raise ServiceFailure(error.kind, error.message)
        if error is not None:
            raise ServiceFailure("internal", f"{type(error).__name__}: {error}")
        return task.result()

    @staticmethod
    def _forget_exec(lease: _Lease, exec_id: str, running: _Exec) -> None:
        if lease.execs.get(exec_id) is running:  # not a later command with the same id
            del lease.execs[exec_id]
            running.drop()

    def kill_exec(self, lease_id: str, exec_id: str) -> None:
        """Kill a command (if it still runs) and forget it; unknown ids are fine."""
        lease = self._leases.get(lease_id)
        running = lease.execs.pop(exec_id, None) if lease is not None else None
        if running is not None:
            running.drop()  # cancelling Container.arun kills the command

    async def _run(
        self,
        lease: _Lease,
        argv: list[str],
        cwd: str | None,
        env: dict[str, str] | None,
        input: bytes | None,
        timeout: float | None,
    ) -> dict[str, Any]:
        assert lease.plan is not None
        try:
            result = await lease.container.arun(
                argv,
                cwd=cwd or lease.plan.workdir,
                env=env,
                input=input,
                timeout=timeout,
                check=False,
                text=False,
            )
            exit_code: int | None = result.returncode
            stdout, stderr, timed_out = result.stdout, result.stderr, False
        except TimeoutExpired as error:
            exit_code, timed_out = None, True
            stdout = _as_bytes(error.output)
            stderr = _as_bytes(error.stderr)
        except Exception as error:
            if not _in_chain(error, TaskPoolUnavailable) or lease.host is None:
                logger.warning(
                    "a command in container %s failed", lease.lease_id, exc_info=True
                )
                raise
            self._mark_dead(lease.host)
            raise ServiceFailure(
                "not_found",
                f"container {lease.lease_id} is gone: its host's worker died",
            ) from None
        limit = self.config.max_output_bytes
        return {
            "exit_code": exit_code,
            "stdout": stdout[:limit],
            "stderr": stderr[:limit],
            "timed_out": timed_out,
            "stdout_truncated": len(stdout) > limit,
            "stderr_truncated": len(stderr) > limit,
        }

    # Files

    async def write_file(self, lease_id: str, path: str, data: bytes) -> None:
        """Write *data* to *path* (relative to the workdir), creating parent dirs."""
        result = await self._run_helper(
            lease_id, ["sh", "-c", _WRITE, "sh", path], data
        )
        if result["exit_code"] != 0:
            raise ServiceFailure(
                "file", f"writing {path} failed: {_tail(result['stderr'])}"
            )

    async def _run_helper(
        self, lease_id: str, argv: list[str], input: bytes | None = None
    ) -> dict[str, Any]:
        """Run a short helper command; a container released meanwhile is not found."""
        lease = self._running(lease_id)
        try:
            result = await self._run(lease, argv, None, None, input, None)
        except Exception:
            if lease.state is _State.RUNNING:
                raise
        if lease.state is not _State.RUNNING:
            raise ServiceFailure("not_found", f"container {lease_id} was released")
        return result

    async def read_file(self, lease_id: str, path: str, max_bytes: int | None) -> bytes:
        """Return the contents of *path*, at most *max_bytes* of it."""
        limit = self.config.max_output_bytes
        count = limit + 1 if max_bytes is None else min(max_bytes, limit + 1)
        argv = ["sh", "-c", _READ, "sh", path, str(count)]
        result = await self._run_helper(lease_id, argv)
        if result["exit_code"] == _MISSING:
            raise ServiceFailure("file_not_found", f"{path}: No such file or directory")
        if result["exit_code"] != 0:
            raise ServiceFailure(
                "file", f"reading {path} failed: {_tail(result['stderr'])}"
            )
        if result["stdout_truncated"]:
            raise ServiceFailure(
                "file", f"{path} is larger than the service's output limit"
            )
        data: bytes = result["stdout"]
        return data

    # Status and shutdown

    def status(self) -> ContainerPoolStatus:
        """Slots and containers of the live hosts (dead ones aren't counted)."""
        live = {key: host for key, host in self._hosts.items() if not host.dead}
        total = self.config.max_containers_per_host * len(live)
        in_use = sum(len(host.leases) for host in live.values())
        return ContainerPoolStatus(
            total=total,
            in_use=in_use,
            available=total - in_use,
            hosts={
                key: HostStatus(host.hostname, len(host.leases))
                for key, host in live.items()
            },
            waiting=len(self._waiting),
        )

    async def shutdown(self, budget: float = _STOP_TIMEOUT) -> None:
        """Refuse new work, stop every container, tear hosts down; within *budget* s.

        Starts, stops and commands still running after 70% of the budget are
        abandoned (they skip their remaining RPCs); host teardown gets the rest.
        Calling it again waits for the first call. Cancelling a call cuts the
        shutdown short, host teardown included; the other calls then return.
        """
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.ensure_future(self._shutdown(budget))
        task = self._shutdown_task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():  # another call cut it short
                return
            task.cancel()  # this call was cancelled
            raise

    async def _shutdown(self, budget: float) -> None:
        # asyncio.timeout, not wait_for: with no time left, wait_for wouldn't
        # start stop_containers at all.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(0.7 * budget):
                await self.stop_containers()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(max(1.0, 0.3 * budget)):
                await self.teardown_hosts()

    async def stop_containers(self) -> None:
        """Refuse new work and stop every container. Cancelling it abandons the
        starts, stops and commands still running: they skip their RPCs."""
        self._shutting_down = True
        for lease_id in list(self._leases):  # waiting acquires give up too
            self.release(lease_id)
        pending = [task for task in self._tasks if not task.done()]
        try:
            if pending:
                await asyncio.wait(pending)
        finally:
            leftover = [task for task in self._tasks if not task.done()]
            if leftover:
                logger.warning(
                    "abandoning %d container starts, stops and commands", len(leftover)
                )
                self._abandoned = True
                for task in leftover:
                    task.cancel()

    async def teardown_hosts(self) -> None:
        """Run the live hosts' ``teardown_host`` hooks; cancelling it cancels them
        without waiting for them to unwind."""
        loop = asyncio.get_running_loop()
        tasks = [
            loop.create_task(self._teardown_host(host))
            for host in self._hosts.values()
            if not host.dead  # nothing answers there
        ]
        try:
            if tasks:
                await asyncio.wait(tasks)
        finally:
            for task in tasks:
                task.cancel()

    async def _teardown_host(self, host: _Host) -> None:
        try:
            await asyncio.wait_for(
                host.hooks.teardown_host(host.machine), _HOOK_TIMEOUT
            )
        except Exception:
            logger.warning("tearing down host %s failed", host.key, exc_info=True)


def _in_chain(error: BaseException, kind: type[BaseException]) -> bool:
    """Whether *error*, or one it was raised from, is a *kind*.

    ``TaskPoolUnavailable``: the host's worker is gone.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, kind):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _as_bytes(output: Any) -> bytes:
    if output is None:
        return b""
    return output.encode() if isinstance(output, str) else bytes(output)
