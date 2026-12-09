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

A host whose worker died is left out once a container start there fails
(``_worker_gone``). TODO: detect dead hosts sooner and replace them (with
client-side retries); stop containers by age or idleness; per-host CPU/memory budgets (e.g. to leave a
colocated program its memory); spread copies of a task across hosts.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import functools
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

if TYPE_CHECKING:
    from agentbox.actors.machine import Machine

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

_STOP_TIMEOUT = 120.0
_HOOK_TIMEOUT = 120.0
_SETUP_TIMEOUT = 300.0
_DEFAULT_START_TIMEOUT = 600.0
# A fetched result stays this long, so a client that retries a poll whose answer
# it lost still gets it (longer than the client's retry window).
RESULT_TTL = 240.0

# Shell snippets for files; "$1" is the path.
_WRITE = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
_MISSING = 66  # the read snippet's exit code for a missing file
_READ = f'test -e "$1" || exit {_MISSING}; head -c "$2" -- "$1"'


class ServiceFailure(Exception):
    """A request failure with a REST API error kind (see ``_handlers.STATUS``)."""

    def __init__(self, kind: str, message: str, missing: bool = False) -> None:
        super().__init__(message)
        self.kind, self.message, self.missing = kind, message, missing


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

        class WritableBoxes(ProvisionHooks):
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
    ``setup_host``, 2 min for the others): push blocking work to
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
        abandoned at a shutdown past its budget (:meth:`teardown_host` must
        clean up what they leave).
        """

    async def teardown_host(self, machine: Machine) -> None:
        """Undo :meth:`setup_host` when the service shuts down."""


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
        self._waiters: collections.deque[asyncio.Future[None]] = collections.deque()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._shutting_down = False
        self._shutdown_task: asyncio.Future[None] | None = None
        # Past the shutdown budget: skip RPCs and hook calls.
        self._abandoned = False
        self._last_request: float | None = None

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
        """Let waiting acquires look for room again, oldest first."""
        waiters, self._waiters = self._waiters, collections.deque()
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    # Activity, for the runner's idle exit

    def note_request(self) -> None:
        """Count a request (clients that run commands poll at least every minute)."""
        self._last_request = time.monotonic()

    def idle_seconds(self) -> float | None:
        """Seconds since the last request started; None before the first."""
        if self._last_request is None:
            return None
        return time.monotonic() - self._last_request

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

    def _pick_host(self) -> _Host | None:
        """The least loaded host with room, if any."""
        cap = self.config.max_containers_per_host
        candidates = [
            host
            for host in self._hosts.values()
            if not host.dead and len(host.leases) < cap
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
        loop = asyncio.get_running_loop()
        deadline = None if wait_timeout is None else loop.time() + wait_timeout
        while True:
            self._check_wanted(lease)
            host = self._pick_host()
            if host is not None:
                host.leases.add(lease.lease_id)
                lease.host = host
                return host
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                raise ServiceFailure(
                    "acquire_timeout", f"no host had room within {wait_timeout} s"
                )
            waiter = loop.create_future()
            self._waiters.append(waiter)
            try:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(waiter, remaining)
            finally:
                with contextlib.suppress(ValueError):
                    self._waiters.remove(waiter)

    async def _start(self, lease: _Lease, wait_timeout: float | None) -> dict[str, Any]:
        spec = lease.spec
        host: _Host | None = None
        try:
            host = await self._wait_for_slot(lease, wait_timeout)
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
        except BaseException as error:
            await self._teardown(lease)
            if isinstance(error, asyncio.CancelledError):  # abandoned at shutdown
                raise ServiceFailure(
                    "service_unavailable", "the service shut down"
                ) from None
            if isinstance(error, ServiceFailure) or not isinstance(error, Exception):
                raise
            logger.warning(
                "starting container %s failed", lease.lease_id, exc_info=True
            )
            if host is not None and not host.dead and _worker_gone(error):
                # Otherwise the empty-looking host would draw every new container.
                host.dead = True
                logger.warning(
                    "host %s (%s) is gone: no new containers go there",
                    host.key,
                    host.hostname,
                )
            raise ServiceFailure(
                "start_failed", f"{type(error).__name__}: {error}"
            ) from None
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
        self._wake()

    async def _teardown(self, lease: _Lease) -> None:
        """Kill the commands, stop the container, free the slot; never raises."""
        lease.state = _State.STOPPING
        execs, lease.execs = lease.execs, {}
        for running in execs.values():
            running.drop()
        host = lease.host
        try:
            if lease.container is not None:
                await self._best_effort(
                    f"stopping {lease.container}", lease.container.astop, _STOP_TIMEOUT
                )
            if host is not None and lease.plan is not None:
                await self._best_effort(
                    "the cleanup hook",
                    functools.partial(host.hooks.cleanup, host.machine, lease.plan),
                    _HOOK_TIMEOUT,
                )
        finally:
            self._leases.pop(lease.lease_id, None)
            if host is not None:
                host.leases.discard(lease.lease_id)
            self._wake()

    async def _best_effort(
        self, what: str, call: Callable[[], Awaitable[Any]], timeout: float
    ) -> None:
        if self._abandoned:  # skip RPCs past the shutdown budget
            return
        try:
            await asyncio.wait_for(call(), timeout)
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
            raise ServiceFailure(
                "file", f"{path}: No such file or directory", missing=True
            )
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
            waiting=len(self._waiters),
        )

    async def shutdown(self, budget: float = _STOP_TIMEOUT) -> None:
        """Refuse new work, stop every container, tear hosts down; within *budget* s.

        Starts, stops and commands still running after 70% of the budget are
        abandoned (they skip their remaining RPCs); host teardown gets the rest.
        Calling it again waits for the first call.
        """
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.ensure_future(self._shutdown(budget))
        await asyncio.shield(self._shutdown_task)

    async def _shutdown(self, budget: float) -> None:
        self._shutting_down = True
        self._wake()
        for lease_id in list(self._leases):
            self.release(lease_id)
        pending = [task for task in self._tasks if not task.done()]
        if pending:
            await asyncio.wait(pending, timeout=0.7 * budget)
        self.abandon()
        # Not service tasks: abandon() (e.g. on a signal) must not cut them off.
        loop = asyncio.get_running_loop()
        teardowns = [
            loop.create_task(self._teardown_host(host)) for host in self._hosts.values()
        ]
        if teardowns:
            _, late = await asyncio.wait(teardowns, timeout=max(1.0, 0.3 * budget))
            for task in late:
                task.cancel()

    def abandon(self) -> None:
        """Cancel starts, stops and commands still running; they skip their RPCs."""
        leftover = [task for task in self._tasks if not task.done()]
        if leftover:
            logger.warning(
                "abandoning %d container starts, stops and commands", len(leftover)
            )
            self._abandoned = True
            for task in leftover:
                task.cancel()

    async def _teardown_host(self, host: _Host) -> None:
        try:
            await asyncio.wait_for(
                host.hooks.teardown_host(host.machine), _HOOK_TIMEOUT
            )
        except Exception:
            logger.warning("tearing down host %s failed", host.key, exc_info=True)


def _worker_gone(error: BaseException) -> bool:
    """Whether *error* (or one it was raised from) says the host's worker is gone."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, TaskPoolUnavailable):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _as_bytes(output: Any) -> bytes:
    if output is None:
        return b""
    return output.encode() if isinstance(output, str) else bytes(output)
