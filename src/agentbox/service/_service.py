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


"""The container service actor: owns hosts and containers, serves client calls.

Every endpoint takes an explicit response port, starts one task, and returns:
Monarch runs an actor's messages one at a time, so this is what lets one
service run many commands at once. Each task replies exactly once, with
``("ok", value)`` or ``("err", kind, args)``; :mod:`agentbox.service.client`
turns the error kinds into exceptions.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import itertools
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agentbox.actors.container import Container
from agentbox.actors.machine import Machine
from agentbox.actors.mesh_schema import is_agentbox_failure
from agentbox.remote.subprocess import CompletedProcess, TimeoutExpired
from agentbox.service import _token
from agentbox.service._placement import Placement
from agentbox.service._types import (
    ContainerSpec,
    HostStatus,
    ServiceConfig,
    ServiceStatus,
)
from agentbox.service.hooks import ContainerHooks, ContainerPlan
from agentbox.tasks.pool import _TaskPoolUnavailable
from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError
from monarch.actor import Actor, endpoint, Port

logger = logging.getLogger(__name__)

# Mesh and actor name. Deliberately not ``agentbox_``-prefixed: a failure of
# the service itself must not be mistaken for a worker co-symptom and dropped.
SERVICE_NAME = "container_service"

_STOP_TIMEOUT = 120.0
_RELEASE_TIMEOUT = 30.0
_HOOK_TIMEOUT = 120.0
_REAP_INTERVAL = 10.0
_MAX_TOMBSTONES = 200_000

# Shell snippets for the file methods; "$1" is the path.
_WRITE = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
_READ = 'test -f "$1" || { echo "no such file: $1" >&2; exit 2; }; head -c "$2" -- "$1"'
_READ_ALL = 'cat -- "$1"'

ContainerFactory = Callable[[Machine, ContainerPlan, ContainerSpec], Any]


class _Fail(Exception):
    """An error for the client, sent as ``("err", kind, args)``."""

    def __init__(self, kind: str, *args: Any) -> None:
        super().__init__(kind, *args)
        self.kind = kind
        self.details = args


class _State(Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    GONE = "gone"


@dataclass(eq=False)
class _Lease:
    lease_id: str
    spec: ContainerSpec
    state: _State = _State.STARTING
    host: str | None = None
    plan: ContainerPlan | None = None
    prepared: bool = False
    container: Any = None
    expires: float | None = None
    released: bool = False
    start_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    calls: dict[str, asyncio.Task[None]] = field(default_factory=dict)


@dataclass(eq=False)
class _Host:
    key: str
    machine: Machine
    hooks: ContainerHooks
    hostname: str
    dead: bool = False
    leases: set[str] = field(default_factory=set)


def _apptainer_container(
    machine: Machine, plan: ContainerPlan, spec: ContainerSpec
) -> Container:
    return Container(
        machine,
        plan.image,
        instance_name=plan.instance_name,
        options=plan.options,
        env=plan.env or None,
        start_timeout=spec.start_timeout,
    )


async def _value(value: Any) -> Any:
    return value


async def _raise(fail: _Fail) -> Any:
    raise fail


class ContainerService(Actor):
    """Owns hosts and containers and serves :class:`AgentBoxClient` calls.

    Start it with :func:`agentbox.service.start_container_service` (or the
    ``python -m agentbox.service serve`` runner), not directly.
    """

    def __init__(
        self,
        config: ServiceConfig | None = None,
        hooks: ContainerHooks | None = None,
        container_factory: ContainerFactory | None = None,
    ) -> None:
        self._config = config or ServiceConfig()
        self._hooks = hooks or ContainerHooks()
        self._factory = container_factory or _apptainer_container
        self._prefix = self._config.instance_prefix or f"ab-{uuid.uuid4().hex[:8]}-"
        self._placement = Placement(self._config)
        self._hosts: dict[str, _Host] = {}
        self._leases: dict[str, _Lease] = {}
        self._tombstones: OrderedDict[str, str] = OrderedDict()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._capacity: asyncio.Condition | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._context: contextvars.Context | None = None
        self._waiting = 0
        self._requests = 0
        self._last_request: float | None = None
        self._shutting_down = False
        self._adding: set[str] = set()
        self._dead_keys: set[str] = set()
        self._shutdown_task: asyncio.Task[None] | None = None
        self._reaper: asyncio.Task[None] | None = None
        self._names = itertools.count()

    # Plumbing

    def _spawn(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        loop = self._loop or asyncio.get_running_loop()
        task = loop.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _serve(
        self, port: Port[Any], work: Awaitable[Any], *, request: bool = True
    ) -> asyncio.Task[Any]:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            # The actor's context, for callbacks scheduled from other threads.
            self._context = contextvars.copy_context()
        if request:
            self._requests += 1
            self._last_request = time.monotonic()
        replied = [False]
        task = self._spawn(self._reply(port, work, replied))

        def reply_if_cancelled(task: asyncio.Task[Any]) -> None:
            # A task cancelled before its first step never runs _reply.
            if not replied[0]:
                if asyncio.iscoroutine(work):
                    work.close()
                self._send(port, ("err", "unavailable", ("cancelled",)), replied)

        task.add_done_callback(reply_if_cancelled)
        return task

    async def _reply(
        self, port: Port[Any], work: Awaitable[Any], replied: list[bool]
    ) -> None:
        try:
            reply: tuple[Any, ...] = ("ok", await work)
        except _Fail as fail:
            reply = ("err", fail.kind, fail.details)
        except asyncio.CancelledError:
            # Commands are cancelled by their client (which no longer waits for
            # this reply), by a release, or because their host died.
            reply = ("err", "unavailable", ("cancelled",))
        except BaseException as error:  # noqa: B036 - always reply
            logger.exception("container service request failed")
            reply = ("err", "internal", (f"{type(error).__name__}: {error}",))
        self._send(port, reply, replied)

    def _send(
        self, port: Port[Any], reply: tuple[Any, ...], replied: list[bool]
    ) -> None:
        replied[0] = True
        try:
            port.send(reply)
        except Exception:
            logger.debug("dropping a reply nobody waits for", exc_info=True)

    def _notify(self) -> None:
        cond = self._capacity
        if cond is None:
            return

        async def wake() -> None:
            async with cond:
                cond.notify_all()

        self._spawn(wake())

    def _tombstone(self, lease_id: str, reason: str) -> None:
        self._tombstones[lease_id] = reason
        while len(self._tombstones) > _MAX_TOMBSTONES:
            self._tombstones.popitem(last=False)

    def _running(self, lease_id: str) -> _Lease:
        lease = self._leases.get(lease_id)
        if lease is not None and lease.state is _State.RUNNING:
            return lease
        reason = self._tombstones.get(lease_id)
        if reason is None and lease is not None:
            reason = lease.state.value
        if reason is not None:
            raise _Fail("unavailable", f"container {lease_id} is {reason}")
        raise _Fail("not_found", f"unknown container {lease_id}")

    # Hosts

    @endpoint(explicit_response_port=True)
    async def publish_self(self, port: Port[str], mesh: Any) -> None:
        """Publish this service (*mesh* is its own actor mesh); reply with the token."""
        self._serve(port, self._publish(mesh), request=False)

    async def _publish(self, mesh: Any) -> str:
        return _token.publish(mesh)

    @endpoint(explicit_response_port=True)
    async def add_host(self, port: Port[str], key: str, proc_mesh: Any) -> None:
        """Start using a single-proc mesh on a new host; reply with its hostname."""
        self._serve(port, self._add_host(key, proc_mesh), request=False)

    async def _add_host(self, key: str, proc_mesh: Any) -> str:
        if key in self._hosts:
            raise _Fail("internal", f"host {key} was already added")
        self._adding.add(key)
        try:
            machine = await Machine.acreate(
                proc_mesh, task_pool_capacity=self._config.effective_task_pool_capacity
            )
            hostname = await machine.ahostname()
            host = _Host(key, machine, copy.deepcopy(self._hooks), hostname)
            host.dead = key in self._dead_keys
            self._hosts[key] = host
            if not host.dead:
                await asyncio.wait_for(host.hooks.setup_host(machine), _HOOK_TIMEOUT)
        except BaseException as error:
            logger.exception("adding host %s failed", key)
            self._placement.add_host(key, live=False)  # counts as dead
            if key in self._hosts:
                self._mark_dead(key, f"setup failed: {error}")
            raise _Fail("start", f"adding host {key} failed: {error}") from None
        finally:
            self._adding.discard(key)
        if host.dead:
            # It died while being added (e.g. its worker was reported dead).
            self._placement.add_host(key, live=False)
            host.machine._take_containers()
            self._spawn(self._release_machine(host))
            raise _Fail("unavailable", f"host {hostname} died while being added")
        self._placement.add_host(key)
        logger.info("host %s (%s) added", key, hostname)
        self._notify()
        return hostname

    @endpoint(explicit_response_port=True)
    async def mark_dead(self, port: Port[None], key: str, reason: str) -> None:
        """Stop using a host (e.g. its worker died); its containers are forgotten."""
        self._mark_dead(key, reason)
        self._serve(port, _value(None), request=False)

    def _mark_dead(self, key: str, reason: str) -> None:
        self._dead_keys.add(key)
        host = self._hosts.get(key)
        if host is None or host.dead:
            return
        host.dead = True
        if key in self._adding:
            return  # _add_host finishes the job
        logger.warning("host %s (%s) is dead: %s", key, host.hostname, reason)
        self._placement.mark_dead(key)
        for lease_id in list(host.leases):
            lease = self._leases.pop(lease_id, None)
            if lease is None:
                continue
            lease.state = _State.GONE
            self._tombstone(lease_id, f"lost: host {host.hostname} died")
            for task in list(lease.calls.values()):
                task.cancel()
            for pending in (lease.start_task, lease.stop_task):
                if pending is not None and not pending.done():
                    pending.cancel()
        host.leases.clear()
        # Don't let releasing the Machine try to stop containers on a dead host.
        host.machine._take_containers()
        self._spawn(self._release_machine(host))
        self._notify()

    async def _release_machine(self, host: _Host) -> None:
        try:
            await asyncio.wait_for(host.machine.arelease(), _RELEASE_TIMEOUT)
        except BaseException:
            logger.debug("releasing host %s failed", host.key, exc_info=True)

    def _host_failed(self, host: _Host, error: BaseException) -> None:
        if isinstance(error, (_TaskPoolUnavailable, SupervisionError)):
            self._mark_dead(host.key, f"{type(error).__name__}: {error}")
            raise _Fail("unavailable", f"lost: host {host.hostname} died")

    # Leases

    @endpoint(explicit_response_port=True)
    async def acquire(
        self,
        port: Port[dict[str, Any]],
        lease_id: str,
        spec: ContainerSpec,
        wait_timeout: float | None,
    ) -> None:
        """Start a container for *spec*; reply with its hostname, workdir and info."""
        if lease_id in self._leases or lease_id in self._tombstones:
            self._serve(port, _raise(_Fail("internal", f"lease {lease_id} exists")))
            return
        # Registered before any await, so a release that follows from the same
        # client (Monarch keeps per-sender order) finds it.
        lease = _Lease(lease_id, spec)
        self._leases[lease_id] = lease
        lease.start_task = self._serve(port, self._acquire(lease, wait_timeout))

    async def _acquire(
        self, lease: _Lease, wait_timeout: float | None
    ) -> dict[str, Any]:
        self._ensure_reaper()
        try:
            host = await self._wait_for_slot(lease, wait_timeout)
        except BaseException:
            self._leases.pop(lease.lease_id, None)
            self._tombstone(lease.lease_id, "never started")
            raise
        spec = lease.spec
        plan = ContainerPlan(
            image=spec.image,
            options=spec.options,
            env=dict(spec.env),
            instance_name=f"{self._prefix}{next(self._names)}-{lease.lease_id[:8]}",
            workdir=spec.workdir,
        )
        try:
            plan = await host.hooks.prepare(host.machine, spec, plan)
            lease.plan = plan
            lease.prepared = True
            self._check_alive(lease, host)
            lease.container = self._factory(host.machine, plan, spec)
            await lease.container.astart()
            self._check_alive(lease, host)
            await host.hooks.started(host.machine, lease.container, plan)
            self._check_alive(lease, host)
        except BaseException as error:
            fail = self._start_failure(lease, host, error)
            await self._abort_start(lease, host)
            raise fail from None
        lease.state = _State.RUNNING
        max_age = spec.max_age or self._config.default_max_age
        lease.expires = time.monotonic() + max_age if max_age else None
        return {
            "hostname": host.hostname,
            "workdir": plan.workdir,
            "info": {**plan.info, "instance_name": plan.instance_name},
        }

    async def _wait_for_slot(self, lease: _Lease, wait_timeout: float | None) -> _Host:
        if self._capacity is None:
            self._capacity = asyncio.Condition()
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        self._waiting += 1
        try:
            async with self._capacity:
                while True:
                    if self._shutting_down:
                        raise _Fail("service", "the service is shutting down")
                    if lease.released:
                        raise _Fail("unavailable", "released before it started")
                    placement = self._placement
                    key = placement.pick(lease.spec)
                    if key is not None:
                        placement.reserve(key, lease.spec)
                        host = self._hosts[key]
                        lease.host = key
                        host.leases.add(lease.lease_id)
                        return host
                    if placement.dead_fraction() > self._config.max_dead_fraction:
                        dead = placement.num_hosts - placement.num_live
                        raise _Fail(
                            "service", f"{dead} of {placement.num_hosts} hosts are dead"
                        )
                    remaining = (
                        None if deadline is None else deadline - time.monotonic()
                    )
                    if remaining is not None and remaining <= 0:
                        raise _Fail(
                            "acquire_timeout",
                            f"no host had capacity within {wait_timeout} s",
                        )
                    try:
                        await asyncio.wait_for(self._capacity.wait(), remaining)
                    except TimeoutError:
                        pass
        finally:
            self._waiting -= 1

    def _check_alive(self, lease: _Lease, host: _Host) -> None:
        if host.dead:
            raise _Fail("unavailable", f"lost: host {host.hostname} died")
        if self._shutting_down:
            raise _Fail("service", "the service is shutting down")
        if lease.released:
            raise _Fail("unavailable", "released before it started")

    def _start_failure(self, lease: _Lease, host: _Host, error: BaseException) -> _Fail:
        if isinstance(error, _Fail):
            return error
        if host.dead or isinstance(error, (_TaskPoolUnavailable, SupervisionError)):
            self._mark_dead(host.key, f"{type(error).__name__}: {error}")
            return _Fail("unavailable", f"lost: host {host.hostname} died")
        if isinstance(error, asyncio.CancelledError):
            return _Fail("unavailable", "cancelled")
        logger.warning(
            "starting a container on %s failed", host.hostname, exc_info=error
        )
        return _Fail("start", f"{type(error).__name__}: {error}")

    async def _abort_start(self, lease: _Lease, host: _Host) -> None:
        """Undo a failed start; never raises."""
        lease.state = _State.GONE
        self._leases.pop(lease.lease_id, None)
        if lease.lease_id not in self._tombstones:
            self._tombstone(lease.lease_id, "failed to start")
        if host.dead:
            return
        host.leases.discard(lease.lease_id)
        if lease.container is not None:
            await self._stop_container(host, lease.container)
        try:
            if lease.prepared and lease.plan is not None and not host.dead:
                await asyncio.wait_for(
                    host.hooks.cleanup(host.machine, lease.plan), _HOOK_TIMEOUT
                )
        except BaseException:
            logger.warning("cleanup hook after a failed start failed", exc_info=True)
        self._placement.release(host.key, lease.spec)
        self._notify()

    @endpoint(explicit_response_port=True)
    async def release(self, port: Port[None], lease_id: str) -> None:
        """Stop a container; releasing an unknown or released id does nothing."""
        lease = self._leases.get(lease_id)
        if lease is None:
            self._serve(port, _value(None))
        elif lease.state is _State.STARTING:
            lease.released = True
            self._notify()
            self._serve(port, _value(None))
        else:
            self._serve(port, self._stop(lease, "released"))

    async def _stop(self, lease: _Lease, reason: str) -> None:
        if lease.stop_task is None:
            lease.stop_task = self._spawn(self._do_stop(lease, reason))
        stop_task = lease.stop_task
        try:
            await asyncio.shield(stop_task)
        except asyncio.CancelledError:
            # The stop was cut short because the host died: the container is
            # gone either way. Only our own cancellation propagates.
            if not stop_task.cancelled():
                raise

    async def _do_stop(self, lease: _Lease, reason: str) -> None:
        lease.state = _State.STOPPING
        self._tombstone(lease.lease_id, reason)
        for task in list(lease.calls.values()):
            task.cancel()
        host = self._hosts.get(lease.host or "")
        try:
            if host is not None and not host.dead and lease.container is not None:
                await self._stop_container(host, lease.container)
                if lease.prepared and lease.plan is not None and not host.dead:
                    try:
                        await asyncio.wait_for(
                            host.hooks.cleanup(host.machine, lease.plan), _HOOK_TIMEOUT
                        )
                    except BaseException:
                        logger.warning("cleanup hook failed", exc_info=True)
        finally:
            lease.state = _State.GONE
            self._leases.pop(lease.lease_id, None)
            if host is not None and not host.dead:
                host.leases.discard(lease.lease_id)
                self._placement.release(host.key, lease.spec)
            self._notify()

    async def _stop_container(self, host: _Host, container: Any) -> None:
        """Stop a container and its actor; never raises."""
        try:
            await asyncio.wait_for(container.astop(), _STOP_TIMEOUT)
        except BaseException as error:
            if isinstance(error, (_TaskPoolUnavailable, SupervisionError)):
                self._mark_dead(host.key, f"{type(error).__name__}: {error}")
            else:
                logger.warning("stopping %s failed", container, exc_info=True)
        # Container.astop leaves its actor running; the service doesn't own the
        # proc, so nothing else would ever reclaim it.
        mesh = getattr(container, "_actor_mesh", None)
        if mesh is not None and not host.dead:
            container._actor_mesh = None
            try:
                await asyncio.wait_for(Machine._astop_mesh(mesh), _RELEASE_TIMEOUT)
            except BaseException:
                logger.debug("stopping a container actor failed", exc_info=True)

    def _ensure_reaper(self) -> None:
        if self._reaper is None:
            self._reaper = self._spawn(self._reap())

    async def _reap(self) -> None:
        while not self._shutting_down:
            await asyncio.sleep(_REAP_INTERVAL)
            now = time.monotonic()
            for lease in list(self._leases.values()):
                if (
                    lease.state is _State.RUNNING
                    and lease.expires is not None
                    and now > lease.expires
                ):
                    logger.info("container %s expired", lease.lease_id)
                    self._spawn(self._stop(lease, "expired"))

    # Commands and files

    def _start_call(
        self,
        port: Port[Any],
        call_id: str,
        lease_id: str,
        work: Callable[[_Lease], Any],
    ) -> None:
        try:
            lease = self._running(lease_id)
        except _Fail as fail:
            self._serve(port, _raise(fail))
            return
        task = self._serve(port, work(lease))
        lease.calls[call_id] = task
        task.add_done_callback(lambda _: lease.calls.pop(call_id, None))

    @endpoint(explicit_response_port=True)
    async def run(
        self,
        port: Port[tuple[int, Any, Any]],
        call_id: str,
        lease_id: str,
        argv: list[str],
        cwd: str | None,
        env: dict[str, str] | None,
        input: str | bytes | None,
        timeout: float | None,
        text: bool,
    ) -> None:
        """Run *argv* in a container; reply with ``(returncode, stdout, stderr)``.

        Plain fields, not a ``CompletedProcess``: AgentBox's subprocess module
        is pickled by value, so the client would get a copy of its classes.
        """
        self._start_call(
            port,
            call_id,
            lease_id,
            lambda lease: self._run_fields(lease, argv, cwd, env, input, timeout, text),
        )

    async def _run_fields(self, lease: _Lease, *args: Any) -> tuple[int, Any, Any]:
        result = await self._run(lease, *args)
        return result.returncode, result.stdout, result.stderr

    async def _run(
        self,
        lease: _Lease,
        argv: list[str],
        cwd: str | None,
        env: dict[str, str] | None,
        input: str | bytes | None,
        timeout: float | None,
        text: bool,
    ) -> CompletedProcess[Any]:
        host = self._hosts[lease.host or ""]
        assert lease.plan is not None
        try:
            result = await lease.container.arun(
                argv,
                cwd=cwd or lease.plan.workdir,
                env=env,
                input=input,
                timeout=timeout,
                check=False,
                text=text,
            )
        except TimeoutExpired as error:
            raise _Fail("timeout", error.timeout, error.output, error.stderr) from None
        except asyncio.CancelledError:
            if lease.state is not _State.RUNNING:
                raise _Fail(
                    "unavailable",
                    f"container {lease.lease_id} is "
                    f"{self._tombstones.get(lease.lease_id, 'gone')}",
                ) from None
            raise
        except Exception as error:
            self._host_failed(host, error)
            if lease.state is not _State.RUNNING:
                raise _Fail(
                    "unavailable", f"container {lease.lease_id} is gone"
                ) from None
            raise
        return CompletedProcess(argv, result.returncode, result.stdout, result.stderr)

    @endpoint(explicit_response_port=True)
    async def cancel(self, port: Port[None], call_id: str) -> None:
        """Cancel a running command (its client stopped waiting)."""
        for lease in self._leases.values():
            task = lease.calls.get(call_id)
            if task is not None:
                task.cancel()
                break
        self._serve(port, _value(None), request=False)

    @endpoint(explicit_response_port=True)
    async def write_bytes(
        self, port: Port[None], call_id: str, lease_id: str, path: str, data: bytes
    ) -> None:
        """Write *data* to *path* in a container, creating parent directories."""
        self._start_call(
            port, call_id, lease_id, lambda lease: self._write(lease, path, data)
        )

    async def _write(self, lease: _Lease, path: str, data: bytes) -> None:
        result = await self._run(
            lease, ["sh", "-c", _WRITE, "sh", path], None, None, data, None, False
        )
        if result.returncode != 0:
            raise _Fail("file", f"writing {path} failed: {_tail(result.stderr)}")

    @endpoint(explicit_response_port=True)
    async def read_bytes(
        self,
        port: Port[bytes],
        call_id: str,
        lease_id: str,
        path: str,
        max_bytes: int | None,
    ) -> None:
        """Reply with the contents of *path* in a container."""
        self._start_call(
            port, call_id, lease_id, lambda lease: self._read(lease, path, max_bytes)
        )

    async def _read(self, lease: _Lease, path: str, max_bytes: int | None) -> bytes:
        if max_bytes is None:
            argv = ["sh", "-c", _READ_ALL, "sh", path]
        else:
            argv = ["sh", "-c", _READ, "sh", path, str(max_bytes + 1)]
        result = await self._run(lease, argv, None, None, None, None, False)
        if result.returncode != 0:
            raise _Fail("file", f"reading {path} failed: {_tail(result.stderr)}")
        data: bytes = result.stdout
        if max_bytes is not None and len(data) > max_bytes:
            raise _Fail("file", f"{path} is larger than max_bytes={max_bytes}")
        return data

    # Status and shutdown

    @endpoint(explicit_response_port=True)
    async def status(self, port: Port[ServiceStatus]) -> None:
        """Reply with a :class:`ServiceStatus`."""
        self._serve(port, _value(self._status()), request=False)

    def _status(self) -> ServiceStatus:
        placement = self._placement
        total = placement.total_slots()
        in_use = placement.in_use()
        busy = any(
            lease.calls or lease.state is _State.STARTING
            for lease in self._leases.values()
        )
        if self._last_request is None:
            idle = None
        elif busy:
            idle = 0.0
        else:
            idle = time.monotonic() - self._last_request
        return ServiceStatus(
            total=total,
            in_use=in_use,
            available=max(0, total - in_use),
            hosts={
                key: HostStatus(host.hostname, not host.dead, len(host.leases))
                for key, host in self._hosts.items()
            },
            waiting=self._waiting,
            requests=self._requests,
            idle_seconds=idle,
            shutting_down=self._shutting_down,
        )

    @endpoint(explicit_response_port=True)
    async def shutdown(self, port: Port[None]) -> None:
        """Stop every container and tear the hosts down; reply when done."""
        if self._shutdown_task is None:
            self._shutdown_task = self._spawn(self._shutdown())
        self._serve(port, asyncio.shield(self._shutdown_task), request=False)

    async def _shutdown(self) -> None:
        self._shutting_down = True
        self._notify()
        leases = list(self._leases.values())
        for lease in leases:
            if lease.state is _State.STARTING:
                lease.released = True
        await asyncio.gather(
            *(
                self._stop(lease, "stopped: the service shut down")
                for lease in leases
                if lease.state in (_State.RUNNING, _State.STOPPING)
            ),
            return_exceptions=True,
        )
        starting = [
            lease.start_task
            for lease in leases
            if lease.start_task is not None and not lease.start_task.done()
        ]
        if starting:
            await asyncio.wait(starting, timeout=_STOP_TIMEOUT)
        live = [host for host in self._hosts.values() if not host.dead]
        await asyncio.gather(
            *(self._teardown_host(host) for host in live), return_exceptions=True
        )
        await asyncio.gather(
            *(self._release_machine(host) for host in live), return_exceptions=True
        )
        if self._reaper is not None:
            self._reaper.cancel()

    async def _teardown_host(self, host: _Host) -> None:
        try:
            await asyncio.wait_for(
                host.hooks.teardown_host(host.machine), _HOOK_TIMEOUT
            )
        except BaseException:
            logger.warning("teardown of host %s failed", host.key, exc_info=True)

    # Monarch fault hooks

    def __supervise__(self, failure: Any) -> bool:
        for host in self._hosts.values():
            if not host.dead and host.machine.owns_failure(failure):
                if self._loop is not None:
                    self._loop.call_soon_threadsafe(
                        self._mark_dead,
                        host.key,
                        "one of its AgentBox actors failed",
                        context=self._context,
                    )
                return True
        return is_agentbox_failure(failure)

    def _handle_delivery_failure_event(self, message: Any) -> bool:
        # A reply to a client that went away (or a stop RPC racing a host's
        # death) must never fail the service, whatever the failure kind.
        logger.debug("absorbing a delivery failure: %s", message)
        return True


def _tail(stderr: str | bytes | None, limit: int = 300) -> str:
    if stderr is None:
        return ""
    text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
    return text.strip()[-limit:]
