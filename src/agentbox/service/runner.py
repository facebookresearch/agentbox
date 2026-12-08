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


"""Start a container service.

* :func:`start_container_service` spawns the service actor next to the calling
  Monarch client, over proc meshes the caller already has (e.g. one proc per
  host of its own job).
* :func:`serve` is the standalone runner behind ``python -m agentbox.service
  serve``: it owns an :class:`AgentBoxManager`, leases its workers for the
  service, publishes the token, and shuts everything down on ``SIGTERM``, on
  request, when idle, or when the service fails.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import shlex
import signal
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

from agentbox.actors.mesh_schema import base_name, failure_mesh_name
from agentbox.service._service import ContainerFactory, ContainerService, SERVICE_NAME
from agentbox.service._types import ServiceConfig, ServiceStatus
from agentbox.service.client import _decode
from agentbox.service.errors import ContainerServiceError
from agentbox.service.hooks import ContainerHooks

if TYPE_CHECKING:
    from agentbox.actors.manager import AgentBoxManager

logger = logging.getLogger(__name__)

_SHUTDOWN_TIMEOUT = 600.0
_LEASE_RELEASE_TIMEOUT = 60.0
_SWEEP_TIMEOUT = 60.0
# After a signal (e.g. scancel), finish well within Slurm's KillWait (often 30 s):
# a short try at stopping the boxes, then cancel the workers, which also kills
# their boxes.
_SIGNAL_SHUTDOWN_TIMEOUT = 15.0
_SIGNAL_LEASE_RELEASE_TIMEOUT = 5.0
_POLL_INTERVAL = 10.0


@dataclass
class ContainerServiceHandle:
    """The process that started a service holds this; clients use :attr:`token`."""

    token: str = field(repr=False)
    _service: Any = field(repr=False)
    _procs: Any = field(repr=False)

    async def aadd_host(self, key: str, proc_mesh: Any) -> str:
        """Add a host (a single-proc mesh on it); return its hostname."""
        hostname: str = _decode(await self._service.add_host.call_one(key, proc_mesh))
        return hostname

    def mark_dead(self, key: str, reason: str) -> None:
        """Stop using a host; safe to call from any thread."""
        self._service.mark_dead.broadcast(key, reason)

    async def astatus(self) -> ServiceStatus:
        status: ServiceStatus = _decode(await self._service.status.call_one())
        return status

    async def ashutdown(self) -> None:
        """Stop every container, tear the hosts down, and stop the service."""
        try:
            _decode(await self._service.shutdown.call_one())
        finally:
            await self._procs.stop()


async def start_container_service(
    proc_meshes: Sequence[Any] = (),
    *,
    hooks: ContainerHooks | None = None,
    config: ServiceConfig | None = None,
    _container_factory: ContainerFactory | None = None,
) -> ContainerServiceHandle:
    """Spawn a container service on this host and add *proc_meshes* as its hosts.

    For Monarch-native callers that already have procs on the hosts the
    containers should use: pass one single-proc mesh per host (procs named
    with an ``agentbox_`` prefix, so AgentBox fault filters recognize them).
    Hosts that fail to set up are marked dead and logged.

    Returns:
        A handle whose :attr:`~ContainerServiceHandle.token` clients connect with.
    """
    from monarch.actor import this_host

    procs = this_host().spawn_procs(name=SERVICE_NAME)
    service = procs.spawn(
        SERVICE_NAME, ContainerService, config, hooks, _container_factory
    )
    await service.initialized
    token: str = _decode(await service.publish_self.call_one(service))
    handle = ContainerServiceHandle(token, service, procs)
    results = await asyncio.gather(
        *(handle.aadd_host(f"host{i}", mesh) for i, mesh in enumerate(proc_meshes)),
        return_exceptions=True,
    )
    for i, result in enumerate(results):
        if isinstance(result, BaseException):
            logger.warning("host%d was not added: %s", i, result)
    return handle


def write_token_file(path: str, token: str) -> None:
    """Write *token* to *path* atomically, readable only by this user."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".agentbox-token-")
    try:
        with os.fdopen(fd, "w") as file:
            file.write(token + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


_SWEEP = (
    "apptainer instance list --json 2>/dev/null | python3 -c "
    '\'import json, sys; [print(i["instance"]) for i in json.load(sys.stdin)'
    '.get("instances", []) if i["instance"].startswith(sys.argv[1])]\' {prefix} '
    "| xargs -r -n1 apptainer instance stop >/dev/null 2>&1; true"
)


async def serve(
    manager_factory: Callable[[Callable[[str, str], None]], AgentBoxManager],
    *,
    num_workers: int,
    token_file: str,
    hooks: ContainerHooks | None = None,
    config: ServiceConfig | None = None,
    idle_timeout: float | None = None,
    startup_timeout: float | None = None,
    replace_dead_workers: bool = False,
    _container_factory: ContainerFactory | None = None,
) -> int:
    """Run a container service over the workers of an :class:`AgentBoxManager`.

    Args:
        manager_factory: Creates the manager, given the ``on_machine_failure``
            callback to install (e.g. ``AgentBoxManager.create_slurm`` with
            its arguments bound).
        num_workers: Workers to lease for the service.
        token_file: Where to write the service token (atomically, mode 0600);
            removed on exit.
        hooks: The service's container hooks.
        config: The service's limits; its ``instance_prefix`` defaults to one
            unique to this run, used to sweep leftover instances at exit.
        idle_timeout: Shut down after this many seconds without a request,
            counted from the first request.
        startup_timeout: Shut down if no request arrives within this many
            seconds.
        replace_dead_workers: Ask the manager for a new worker when one dies.

    Returns:
        The process exit code: 0, or 1 if the service failed.
    """
    import uuid

    from monarch.actor import ClientHooks, set_client_hooks

    loop = asyncio.get_running_loop()
    # Callbacks from Monarch's threads must run (and spawn their tasks) in this
    # context: it carries the Monarch actor context that spawning procs needs.
    runner_context = contextvars.copy_context()
    config = config or ServiceConfig()
    if config.instance_prefix is None:
        config = replace(config, instance_prefix=f"ab-{uuid.uuid4().hex[:8]}-")
    stop = asyncio.Event()
    outcome: dict[str, Any] = {"code": 0, "reason": "", "signal": False}

    def finish(code: int, reason: str, signaled: bool = False) -> None:
        if not stop.is_set():
            outcome.update(code=code, reason=reason, signal=signaled)
            stop.set()

    class _RunnerHooks(ClientHooks):
        # Only the service's own failure is ours; worker faults must reach the
        # manager's fault handling, so everything else falls through.
        def __supervise__(self, failure: Any) -> bool:
            name = failure_mesh_name(failure) or ""
            if base_name(name).startswith(SERVICE_NAME):
                loop.call_soon_threadsafe(
                    finish, 1, f"the service failed: {name}", context=runner_context
                )
                return True
            return False

    set_client_hooks(_RunnerHooks())
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, finish, 0, signal.Signals(signum).name, True)

    leases: dict[str, contextlib.AsyncExitStack] = {}
    machines: dict[str, Any] = {}
    tasks: set[asyncio.Task[Any]] = set()
    handle: ContainerServiceHandle | None = None

    def spawn(work: Any) -> None:
        task = loop.create_task(work)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def lease_worker() -> None:
        stack = contextlib.AsyncExitStack()
        try:
            machine = await stack.enter_async_context(
                manager.aacquire_machine(task_pool_capacity=4)
            )
            key = machine._resource_handle_id or uuid.uuid4().hex
            leases[key] = stack
            machines[key] = machine
            assert handle is not None
            hostname = await handle.aadd_host(key, machine._proc_mesh_for_exec)
            logger.info("worker %s (%s) serves containers", key, hostname)
        except asyncio.CancelledError:
            await _close_quietly(stack)
            raise
        except Exception:
            logger.exception("leasing a worker for the service failed")
            await _close_quietly(stack)

    async def replace_worker(key: str) -> None:
        stack = leases.pop(key, None)
        machines.pop(key, None)
        if stack is not None:
            await _close_quietly(stack)
        if replace_dead_workers and not stop.is_set():
            await manager.ascale_by(1)
            await lease_worker()

    def worker_died(key: str, report: str) -> None:
        logger.warning(
            "worker %s died: %s", key, report.splitlines()[0] if report else ""
        )
        if handle is not None:
            handle.mark_dead(key, "its worker died")
        spawn(replace_worker(key))

    def on_machine_failure(key: str, report: str) -> None:
        # Runs inside the manager's fault hook on Monarch's thread.
        loop.call_soon_threadsafe(worker_died, key, report, context=runner_context)

    manager = manager_factory(on_machine_failure)
    try:
        handle = await start_container_service(
            hooks=hooks, config=config, _container_factory=_container_factory
        )
        write_token_file(token_file, handle.token)
        logger.info("container service is up; token in %s", token_file)
        for _ in range(num_workers):
            spawn(lease_worker())
        await _watch(handle, stop, finish, idle_timeout, startup_timeout)
    except Exception as error:
        logger.exception("the container service runner failed")
        finish(1, f"{type(error).__name__}: {error}")
    finally:
        logger.info("shutting down: %s", outcome["reason"] or "done")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(token_file)
        await _shut_down(
            handle, manager, leases, machines, tasks, config, fast=outcome["signal"]
        )
    code: int = outcome["code"]
    return code


async def _watch(
    handle: ContainerServiceHandle,
    stop: asyncio.Event,
    finish: Callable[[int, str], None],
    idle_timeout: float | None,
    startup_timeout: float | None,
) -> None:
    loop = asyncio.get_running_loop()
    started = loop.time()
    while not stop.is_set():
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), _POLL_INTERVAL)
        if stop.is_set():
            return
        try:
            status = await asyncio.wait_for(handle.astatus(), 60)
        except (ContainerServiceError, TimeoutError) as error:
            finish(1, f"the service stopped answering: {error}")
            return
        if status.shutting_down:
            finish(0, "a client shut the service down")
        elif status.idle_seconds is None:
            if startup_timeout is not None and loop.time() - started > startup_timeout:
                finish(0, f"no client within {startup_timeout} s")
        elif idle_timeout is not None and status.idle_seconds > idle_timeout:
            finish(0, f"idle for {idle_timeout} s")


async def _close_quietly(
    stack: contextlib.AsyncExitStack, timeout: float = _LEASE_RELEASE_TIMEOUT
) -> None:
    try:
        await asyncio.wait_for(stack.aclose(), timeout)
    except BaseException:
        logger.debug("releasing a worker lease failed", exc_info=True)


async def _shut_down(
    handle: ContainerServiceHandle | None,
    manager: AgentBoxManager,
    leases: dict[str, contextlib.AsyncExitStack],
    machines: dict[str, Any],
    tasks: set[asyncio.Task[Any]],
    config: ServiceConfig,
    *,
    fast: bool = False,
) -> None:
    for task in list(tasks):
        task.cancel()
    if handle is not None:
        timeout = _SIGNAL_SHUTDOWN_TIMEOUT if fast else _SHUTDOWN_TIMEOUT
        try:
            await asyncio.wait_for(handle.ashutdown(), timeout)
        except BaseException:
            logger.warning("the service did not shut down cleanly", exc_info=True)
    if not fast:
        # Stop instances the service left behind (e.g. if it failed).
        prefix = shlex.quote(config.instance_prefix or "ab-")
        await asyncio.gather(
            *(
                asyncio.wait_for(
                    machine.arun(["sh", "-c", _SWEEP.format(prefix=prefix)]),
                    _SWEEP_TIMEOUT,
                )
                for machine in machines.values()
            ),
            return_exceptions=True,
        )
    release_timeout = _SIGNAL_LEASE_RELEASE_TIMEOUT if fast else _LEASE_RELEASE_TIMEOUT
    await asyncio.gather(
        *(_close_quietly(stack, release_timeout) for stack in leases.values()),
        return_exceptions=True,
    )
    try:
        await manager.ashutdown()
    except BaseException:
        logger.warning("shutting the manager down failed", exc_info=True)
