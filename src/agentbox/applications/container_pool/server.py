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


"""Stand up the container pool's HTTP server and run the pool.

* :func:`start_container_pool` serves containers from the calling
  program's event loop over Machines the program already has (e.g. one per
  host of its own Monarch job).
* :func:`serve` is the standalone service behind ``python -m
  agentbox.applications.container_pool serve``: :func:`start_container_pool`
  over the workers of an :class:`AgentBoxManager`, plus a service file for
  clients and a shutdown on ``SIGTERM``, when idle, or when no client ever
  comes.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import resource
import secrets
import signal
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from agentbox.applications.container_pool._handlers import make_app
from agentbox.applications.container_pool._service import (
    ContainerFactory,
    ContainerPool,
    ProvisionHooks,
)
from agentbox.applications.container_pool._types import (
    ContainerPoolConfig,
    ContainerPoolStatus,
)
from agentbox.applications.container_pool.client import _read_service_file
from aiohttp import web

if TYPE_CHECKING:
    from agentbox.actors.machine import Machine
    from agentbox.actors.manager import AgentBoxManager

logger = logging.getLogger(__name__)

_POLL_INTERVAL = 10.0
_STATUS_INTERVAL = 300.0
# Shutdown stage budgets: (normal, after a signal). After SIGTERM the stages
# must fit in a 40 s kill wait: 17 + 3 + 15, plus up to 1 s of grace per stage.
_STOP_BUDGET = (200.0, 17.0)
_RELEASE_BUDGET = (30.0, 3.0)
_MANAGER_BUDGET = (120.0, 15.0)


def _advertised_host(host: str) -> str:
    if host not in ("0.0.0.0", "", "::"):
        return f"[{host}]" if ":" in host else host
    from agentbox.port_server import routable_ipv4

    return str(routable_ipv4())


_fault_hook_installed = False


def _install_fault_hook() -> None:
    """Keep failures of AgentBox actors from ending this process.

    Monarch's default for an unclaimed actor failure is to exit the root
    client. This claims AgentBox failures (and logs them); other failures, and
    delivery failures, go to the hooks installed before. It stays installed:
    late failures arrive while hosts and Machines are torn down. An
    ``AgentBoxManager`` created afterwards wraps it and handles its own
    workers first; installed after a manager, it would shadow the manager's
    worker failures.
    """
    global _fault_hook_installed
    if _fault_hook_installed:
        return
    from agentbox import is_agentbox_failure
    from agentbox.actors.manager import _is_hook_override, _monarch_client_hooks
    from monarch._src.actor.actor_mesh import _delivery_failure_hook
    from monarch.actor import ClientHooks

    accessor = _monarch_client_hooks()
    previous = accessor.get_client_hooks()

    class _FaultHook(ClientHooks):
        def __supervise__(self, failure: Any) -> Any:
            if is_agentbox_failure(failure):
                logger.warning(
                    "AgentBox actor failed: %s", getattr(failure, "mesh_name", failure)
                )
                return True
            supervise: Callable[[Any], Any] | None = getattr(
                previous, "__supervise__", None
            )
            if supervise is None or not _is_hook_override(supervise):
                return False
            return supervise(failure)

        def _handle_delivery_failure_event(self, message: Any) -> Any:
            hook = (
                _delivery_failure_hook(previous, message)
                if previous is not None
                else None
            )
            return hook(message) if hook is not None else False

    accessor.set_client_hooks(_FaultHook())
    _fault_hook_installed = True


@dataclass
class ContainerPoolHandle:
    """The program that started a pool holds this; clients use ``url`` and ``token``."""

    url: str
    token: str = field(repr=False)
    _pool: ContainerPool = field(repr=False)
    _runner: web.AppRunner = field(repr=False)
    _keys: Iterator[int] = field(default_factory=itertools.count, repr=False)

    async def aadd_machine(self, machine: Machine) -> str:
        """Place containers on *machine*'s host too; return its hostname.

        The caller keeps owning *machine*, and releases it after
        :meth:`ashutdown`.
        """
        key = machine.resource_handle_id or f"host{next(self._keys)}"
        return await self._pool.add_host(key, machine)

    def status(self) -> ContainerPoolStatus:
        return self._pool.status()

    async def ashutdown(self, budget: float = 120.0) -> None:
        """Stop every container and tear the hosts down within *budget* s, then
        stop serving (new acquires are refused meanwhile)."""
        try:
            await self._pool.shutdown(budget)
        finally:
            await self._runner.cleanup()


async def _start_server(
    app: web.Application, *, host: str = "0.0.0.0", port: int = 0
) -> tuple[web.AppRunner, int]:
    """Serve *app*; return the runner (for ``cleanup()``) and the bound port."""
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    site = web.TCPSite(runner, host, port, backlog=2048)
    await site.start()
    return runner, runner.addresses[0][1]


async def start_container_pool(
    machines: Sequence[Machine] = (),
    *,
    provision_hooks: ProvisionHooks | None = None,
    config: ContainerPoolConfig | None = None,
    host: str = "0.0.0.0",
    port: int = 0,
    token: str | None = None,
    install_fault_hook: bool = True,
    _container_factory: ContainerFactory | None = None,
) -> ContainerPoolHandle:
    """Serve containers on *machines*' hosts from this process's event loop.

    For Monarch programs that own procs on the hosts (build one ``Machine``
    per host with ``Machine.acreate(proc_mesh, task_pool_capacity=
    config.effective_task_pool_capacity)``; add more later with
    :meth:`ContainerPoolHandle.aadd_machine`). The caller keeps owning the
    Machines. *provision_hooks* customize how hosts and containers are set up
    (see :class:`ProvisionHooks`). Hosts that fail to set up are logged and
    left out. With
    *install_fault_hook*, failures of AgentBox actors can't end this process
    (see :func:`_install_fault_hook`). Pass ``install_fault_hook=False`` if
    this process already runs an ``AgentBoxManager``: its hooks already
    contain these failures, and this hook would hide its workers' failures.
    """
    service = ContainerPool(config, provision_hooks, _container_factory)
    if install_fault_hook:
        _install_fault_hook()
    token = token or secrets.token_urlsafe(32)
    runner, bound = await _start_server(make_app(service, token), host=host, port=port)
    url = f"http://{_advertised_host(host)}:{bound}"
    handle = ContainerPoolHandle(url, token, service, runner)
    results = await asyncio.gather(
        *(handle.aadd_machine(machine) for machine in machines), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BaseException):
            logger.warning("a host was left out: %s", result)
    logger.info("container pool listening on %s", url)
    return handle


def _write_service_file(path: str, url: str, token: str) -> None:
    """Write ``{"url", "token", ...}`` to *path* atomically, readable only by this user."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".agentbox-service-")
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(
                {
                    "url": url,
                    "token": token,
                    "pid": os.getpid(),
                    "started": time.time(),
                },
                file,
            )
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _raise_open_file_limit() -> None:
    """Every in-flight request holds a socket: raise the soft limit (capped, since
    local workers and their containers inherit it)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = min(hard, 65536)
    if soft < wanted:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
            soft = wanted
    logger.info("open file limit: %d", soft)


async def serve(
    manager_factory: Callable[[], AgentBoxManager],
    *,
    num_workers: int,
    service_file: str,
    provision_hooks: ProvisionHooks | None = None,
    config: ContainerPoolConfig | None = None,
    host: str = "0.0.0.0",
    port: int = 0,
    idle_timeout: float | None = None,
    startup_timeout: float | None = None,
    _container_factory: ContainerFactory | None = None,
) -> int:
    """Run a container pool over the workers of an :class:`AgentBoxManager`.

    Args:
        manager_factory: Creates the manager (e.g.
            ``AgentBoxManager.create_slurm`` with its arguments bound).
        num_workers: Workers to lease for the service; it serves as soon as
            it listens, and adds workers as they come.
        service_file: Where to write ``{"url", "token"}`` once the service
            listens (atomically, mode 0600); removed on exit.
        provision_hooks: Customize how hosts and containers are set up
            (see :class:`ProvisionHooks`).
        config: The pool's limits.
        host: Address to bind (the advertised URL uses the routable IPv4).
        port: Port to bind; 0 picks a free one.
        idle_timeout: Exit after this many seconds without requests.
        startup_timeout: Exit if no request arrives within this many seconds.

    Returns:
        The process exit code (0, or 1 if serving failed).
    """
    loop = asyncio.get_running_loop()
    _raise_open_file_limit()
    config = config or ContainerPoolConfig()
    stop = asyncio.Event()
    hurry = asyncio.Event()  # a signal came: shut down within the short budgets
    code, reason = 0, ""

    def finish(new_code: int, new_reason: str) -> None:
        nonlocal code, reason
        if not stop.is_set():
            code, reason = new_code, new_reason
            stop.set()

    def on_signal(name: str) -> None:
        finish(0, name)
        hurry.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, on_signal, signal.Signals(signum).name)

    manager: AgentBoxManager | None = None
    handle: ContainerPoolHandle | None = None
    leases: list[contextlib.AsyncExitStack] = []
    tasks: list[asyncio.Task[None]] = []

    async def lease_worker() -> None:
        assert handle is not None
        stack = contextlib.AsyncExitStack()
        leases.append(stack)  # released at shutdown
        try:
            assert manager is not None
            machine = await stack.enter_async_context(
                manager.aacquire_machine(
                    task_pool_capacity=config.effective_task_pool_capacity
                )
            )
            hostname = await handle.aadd_machine(machine)
            logger.info("worker %s serves containers", hostname)
        except Exception:
            logger.exception("leasing a worker for the service failed")
            leases.remove(stack)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(stack.aclose(), 30)

    async def stage(
        name: str,
        work: Awaitable[Any],
        budgets: tuple[float, float],
        on_hurry: Callable[[], object] | None = None,
    ) -> None:
        """Run a shutdown stage within its budget (the short one after a signal)."""
        normal, short = budgets
        task = asyncio.ensure_future(work)
        if hurry.is_set():  # the stage was started with its short budget
            normal, on_hurry = short, None
        hurried = asyncio.ensure_future(hurry.wait())
        try:
            await asyncio.wait(
                {task, hurried}, timeout=normal, return_when=asyncio.FIRST_COMPLETED
            )
            if not task.done() and hurried.done():
                if on_hurry is not None:  # a signal came mid-stage
                    on_hurry()
                await asyncio.wait({task}, timeout=short)
        finally:
            hurried.cancel()
            if not task.done():
                logger.warning("shutdown stage timed out: %s", name)
                task.cancel()
                await asyncio.wait({task}, timeout=1.0)
            elif not task.cancelled() and task.exception() is not None:
                logger.warning("shutdown stage %s failed: %r", name, task.exception())

    try:
        _install_fault_hook()  # before the manager, which wraps it and handles its workers
        manager = manager_factory()
        handle = await start_container_pool(
            provision_hooks=provision_hooks,
            config=config,
            host=host,
            port=port,
            install_fault_hook=False,  # installed above
            _container_factory=_container_factory,
        )
        _write_service_file(service_file, handle.url, handle.token)
        logger.info("service file %s", service_file)
        tasks.extend(loop.create_task(lease_worker()) for _ in range(num_workers))
        await _watch(handle, stop, finish, idle_timeout, startup_timeout, tasks)
    except Exception as error:
        logger.exception("the container pool failed")
        finish(1, f"{type(error).__name__}: {error}")
    finally:
        logger.info("shutting down: %s", reason or "done")
        if handle is not None:
            _remove_service_file(service_file, handle.token)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=1.0)
        try:
            if handle is not None:
                short = _STOP_BUDGET[1] * 0.9
                budget = short if hurry.is_set() else _STOP_BUDGET[0] * 0.9
                service = handle._pool
                # A signal mid-way gives the stops as long as a signal before the
                # stage would have (70% of the short budget), then abandons them,
                # so host teardown still fits.
                await stage(
                    "containers",
                    handle.ashutdown(budget),
                    _STOP_BUDGET,
                    lambda: loop.call_later(0.7 * short, service.abandon),
                )
                service.abandon()
            await stage(
                "worker leases",
                asyncio.gather(
                    *(stack.aclose() for stack in leases), return_exceptions=True
                ),
                _RELEASE_BUDGET,
            )
            if manager is not None:
                await stage("manager", manager.ashutdown(), _MANAGER_BUDGET)
        finally:
            for signum in (signal.SIGTERM, signal.SIGINT):  # signals hurry until here
                loop.remove_signal_handler(signum)
    return code


def _remove_service_file(path: str, token: str) -> None:
    """Remove the service file, unless another service has written it since."""
    with contextlib.suppress(OSError, ValueError, KeyError):
        if _read_service_file(path)[1] == token:
            os.unlink(path)


async def _watch(
    handle: ContainerPoolHandle,
    stop: asyncio.Event,
    finish: Callable[[int, str], None],
    idle_timeout: float | None,
    startup_timeout: float | None,
    leasing: list[asyncio.Task[None]],
) -> None:
    loop = asyncio.get_running_loop()
    started = reported = loop.time()
    while not stop.is_set():
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), _POLL_INTERVAL)
        status = handle.status()
        if loop.time() - reported >= _STATUS_INTERVAL:
            reported = loop.time()
            logger.info(
                "status: %d hosts, %d of %d slots in use, %d waiting",
                len(status.hosts),
                status.in_use,
                status.total,
                status.waiting,
            )
        if all(task.done() for task in leasing) and not status.hosts:
            finish(1, "no worker could be added")
        idle = handle._pool.idle_seconds()
        if idle is None:
            if startup_timeout is not None and loop.time() - started > startup_timeout:
                finish(0, f"no client within {startup_timeout} s")
        elif idle_timeout is not None and idle > idle_timeout:
            finish(0, f"no requests for {idle_timeout} s")
