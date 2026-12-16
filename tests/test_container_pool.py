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


"""Unit tests for the container pool: its core, the REST API, the client and serve()."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import pickle
import signal
import stat
import subprocess
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import pytest
from agentbox.applications.container_pool import (
    AcquireTimeoutError,
    client as client_module,
    ContainerFileError,
    ContainerFileNotFoundError,
    ContainerPlan,
    ContainerPoolClient,
    ContainerPoolConfig,
    ContainerPoolError,
    ContainerPoolStatus,
    ContainerRef,
    ContainerSpec,
    ContainerStartError,
    ContainerUnavailableError,
    PoolUnavailableError,
    ProvisionHooks,
    server as server_module,
)
from agentbox.applications.container_pool.__main__ import load_provision_hooks
from agentbox.applications.container_pool._handlers import make_app
from agentbox.applications.container_pool._service import ContainerPool, ServiceFailure
from agentbox.applications.container_pool.client import (
    _read_service_file as read_service_file,
)
from agentbox.applications.container_pool.server import (
    _start_server as start_server,
    _write_service_file as write_service_file,
    serve,
)
from agentbox.remote.subprocess import CompletedProcess, TimeoutExpired
from agentbox.tasks.pool import TaskPoolUnavailable


@pytest.fixture(autouse=True)
def _keep_process_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """serve() raises the open-file limit (keep it, so fd leaks still show) and
    installs a Monarch client hook (keep Monarch's)."""
    monkeypatch.setattr(server_module, "_raise_open_file_limit", lambda: None)
    monkeypatch.setattr(server_module, "_fault_hook_installed", True)


def spec(**kwargs: Any) -> ContainerSpec:
    return ContainerSpec(image=kwargs.pop("image", "img.sif"), **kwargs)


async def until(condition: Any, timeout: float = 5.0) -> None:
    """Wait until *condition()* holds (instead of sleeping a fixed time)."""
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never held")


# Fakes: Machines, containers that run commands as local subprocesses, provision hooks


class FakeMachine:
    task_pool_capacity = 40

    def __init__(self, name: str) -> None:
        self.name = name
        self.resource_handle_id = name
        self.gone = False  # its worker died: every call fails
        self.busy = False  # its task pool is full: a probe times out
        self.torn_down = False

    async def ahostname(self) -> str:
        return f"host-{self.name}"

    async def arun(self, argv: list[str], **kwargs: Any) -> CompletedProcess[bytes]:
        if self.gone:  # as a Machine whose worker died, after a while
            await asyncio.sleep(0.05)
            raise TaskPoolUnavailable("task pool service failed")
        if self.busy:
            raise TimeoutError
        return CompletedProcess(argv, 0, b"", b"")


class FakeContainer:
    def __init__(
        self, machine: FakeMachine, plan: ContainerPlan, spec: ContainerSpec, name: str
    ) -> None:
        self.machine = machine
        self.labels = spec.labels
        self.stopped = 0
        self.failed_stops = 0
        self.cancelled = 0
        self.error: BaseException | None = None

    async def astart(self) -> None:
        if self.machine.gone:  # a start fails at the container's actor
            raise RuntimeError("SupervisionError: the process this actor ran on failed")
        await asyncio.sleep(float(self.labels.get("start_delay", "0")))
        if self.labels.get("fail_start"):
            raise RuntimeError("bad image")

    async def arun(self, argv: list[str], **kwargs: Any) -> CompletedProcess[bytes]:
        if self.error is not None:
            raise self.error
        if self.machine.gone:  # commands go through the Machine's task pool
            raise TaskPoolUnavailable("task pool service failed")
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=kwargs.get("cwd"),
                env={**os.environ, **(kwargs.get("env") or {})},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(
                process.communicate(kwargs.get("input")), kwargs.get("timeout")
            )
        except TimeoutError:
            assert process is not None
            process.kill()
            await process.wait()
            raise TimeoutExpired(argv, kwargs["timeout"], b"", b"") from None
        except asyncio.CancelledError:
            self.cancelled += 1
            if process is not None:
                process.kill()
            raise
        return CompletedProcess(argv, process.returncode or 0, out, err)

    async def astop(self) -> None:
        try:
            await asyncio.sleep(float(self.labels.get("stop_delay", "0")))
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.machine.gone:
            raise RuntimeError("SupervisionError: the process this actor ran on failed")
        if self.failed_stops < int(self.labels.get("fail_stop", "0")):
            self.failed_stops += 1
            raise RuntimeError("Apptainer shutdown timed out")
        self.stopped += 1


class RecordingHooks(ProvisionHooks):
    def __init__(self, workdir: str = "/tmp") -> None:
        self.workdir = workdir
        self.events: list[str] = []

    async def prepare(self, machine: Any, spec: ContainerSpec) -> ContainerPlan:
        self.events.append("prepare")
        return ContainerPlan(spec.image, workdir=self.workdir, info={"prepared": "yes"})

    async def started(self, machine: Any, container: Any, plan: ContainerPlan) -> None:
        self.events.append("started")

    async def cleanup(self, machine: Any, plan: ContainerPlan) -> None:
        self.events.append("cleanup")

    async def teardown_host(self, machine: Any) -> None:
        self.events.append("teardown")
        machine.torn_down = True


_services: list[ContainerPool] = []


@pytest.fixture(autouse=True)
async def _shut_services_down() -> AsyncIterator[None]:
    """A failed test leaves no commands running when its event loop closes."""
    yield
    while _services:
        await _services.pop().shutdown(1.0)


def new_service(workdir: str = "/tmp", **config: Any) -> ContainerPool:
    service = ContainerPool(
        ContainerPoolConfig(**config), RecordingHooks(workdir), FakeContainer
    )
    _services.append(service)
    return service


async def make_service(
    hosts: int = 2, workdir: str = "/tmp", **config: Any
) -> ContainerPool:
    service = new_service(workdir, **config)
    for i in range(hosts):
        await service.add_host(f"h{i}", FakeMachine(f"h{i}"))  # type: ignore[arg-type]
    return service


def events(service: ContainerPool, key: str) -> list[str]:
    return service._hosts[key].hooks.events  # type: ignore[attr-defined,no-any-return]


def container_of(service: ContainerPool, lease_id: str) -> FakeContainer:
    return service._leases[lease_id].container  # type: ignore[no-any-return]


async def run(
    service: ContainerPool, lease_id: str, argv: list[str], **kwargs: Any
) -> dict[str, Any]:
    exec_id = uuid.uuid4().hex
    service.start_exec(lease_id, exec_id, argv, **kwargs)
    while (result := await service.wait_exec(lease_id, exec_id, 5.0)) is None:
        pass
    return result


# Plain data and loading


def test_spec_config_and_status_json() -> None:
    with pytest.raises(ValueError):
        ContainerSpec(image="")
    with pytest.raises(ValueError):
        spec(cpus=0)
    with pytest.raises(ValueError, match="unknown"):
        ContainerSpec.from_json({"image": "x", "bogus": 1})
    original = spec(env={"A": "1"}, labels={"k": "v"}, cpus=2.0, memory_gb=4.0)
    assert (
        ContainerSpec.from_json(json.loads(json.dumps(original.to_json()))) == original
    )
    with pytest.raises(ValueError):
        ContainerPoolConfig(max_containers_per_host=0)
    status = ContainerPoolStatus(total=4, in_use=1, available=3, hosts={}, waiting=0)
    assert ContainerPoolStatus.from_json({**status.to_json(), "newer": 1}) == status


async def test_ref_pickles_without_its_client() -> None:
    client = ContainerPoolClient("http://h:1", "secret")
    ref = client.attach(ContainerRef("abc", "h", "/w", {}))
    copy = pickle.loads(pickle.dumps(ref))
    assert copy == ref and b"secret" not in pickle.dumps(ref)
    with pytest.raises(ContainerPoolError, match="attach"):
        await copy.arun(["true"])


def test_extra_srun_env_reaches_the_slurm_allocation() -> None:
    from agentbox.actors.manager import AgentBoxManager
    from agentbox.applications.container_pool import __main__ as cli

    args = cli._parser().parse_args(
        ["serve", "--manager", "slurm", "--service-file", "s.json"]
        + ["--extra-srun-env", "SITE_OPT_IN=1", "--extra-srun-env", "B=x=y"]
    )
    with patch.object(AgentBoxManager, "create_slurm") as create:
        cli._manager_factory(args)()
    allocation = create.call_args.kwargs["allocation"]
    assert allocation.extra_srun_env == {"SITE_OPT_IN": "1", "B": "x=y"}
    for bad in ("NOVALUE", "=1"):
        with pytest.raises(SystemExit):
            cli._parser().parse_args(
                ["serve", "--service-file", "s.json", "--extra-srun-env", bad]
            )


def test_load_provision_hooks() -> None:
    assert load_provision_hooks(None) is None
    assert isinstance(
        load_provision_hooks("agentbox.applications.container_pool:ProvisionHooks"),
        ProvisionHooks,
    )
    with pytest.raises(ValueError):
        load_provision_hooks("agentbox.applications.container_pool")
    with pytest.raises(TypeError):
        load_provision_hooks(
            "agentbox.applications.container_pool:ContainerSpec", {"image": "x"}
        )


# The service core


async def test_placement_spreads() -> None:
    service = await make_service(hosts=2)
    replies = [await service.acquire(f"l{i}", spec(), None) for i in range(2)]
    assert sorted(r["hostname"] for r in replies) == ["host-h0", "host-h1"]


async def test_dead_host_is_left_out() -> None:
    service = await make_service(hosts=2, max_containers_per_host=4)
    service._hosts["h0"].machine.gone = True  # type: ignore[attr-defined]

    # The first start (on h0) fails; the pool asks h0's worker, finds it gone,
    # and new containers go to h1.
    with pytest.raises(ServiceFailure) as failed:
        await service.acquire("l0", spec(), None)
    assert failed.value.kind == "start_failed"
    replies = [await service.acquire(f"l{i}", spec(), None) for i in (1, 2, 3)]
    assert {r["hostname"] for r in replies} == {"host-h1"}
    status = service.status()
    assert list(status.hosts) == ["h1"] and (status.total, status.in_use) == (4, 3)
    # Neither does an ordinary start failure, even if the probe times out (busy).
    service._hosts["h1"].machine.busy = True  # type: ignore[attr-defined]
    with pytest.raises(ServiceFailure):
        await service.acquire("bad", spec(labels={"fail_start": "1"}), None)
    assert list(service.status().hosts) == ["h1"]
    service._hosts["h1"].machine.busy = False  # type: ignore[attr-defined]
    # A command on a host whose worker died: the container is gone, and so is the host.
    service._hosts["h1"].machine.gone = True  # type: ignore[attr-defined]
    with pytest.raises(ServiceFailure, match="worker died") as gone:
        await run(service, "l1", ["true"])
    assert gone.value.kind == "not_found" and not service.status().hosts
    container = container_of(service, "l1")
    await service.shutdown()
    assert container.stopped == 0  # no stop RPC to a dead host


async def test_release_while_waiting_or_starting() -> None:
    service = await make_service(hosts=1, max_containers_per_host=1)
    await service.acquire("held", spec(), None)
    waiting = asyncio.ensure_future(service.acquire("waiting", spec(), None))
    await until(lambda: service.status().waiting == 1)
    service.release("waiting")
    with pytest.raises(ServiceFailure, match="released"):
        await asyncio.wait_for(waiting, 5)
    service.release("held")
    await until(lambda: not service._leases)
    starting = asyncio.ensure_future(
        service.acquire("s", spec(labels={"start_delay": "0.2"}), None)
    )
    await until(lambda: "s" in service._leases and service._leases["s"].container)
    container = container_of(service, "s")
    service.release("s")
    with pytest.raises(ServiceFailure, match="released"):
        await starting
    assert container.stopped == 1 and service.status().in_use == 0
    assert events(service, "h0")[-2:] == ["prepare", "cleanup"]


async def test_acquires_wait_in_order_including_before_any_host() -> None:
    service = new_service(max_containers_per_host=1)
    first = asyncio.ensure_future(service.acquire("a", spec(), None))
    await until(lambda: service.status().waiting == 1)
    second = asyncio.ensure_future(service.acquire("b", spec(), None))
    await until(lambda: service.status().waiting == 2)
    await service.add_host("h0", FakeMachine("h0"))  # type: ignore[arg-type]
    assert (await asyncio.wait_for(first, 5))["hostname"] == "host-h0"
    assert not second.done()
    service.release("a")
    assert (await asyncio.wait_for(second, 5))["hostname"] == "host-h0"


async def test_lifecycle_and_commands() -> None:
    service = await make_service(hosts=1)
    reply = await service.acquire("l1", spec(), None)
    assert reply["workdir"] == "/tmp" and reply["info"]["prepared"] == "yes"
    container = container_of(service, "l1")
    # Container ids are unique, and so are command ids per container.
    with pytest.raises(ServiceFailure) as conflict:
        await service.acquire("l1", spec(), None)
    assert conflict.value.kind == "conflict"
    service.start_exec("l1", "x", ["sleep", "0.3"])
    assert await service.wait_exec("l1", "x", 0.01) is None
    with pytest.raises(ServiceFailure) as duplicate:
        service.start_exec("l1", "x", ["true"])
    assert duplicate.value.kind == "conflict"
    assert (await service.wait_exec("l1", "x", 5.0) or {})["exit_code"] == 0
    # A failure in the container is an internal error.
    container.error = RuntimeError("actor gone")
    with pytest.raises(ServiceFailure, match="actor gone") as broken:
        await run(service, "l1", ["true"])
    assert broken.value.kind == "internal"
    container.error = None
    # Releasing the container kills its commands and drops their results.
    service.start_exec("l1", "r", ["sleep", "30"])
    await asyncio.sleep(0.1)
    service.release("l1")
    await until(lambda: container.cancelled == 1)
    with pytest.raises(ServiceFailure, match="not running"):
        await service.wait_exec("l1", "r", 0)
    await until(lambda: service.status().in_use == 0)
    assert container.stopped == 1
    assert events(service, "h0") == ["prepare", "started", "cleanup"]


async def test_a_container_that_fails_to_stop_keeps_its_slot() -> None:
    service = await make_service(hosts=1, max_containers_per_host=1)
    # A stop that fails once is retried, and then frees the slot.
    await service.acquire("once", spec(labels={"fail_stop": "1"}), None)
    container = container_of(service, "once")
    service.release("once")
    await until(lambda: service.status().in_use == 0)
    assert container.stopped == 1
    assert events(service, "h0") == ["prepare", "started", "cleanup"]
    # One that fails twice may still run: it keeps its slot, and gets no cleanup.
    await service.acquire("stuck", spec(labels={"fail_stop": "2"}), None)
    container = container_of(service, "stuck")
    service.release("stuck")
    await until(lambda: "stuck" not in service._leases)
    assert container.stopped == 0 and events(service, "h0")[-1] == "started"
    with pytest.raises(ServiceFailure) as full:
        await service.acquire("next", spec(), 0.1)
    assert full.value.kind == "acquire_timeout"
    status = service.status()
    assert list(status.hosts) == ["h0"] and status.in_use == 1  # its worker is alive
    # A failed stop also checks the host: one whose worker is gone is left out.
    await service.add_host("h1", FakeMachine("h1"))  # type: ignore[arg-type]
    await service.acquire("l", spec(), None)  # on h1, the host with room
    service._hosts["h1"].machine.gone = True  # type: ignore[attr-defined]
    service.release("l")
    await until(lambda: "l" not in service._leases)
    assert list(service.status().hosts) == ["h0"]


async def test_shutdown_waits_for_a_start_being_undone() -> None:
    service = await make_service(hosts=1)
    failing = asyncio.ensure_future(
        service.acquire(
            "f", spec(labels={"fail_start": "1", "stop_delay": "0.3"}), None
        )
    )
    await until(lambda: service._leases.get("f") and service._leases["f"].container)
    container = container_of(service, "f")
    await asyncio.sleep(0.05)  # the start failed; its container is being stopped
    await service.shutdown(5.0)
    assert container.stopped == 1
    with pytest.raises(ServiceFailure, match="bad image") as failure:
        await failing
    assert failure.value.kind == "start_failed"
    await service.shutdown(5.0)  # again: nothing to do
    assert events(service, "h0") == ["prepare", "cleanup", "teardown"]
    assert service.status().in_use == 0


async def test_shutdown_abandons_slow_stops_and_starts() -> None:
    service = await make_service(hosts=1)
    await service.acquire("l1", spec(labels={"stop_delay": "30"}), None)
    container = container_of(service, "l1")
    starting = asyncio.ensure_future(
        service.acquire("l2", spec(labels={"start_delay": "30"}), None)
    )
    await until(lambda: "l2" in service._leases and service._leases["l2"].container)
    start = container_of(service, "l2")
    started = asyncio.get_running_loop().time()
    await service.shutdown(0.5)
    assert asyncio.get_running_loop().time() - started < 2
    with pytest.raises(ServiceFailure, match="shut down"):
        await asyncio.wait_for(starting, 5)
    await until(lambda: service.status().in_use == 0)
    # Abandoned: no stop RPC or cleanup hook (teardown_host cleans up instead).
    assert container.stopped == 0 and start.stopped == 0
    assert events(service, "h0") == ["prepare", "started", "prepare", "teardown"]
    with pytest.raises(ServiceFailure, match="shutting down"):
        await service.acquire("l3", spec(), None)
    # No budget at all still shuts the pool down.
    service = await make_service(hosts=1)
    await service.shutdown(0)
    with pytest.raises(ServiceFailure, match="shutting down"):
        await service.acquire("l4", spec(), None)


async def test_cancelling_shutdown_cuts_host_teardown_short() -> None:
    class SlowTeardown(RecordingHooks):
        async def teardown_host(self, machine: Any) -> None:
            self.events.append("teardown")
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                self.events.append("cancelled")
                raise

    service = ContainerPool(ContainerPoolConfig(), SlowTeardown(), FakeContainer)
    await service.add_host("h0", FakeMachine("h0"))  # type: ignore[arg-type]
    shutdown = asyncio.ensure_future(service.shutdown(100.0))
    other = asyncio.ensure_future(service.shutdown(100.0))  # waits for the first
    await until(lambda: events(service, "h0") == ["teardown"])
    shutdown.cancel()  # e.g. serve()'s stage ran out of time
    with pytest.raises(asyncio.CancelledError):
        await shutdown
    await until(lambda: events(service, "h0") == ["teardown", "cancelled"])
    await other  # cut short: returns
    await service.shutdown()  # so do later calls
    # Cut short while stopping containers: the stops are abandoned.
    service = await make_service(hosts=1)
    await service.acquire("l1", spec(labels={"stop_delay": "30"}), None)
    container = container_of(service, "l1")
    shutdown = asyncio.ensure_future(service.shutdown(100.0))
    await asyncio.sleep(0.1)
    shutdown.cancel()
    with pytest.raises(asyncio.CancelledError):
        await shutdown
    await until(lambda: service.status().in_use == 0)
    assert container.stopped == 0 and "teardown" not in events(service, "h0")


# The REST API and the client, over a real HTTP server on localhost


TOKEN = "test-token"


@contextlib.asynccontextmanager
async def serving(service: ContainerPool) -> AsyncIterator[ContainerPoolClient]:
    runner, port = await start_server(make_app(service, TOKEN), host="127.0.0.1")
    client = ContainerPoolClient(f"http://127.0.0.1:{port}", TOKEN)
    try:
        yield client
    finally:
        await client.aclose()
        await service.shutdown(5.0)
        await runner.cleanup()


@pytest.fixture
async def served(
    tmp_path: Any,
) -> AsyncIterator[tuple[ContainerPool, ContainerPoolClient]]:
    service = await make_service(hosts=2, workdir=str(tmp_path))
    async with serving(service) as client:
        yield service, client


async def test_http_commands(
    served: tuple[ContainerPool, ContainerPoolClient], monkeypatch: Any
) -> None:
    service, client = served
    ref = await client.aacquire_container(spec())
    assert ref.info["prepared"] == "yes"
    result = await ref.arun("echo hi; echo err >&2; exit 3")
    assert (result.returncode, result.stdout, result.stderr) == (3, "hi\n", "err\n")
    with pytest.raises(subprocess.CalledProcessError):
        await ref.arun(["false"], check=True)
    assert (await ref.arun(["printf", "\\377"], text=False)).stdout == b"\xff"
    assert (await ref.arun(["cat"], input="piped")).stdout == "piped"
    assert (await ref.arun(["sh", "-c", "echo $X"], env={"X": "1"})).stdout == "1\n"
    with pytest.raises(subprocess.TimeoutExpired):
        await ref.arun(["sleep", "5"], timeout=0.1)
    monkeypatch.setattr(client_module, "_POLL_WAIT", 0.1)  # several polls per command
    assert (await ref.arun("sleep 0.3; echo late")).stdout == "late\n"
    results = await asyncio.gather(*(ref.arun(f"echo {i}") for i in range(20)))
    assert [r.stdout for r in results] == [f"{i}\n" for i in range(20)]
    service.config.max_output_bytes = 2
    assert (await ref.arun(["printf", "a\\303\\251"])).stdout == "a�"  # cut inside é


async def test_http_files(
    served: tuple[ContainerPool, ContainerPoolClient], tmp_path: Any
) -> None:
    service, client = served
    ref = await client.aacquire_container(spec())
    data = os.urandom(25 * 1024 * 1024)  # task archives reach 22 MiB
    await ref.awrite_bytes("big/archive.tar", data)
    assert (tmp_path / "big/archive.tar").read_bytes() == data
    assert await ref.aread_bytes("big/archive.tar") == data
    assert await ref.aread_bytes("big/archive.tar", max_bytes=4) == data[:4]
    service.config.max_output_bytes = 4  # a larger file fails, not cut short
    with pytest.raises(ContainerFileError, match="larger"):
        await ref.aread_bytes("big/archive.tar")
    service.config.max_output_bytes = 2**30
    with pytest.raises(ContainerFileNotFoundError) as missing:
        await ref.aread_bytes("missing")
    assert isinstance(missing.value, ContainerFileError)
    assert isinstance(missing.value, FileNotFoundError)
    os.mkfifo(tmp_path / "fifo")  # opening it would block
    with pytest.raises(ContainerFileError, match="not a regular file"):
        await asyncio.wait_for(ref.aread_bytes("fifo"), 10)
    with pytest.raises(ContainerFileError, match="not a regular file"):
        await asyncio.wait_for(ref.awrite_bytes("fifo", b"x"), 10)


async def test_http_errors(served: tuple[ContainerPool, ContainerPoolClient]) -> None:
    service, client = served
    with pytest.raises(PoolUnavailableError, match="token"):
        async with ContainerPoolClient(client.url, "wrong") as stranger:
            await stranger.astatus()
    with pytest.raises(ContainerStartError, match="bad image"):
        await client.aacquire_container(spec(labels={"fail_start": "1"}))
    service.config.max_containers_per_host = 0  # no room anywhere
    with pytest.raises(AcquireTimeoutError):
        await client.aacquire_container(spec(), wait_timeout=0.05)
    service.config.max_containers_per_host = 16
    ghost = client.attach(ContainerRef("ghost", "h", None, {}))
    with pytest.raises(ContainerUnavailableError):
        await ghost.arun(["true"])
    session = client._session()
    headers = {"Authorization": f"Bearer {TOKEN}"}
    for body in (
        {"id": "a", "image": "i", "cpus": "4"},
        {"id": "b", "image": "i", "env": ["A"]},
        {"id": "c", "image": "i", "wait_timeout": "5"},
        {"id": "e"},
        {"id": "a/b", "image": "i"},
        {"id": "..", "image": "i"},
    ):
        async with session.post(
            f"{client.url}/v1/containers", json=body, headers=headers
        ) as r:
            assert r.status == 400 and (await r.json())["error"] == "bad_request", body
    async with session.get(f"{client.url}/v1/nope", headers=headers) as r:
        assert r.status == 404 and (await r.json())["error"] == "bad_request"


async def test_http_cancelling_kills_commands_and_releases_acquires(
    served: tuple[ContainerPool, ContainerPoolClient],
) -> None:
    service, client = served
    ref = await client.aacquire_container(spec())
    container = container_of(service, ref.container_id)
    running = asyncio.ensure_future(ref.arun(["sleep", "30"]))
    await until(lambda: service._leases[ref.container_id].execs)
    running.cancel()
    await until(
        lambda: container.cancelled == 1 and not service._leases[ref.container_id].execs
    )
    acquiring = asyncio.ensure_future(
        client.aacquire_container(spec(labels={"start_delay": "0.3"}))
    )
    await until(lambda: len(service._leases) == 2)
    acquiring.cancel()
    with pytest.raises(asyncio.CancelledError):
        await acquiring
    await until(lambda: len(service._leases) == 1, timeout=10)


async def test_http_poll_survives_a_lost_answer(
    served: tuple[ContainerPool, ContainerPoolClient], monkeypatch: Any
) -> None:
    service, client = served
    ref = await client.aacquire_container(spec())
    real_send = client._request
    lost: list[str] = []

    async def lossy_send(method: str, url: str, **kwargs: Any) -> Any:
        reply = await real_send(method, url, **kwargs)
        if method == "GET" and "/exec/" in url and reply["done"] and not lost:
            lost.append(url)  # the service answered; the answer never arrived
            raise client_module._Lost("connection reset")
        return reply

    monkeypatch.setattr(client, "_request", lossy_send)
    monkeypatch.setattr(client_module, "_RETRY_DELAY", 0.01)
    assert (await ref.arun("echo survived")).stdout == "survived\n"
    assert lost  # the retried poll got the kept result
    await until(lambda: not service._leases[ref.container_id].execs)  # acknowledged

    async def unreachable(method: str, url: str, **kwargs: Any) -> Any:
        if method != "GET":  # polls get no answer; acquires lose theirs
            reply = await real_send(method, url, **kwargs)
            if not url.endswith("/v1/containers"):
                return reply
        raise client_module._Lost("connection reset")

    monkeypatch.setattr(client, "_request", unreachable)
    monkeypatch.setattr(client_module, "_POLL_RETRY_FOR", 0.2)
    with pytest.raises(PoolUnavailableError, match="lost the command"):
        await asyncio.wait_for(ref.arun(["sleep", "30"]), 5)
    await until(lambda: not service._leases[ref.container_id].execs)  # killed
    with pytest.raises(PoolUnavailableError):
        await client.aacquire_container(spec())
    await until(lambda: list(service._leases) == [ref.container_id])  # released


async def test_http_sync_release_service_file_and_env(
    served: tuple[ContainerPool, ContainerPoolClient], tmp_path: Any, monkeypatch: Any
) -> None:
    service, client = served
    ref = await client.aacquire_container(spec())
    await asyncio.to_thread(client.release_container, ref)
    await until(lambda: not service._leases)
    path = str(tmp_path / "service.json")
    for name in (client_module.POOL_URL_ENV, client_module.POOL_TOKEN_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(client_module.POOL_FILE_ENV, path)
    monkeypatch.setattr(client_module, "_RETRY_DELAY", 0.05)
    with pytest.raises(PoolUnavailableError, match="no container pool"):
        await ContainerPoolClient.afrom_env(wait=0)
    write_service_file(path, "http://127.0.0.1:1", "stale")  # a dead earlier run

    async def write_later() -> None:
        await asyncio.sleep(0.1)
        write_service_file(path, client.url, TOKEN)

    writer = asyncio.ensure_future(write_later())
    connected = await ContainerPoolClient.afrom_env(wait=10)
    await writer
    assert connected.url == client.url and stat.S_IMODE(os.stat(path).st_mode) == 0o600
    await connected.aclose()
    # A wrong token from the environment fails at once: waiting won't fix it.
    monkeypatch.setenv(client_module.POOL_URL_ENV, client.url)
    monkeypatch.setenv(client_module.POOL_TOKEN_ENV, "wrong")
    with pytest.raises(PoolUnavailableError, match="token"):
        await asyncio.wait_for(ContainerPoolClient.afrom_env(wait=60), 5)


async def test_http_release_all_keeps_what_it_failed_to_release(
    served: tuple[ContainerPool, ContainerPoolClient], monkeypatch: Any
) -> None:
    service, client = served
    kept, _ = [await client.aacquire_container(spec()) for _ in range(2)]
    real_send = client._request
    dropped: list[str] = []

    async def lossy_send(method: str, url: str, **kwargs: Any) -> Any:
        if method == "DELETE" and url.endswith(kept.container_id) and not dropped:
            dropped.append(url)  # lost before it reached the service
            raise client_module._Lost("connection reset")
        return await real_send(method, url, **kwargs)

    monkeypatch.setattr(client, "_request", lossy_send)
    await client.arelease_all()
    await until(lambda: list(service._leases) == [kept.container_id])
    await client.arelease_all()  # retries it
    await until(lambda: not service._leases)
    assert dropped and not client._refs


async def test_client_owns_its_pool(
    served: tuple[ContainerPool, ContainerPoolClient],
) -> None:
    _, served_client = served
    async with ContainerPoolClient(served_client.url, TOKEN) as client:
        await client.astatus()
        session = client._http
        assert session is not None and not session.closed
        with pytest.raises(ContainerPoolError, match="one event loop"):
            await asyncio.to_thread(asyncio.run, client.astatus())
    assert session.closed and client._http is None
    with pytest.raises(PoolUnavailableError, match="closed"):  # for good
        await client.astatus()


# serve(), with a fake manager


async def wait_hosts(client: ContainerPoolClient, count: int) -> None:
    for _ in range(100):
        if len((await client.astatus()).hosts) >= count:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"fewer than {count} hosts joined")


class FakeManager:
    def __init__(self, fail: bool = False, delay: float = 0.0) -> None:
        self.machines: list[FakeMachine] = []
        self.events: list[str] = []  # "released" (a worker), "shut down"
        self.fail = fail
        self.delay = delay  # e.g. the workers wait in a queue

    @contextlib.asynccontextmanager
    async def aacquire_machine(self, **kwargs: Any) -> AsyncIterator[FakeMachine]:
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("no workers")
        machine = FakeMachine(f"w{len(self.machines)}")
        self.machines.append(machine)
        try:
            yield machine
        finally:
            self.events.append("released" if machine.torn_down else "released early")

    async def ashutdown(self) -> None:
        self.events.append("shut down")


def serve_with(manager: FakeManager, path: str, **kwargs: Any) -> Any:
    kwargs.setdefault("_container_factory", FakeContainer)
    return serve(
        lambda: manager,  # type: ignore[arg-type,return-value]
        service_file=path,
        host="127.0.0.1",
        **kwargs,
    )


async def test_serve_shuts_down_on_sigterm(tmp_path: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(server_module, "_STOP_BUDGET", (200.0, 0.5))
    path, manager = str(tmp_path / "service.json"), FakeManager()
    containers: list[FakeContainer] = []

    def factory(*args: Any) -> FakeContainer:
        containers.append(FakeContainer(*args))
        return containers[-1]

    serving_task = asyncio.ensure_future(
        serve_with(
            manager,
            path,
            num_workers=2,
            provision_hooks=RecordingHooks(),
            _container_factory=factory,
        )
    )
    await until(lambda: os.path.exists(path))
    async with ContainerPoolClient.from_file(path) as client:
        await wait_hosts(client, 2)
        await client.aacquire_container(spec(labels={"stop_delay": "5"}))
        started = asyncio.get_running_loop().time()
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL  # serve's handler
        os.kill(os.getpid(), signal.SIGTERM)
        assert await asyncio.wait_for(serving_task, 40) == 0
    assert asyncio.get_running_loop().time() - started < 5  # the short budgets
    assert not os.path.exists(path) and containers[0].cancelled == 1  # abandoned
    assert manager.events == ["released", "released", "shut down"]  # after teardown


def test_sigterm_shutdown_fits_slurms_kill_wait() -> None:
    stages = (
        server_module._STOP_BUDGET,
        server_module._TEARDOWN_BUDGET,
        server_module._RELEASE_BUDGET,
        server_module._MANAGER_BUDGET,
    )
    # Leasing tasks 1 s; each stage's short budget + 1 s of grace; closing the
    # server 1 s; the process's exit (Monarch) about 1 s.
    assert 1 + sum(short + 1 for _, short in stages) + 1 + 1 <= 30


def test_fault_hook_claims_agentbox_failures(monkeypatch: Any) -> None:
    import monarch.actor

    class Failure:
        def __init__(self, mesh_name: str) -> None:
            self.mesh_name = mesh_name

    previous: list[str] = []
    monkeypatch.setattr(
        monarch.actor, "unhandled_fault_hook", lambda f: previous.append(f.mesh_name)
    )
    monkeypatch.setattr(server_module, "_fault_hook_installed", False)
    server_module._install_fault_hook()
    hook = monarch.actor.unhandled_fault_hook
    server_module._install_fault_hook()  # once per process
    assert monarch.actor.unhandled_fault_hook is hook
    hook(Failure("agentbox_procs_x-abc"))
    hook(Failure("generator_0-abc"))
    assert previous == ["generator_0-abc"]


async def test_serve_exits_idle_or_without_workers(
    tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=server_module.__name__)
    monkeypatch.setattr(server_module, "_POLL_INTERVAL", 0.05)
    monkeypatch.setattr(server_module, "_STATUS_INTERVAL", 0.0)
    monkeypatch.setattr(server_module, "_STOP_BUDGET", (100.0, 0.3))
    # Idle: an acquire still waiting for room doesn't count as activity.
    path, manager = str(tmp_path / "a.json"), FakeManager()
    serving_task = asyncio.ensure_future(
        serve_with(
            manager,
            path,
            num_workers=1,
            idle_timeout=0.2,
            config=ContainerPoolConfig(max_containers_per_host=1),
        )
    )
    await until(lambda: os.path.exists(path))
    client = ContainerPoolClient.from_file(path)
    await wait_hosts(client, 1)
    await client.aacquire_container(spec(labels={"stop_delay": "5"}))
    pending = asyncio.ensure_future(client.aacquire_container(spec()))
    await until(lambda: not os.path.exists(path))  # shutting down
    with pytest.raises(PoolUnavailableError):  # at once, not at the stage's end
        await asyncio.wait_for(pending, 5)
    assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL  # serve's handler
    os.kill(os.getpid(), signal.SIGTERM)  # mid-shutdown: hurry the slow stop
    assert await asyncio.wait_for(serving_task, 10) == 0
    assert "status: 1 hosts (0 gone), 1 of 1 slots in use, 1 waiting" in caplog.text
    await client.aclose()
    # No client ever came; a newer run has written its own service file meanwhile.
    path = str(tmp_path / "b.json")
    serving_task = asyncio.ensure_future(
        serve_with(FakeManager(), path, num_workers=1, startup_timeout=0.2)
    )
    await until(lambda: os.path.exists(path))
    write_service_file(path, "http://127.0.0.1:2", "a-newer-run")
    assert await asyncio.wait_for(serving_task, 10) == 0
    assert read_service_file(path) == ("http://127.0.0.1:2", "a-newer-run")
    # No worker could be added.
    path = str(tmp_path / "c.json")
    code = await asyncio.wait_for(
        serve_with(FakeManager(fail=True), path, num_workers=1), 10
    )
    assert code == 1
    # Serving failed (the service file's directory is gone).
    path = str(tmp_path / "gone" / "e.json")
    assert (
        await asyncio.wait_for(serve_with(FakeManager(), path, num_workers=1), 10) == 1
    )
    # Every worker is gone.
    path, manager = str(tmp_path / "d.json"), FakeManager()
    serving_task = asyncio.ensure_future(serve_with(manager, path, num_workers=1))
    await until(lambda: os.path.exists(path))
    async with ContainerPoolClient.from_file(path) as client:
        await wait_hosts(client, 1)
        manager.machines[0].gone = True
        with pytest.raises(ContainerStartError):
            await client.aacquire_container(spec())
    assert await asyncio.wait_for(serving_task, 10) == 1
    assert "every worker is gone" in caplog.text and manager.events[-1] == "shut down"


async def test_serve_doesnt_idle_waiting_for_a_worker_or_during_a_start(
    tmp_path: Any, monkeypatch: Any
) -> None:
    monkeypatch.setattr(server_module, "_POLL_INTERVAL", 0.05)
    path, manager = str(tmp_path / "s.json"), FakeManager(delay=0.6)
    serving_task = asyncio.ensure_future(
        serve_with(manager, path, num_workers=1, idle_timeout=0.4)
    )
    await until(lambda: os.path.exists(path))
    async with ContainerPoolClient.from_file(path) as client:
        # Waits for the worker longer than the idle timeout (the clock restarts
        # when the worker joins), then starts for longer than it (a start counts
        # as activity), with no other requests meanwhile.
        ref = await client.aacquire_container(spec(labels={"start_delay": "0.8"}))
        await client.arelease_container(ref)
    assert await asyncio.wait_for(serving_task, 10) == 0  # then idle
    assert manager.events[-1] == "shut down"
