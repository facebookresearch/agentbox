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
import os
import pickle
import signal
import stat
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from agentbox.applications.container_pool import (
    AcquireTimeoutError,
    client as client_module,
    ContainerFileError,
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

    async def ahostname(self) -> str:
        return f"host-{self.name}"


class FakeContainer:
    def __init__(
        self, machine: FakeMachine, plan: ContainerPlan, spec: ContainerSpec, name: str
    ) -> None:
        self.machine = machine
        self.labels = spec.labels
        self.stopped = 0
        self.cancelled = 0
        self.error: BaseException | None = None

    async def astart(self) -> None:
        if self.machine.gone:
            try:
                raise RuntimeError("worker proc stopped")
            except RuntimeError as failure:
                raise TaskPoolUnavailable("task pool service failed") from failure
        await asyncio.sleep(float(self.labels.get("start_delay", "0")))
        if self.labels.get("fail_start"):
            raise RuntimeError("bad image")

    async def arun(self, argv: list[str], **kwargs: Any) -> CompletedProcess[bytes]:
        if self.error is not None:
            raise self.error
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
        await asyncio.sleep(float(self.labels.get("stop_delay", "0")))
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


def new_service(workdir: str = "/tmp", **config: Any) -> ContainerPool:
    return ContainerPool(
        ContainerPoolConfig(**config),
        RecordingHooks(workdir),
        FakeContainer,
    )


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
    assert ref.url == "http://h:1/v1/containers/abc"
    copy = pickle.loads(pickle.dumps(ref))
    assert copy == ref and copy._client is None and b"secret" not in pickle.dumps(ref)
    with pytest.raises(ContainerPoolError, match="attach"):
        await copy.arun(["true"])
    assert client.attach(copy)._client is client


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


def test_client_import_skips_the_server_side() -> None:
    check = (
        "import sys; from agentbox.applications.container_pool import "
        "ContainerPoolClient; "
        "assert not {'agentbox.applications.container_pool.server', "
        "'agentbox.applications.container_pool._service', 'aiohttp.web'} "
        "& set(sys.modules), sorted(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", check], check=True)


# The service core


async def test_placement_spreads_and_caps() -> None:
    service = await make_service(hosts=2, max_containers_per_host=2)
    replies = [await service.acquire(f"l{i}", spec(), None) for i in range(4)]
    assert sorted(r["hostname"] for r in replies) == [
        "host-h0",
        "host-h0",
        "host-h1",
        "host-h1",
    ]
    with pytest.raises(ServiceFailure) as full:
        await service.acquire("l4", spec(), 0.05)
    assert full.value.kind == "acquire_timeout"
    status = service.status()
    assert (status.in_use, status.available, status.waiting) == (4, 0, 0)


async def test_dead_host_is_left_out() -> None:
    service = await make_service(hosts=2, max_containers_per_host=4)
    service._hosts["h0"].machine.gone = True  # type: ignore[attr-defined]
    hostnames = []
    for i in range(4):
        try:
            hostnames.append((await service.acquire(f"l{i}", spec(), None))["hostname"])
        except ServiceFailure as failure:
            assert failure.kind == "start_failed"
            assert "TaskPoolUnavailable" in failure.message
            hostnames.append("failed")
    # The first start on h0 fails and marks it dead; the rest go to h1.
    assert hostnames == ["failed", "host-h1", "host-h1", "host-h1"]
    status = service.status()
    assert list(status.hosts) == ["h1"] and (status.total, status.in_use) == (4, 3)
    # An ordinary start failure doesn't mark its host dead.
    with pytest.raises(ServiceFailure):
        await service.acquire("bad", spec(labels={"fail_start": "1"}), None)
    assert not service._hosts["h1"].dead
    await service.shutdown()


async def test_lifecycle_and_hooks() -> None:
    service = await make_service(hosts=1)
    reply = await service.acquire("l1", spec(), None)
    assert reply["workdir"] == "/tmp" and reply["info"]["prepared"] == "yes"
    assert (await run(service, "l1", ["pwd"]))["stdout"] == b"/tmp\n"
    container = container_of(service, "l1")
    service.release("l1")
    await until(lambda: container.stopped == 1 and not service._leases)
    assert events(service, "h0") == ["prepare", "started", "cleanup"]
    with pytest.raises(ServiceFailure, match="not running"):
        await run(service, "l1", ["true"])
    service.release("l1")  # unknown ids are fine
    await service.acquire("l2", spec(), None)
    with pytest.raises(ServiceFailure) as conflict:
        await service.acquire("l2", spec(), None)
    assert conflict.value.kind == "conflict"


async def test_release_while_waiting_or_starting() -> None:
    service = await make_service(hosts=1, max_containers_per_host=1)
    await service.acquire("held", spec(), None)
    waiting = asyncio.ensure_future(service.acquire("waiting", spec(), None))
    await until(lambda: service.status().waiting == 1)
    service.release("waiting")
    with pytest.raises(ServiceFailure, match="released"):
        await waiting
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
    assert (await first)["hostname"] == "host-h0"
    assert not second.done()
    service.release("a")
    assert (await second)["hostname"] == "host-h0"


async def test_commands() -> None:
    service = await make_service(hosts=1)
    await service.acquire("l1", spec(), None)
    container = container_of(service, "l1")
    # Command ids are unique per container.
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
    assert container.stopped == 1 and not service._abandoned
    with pytest.raises(ServiceFailure, match="bad image") as failure:
        await failing
    assert failure.value.kind == "start_failed"
    await service.shutdown(5.0)  # again: nothing to do
    assert events(service, "h0") == ["prepare", "cleanup", "teardown"]
    assert service.status().in_use == 0


async def test_shutdown_abandons_slow_stops() -> None:
    service = await make_service(hosts=1)
    await service.acquire("l1", spec(labels={"stop_delay": "30"}), None)
    container = container_of(service, "l1")
    started = asyncio.get_running_loop().time()
    await service.shutdown(0.5)
    assert asyncio.get_running_loop().time() - started < 2
    assert container.stopped == 0 and service._abandoned
    assert events(service, "h0")[-1] == "teardown"
    with pytest.raises(ServiceFailure, match="shutting down"):
        await service.acquire("l2", spec(), None)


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
    assert (
        ref.url == f"{client.url}/v1/containers/{ref.container_id}"
        and ref.info["prepared"] == "yes"
    )
    result = await ref.arun("echo hi; echo err >&2; exit 3")
    assert isinstance(
        result, subprocess.CompletedProcess
    )  # stdlib types: a thin client
    assert (result.returncode, result.stdout, result.stderr) == (3, "hi\n", "err\n")
    with pytest.raises(subprocess.CalledProcessError):
        await ref.arun(["false"], check=True)
    assert (await ref.arun(["printf", "\\377"], text=False)).stdout == b"\xff"
    assert (await ref.arun(["cat"], input="piped")).stdout == "piped"
    assert (await ref.arun(["sh", "-c", "echo $X"], env={"X": "1"})).stdout == "1\n"
    with pytest.raises(subprocess.TimeoutExpired):
        await ref.arun(["sleep", "5"], timeout=0.1)
    monkeypatch.setattr(client_module, "_POLL_WAIT", 0.1)  # several polls per command
    assert (await ref.arun("sleep 0.5; echo late")).stdout == "late\n"
    results = await asyncio.gather(*(ref.arun(f"echo {i}") for i in range(20)))
    assert [r.stdout for r in results] == [f"{i}\n" for i in range(20)]
    service.config.max_output_bytes = 2
    assert (await ref.arun(["printf", "a\\303\\251"])).stdout == "a�"  # cut inside é
    await client.arelease_container(ref)
    await until(lambda: not service._leases)
    with pytest.raises(ContainerUnavailableError):
        await ref.arun(["true"])


async def test_http_files(
    served: tuple[ContainerPool, ContainerPoolClient], tmp_path: Any
) -> None:
    _, client = served
    ref = await client.aacquire_container(spec())
    data = os.urandom(25 * 1024 * 1024)  # task archives reach 22 MiB
    await ref.awrite_bytes("big/archive.tar", data)
    assert (tmp_path / "big/archive.tar").read_bytes() == data
    assert await ref.aread_bytes("big/archive.tar") == data
    assert await ref.aread_bytes("big/archive.tar", max_bytes=4) == data[:4]
    with pytest.raises(ContainerFileError, match="No such file"):
        await ref.aread_bytes("missing")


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
    monkeypatch.setattr(client_module, "_POLL_RETRY_DELAY", 0.01)
    assert (await ref.arun("echo survived")).stdout == "survived\n"
    assert lost  # the retried poll got the kept result
    await until(lambda: not service._leases[ref.container_id].execs)  # acknowledged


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
    monkeypatch.setattr(client_module, "_CONNECT_RETRY_DELAY", 0.05)
    with pytest.raises(PoolUnavailableError, match="no container pool"):
        await ContainerPoolClient.afrom_env(wait=0)
    write_service_file(path, "http://127.0.0.1:1", "stale")  # a dead earlier run

    async def write_later() -> None:
        await asyncio.sleep(0.5)
        write_service_file(path, client.url, TOKEN)

    writer = asyncio.ensure_future(write_later())
    connected = await ContainerPoolClient.afrom_env(wait=10)
    await writer
    assert connected.url == client.url and stat.S_IMODE(os.stat(path).st_mode) == 0o600
    await connected.aclose()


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


# serve(), with a fake manager


async def wait_hosts(client: ContainerPoolClient, count: int) -> None:
    for _ in range(100):
        if len((await client.astatus()).hosts) >= count:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"fewer than {count} hosts joined")


class FakeManager:
    def __init__(self, fail: bool = False) -> None:
        self.machines: list[FakeMachine] = []
        self.released = 0
        self.shut_down = False
        self.fail = fail

    @contextlib.asynccontextmanager
    async def aacquire_machine(self, **kwargs: Any) -> AsyncIterator[FakeMachine]:
        if self.fail:
            raise RuntimeError("no workers")
        machine = FakeMachine(f"w{len(self.machines)}")
        self.machines.append(machine)
        try:
            yield machine
        finally:
            self.released += 1

    async def ashutdown(self) -> None:
        self.shut_down = True


def serve_with(manager: FakeManager, path: str, **kwargs: Any) -> Any:
    kwargs.setdefault("_container_factory", FakeContainer)
    return serve(
        lambda: manager,  # type: ignore[arg-type,return-value]
        service_file=path,
        host="127.0.0.1",
        **kwargs,
    )


async def test_serve_shuts_down_on_sigterm(tmp_path: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(server_module, "_STOP_BUDGET", (200.0, 2.0))
    cleaned: list[str] = []

    class Hooks(ProvisionHooks):  # copied per host: record outside
        async def cleanup(self, machine: Any, plan: ContainerPlan) -> None:
            cleaned.append(plan.image)

    containers: list[FakeContainer] = []

    def factory(m: Any, p: ContainerPlan, s: ContainerSpec, n: str) -> FakeContainer:
        containers.append(FakeContainer(m, p, s, n))
        return containers[-1]

    path, manager = str(tmp_path / "service.json"), FakeManager()
    serving_task = asyncio.ensure_future(
        serve_with(
            manager,
            path,
            num_workers=2,
            provision_hooks=Hooks(),
            _container_factory=factory,
        )
    )
    await until(lambda: os.path.exists(path))
    async with ContainerPoolClient.from_file(path) as client:
        await wait_hosts(client, 2)
        await client.aacquire_container(spec(labels={"stop_delay": "0.2"}))
        await client.aacquire_container(spec(labels={"stop_delay": "60"}))
        started = asyncio.get_running_loop().time()
        os.kill(os.getpid(), signal.SIGTERM)
        assert await asyncio.wait_for(serving_task, 40) == 0
    assert asyncio.get_running_loop().time() - started < 5  # the short budgets
    # The fast stop finished and was cleaned up; the slow one was abandoned.
    assert [c.stopped for c in containers] == [1, 0] and len(cleaned) == 1
    assert not os.path.exists(path) and manager.released == 2 and manager.shut_down


def test_fault_hook_claims_agentbox_failures(monkeypatch: Any) -> None:
    from agentbox.actors import manager

    class Failure:
        def __init__(self, mesh_name: str) -> None:
            self.mesh_name = mesh_name

    class Previous:
        def __supervise__(self, failure: Any) -> str:
            return "previous"

    installed: list[Any] = []

    class Accessor:
        def get_client_hooks(self) -> Any:
            return Previous()

        def set_client_hooks(self, hooks: Any) -> None:
            installed.append(hooks)

    monkeypatch.setattr(manager, "_monarch_client_hooks", lambda: Accessor())
    monkeypatch.setattr(server_module, "_fault_hook_installed", False)
    server_module._install_fault_hook()
    server_module._install_fault_hook()  # once per process
    (hook,) = installed
    assert hook.__supervise__(Failure("agentbox_procs_x-abc")) is True
    assert hook.__supervise__(Failure("generator_0-abc")) == "previous"


async def test_serve_exits_idle_or_without_workers(
    tmp_path: Any, monkeypatch: Any
) -> None:
    monkeypatch.setattr(server_module, "_POLL_INTERVAL", 0.05)
    monkeypatch.setattr(server_module, "_STOP_BUDGET", (100.0, 1.0))
    # Idle: an acquire still waiting for room doesn't count as activity.
    path, manager = str(tmp_path / "a.json"), FakeManager()
    serving_task = asyncio.ensure_future(
        serve_with(
            manager,
            path,
            num_workers=1,
            idle_timeout=0.5,
            config=ContainerPoolConfig(max_containers_per_host=1),
        )
    )
    await until(lambda: os.path.exists(path))
    client = ContainerPoolClient.from_file(path)
    await wait_hosts(client, 1)
    await client.aacquire_container(spec(labels={"stop_delay": "60"}))
    pending = asyncio.ensure_future(client.aacquire_container(spec()))
    await until(lambda: not os.path.exists(path))  # shutting down
    await asyncio.sleep(0.1)
    os.kill(os.getpid(), signal.SIGTERM)  # mid-shutdown: hurry the slow stop
    assert await asyncio.wait_for(serving_task, 10) == 0
    with pytest.raises(ContainerPoolError):
        await pending
    await client.aclose()
    # No client ever came; a newer run has written its own service file meanwhile.
    path = str(tmp_path / "b.json")
    serving_task = asyncio.ensure_future(
        serve_with(FakeManager(), path, num_workers=1, startup_timeout=0.3)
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
