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


"""Unit tests for agentbox.service: placement, client plumbing, and the actor logic."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pickle
import stat
from typing import Any

import pytest
from _endpoints import call_endpoint
from agentbox import FileCopyError
from agentbox.remote.subprocess import CompletedProcess, TimeoutExpired
from agentbox.service import (
    _service,
    _token,
    AcquireTimeoutError,
    AgentBoxClient,
    client as client_module,
    ContainerHooks,
    ContainerNotFoundError,
    ContainerPlan,
    ContainerRef,
    ContainerServiceError,
    ContainerSpec,
    ContainerStartError,
    ContainerUnavailableError,
    ServiceConfig,
    ServiceUnavailableError,
)
from agentbox.service.__main__ import load_hooks
from agentbox.service._placement import Placement
from agentbox.service._service import _Host, ContainerService
from agentbox.service.runner import write_token_file
from agentbox.tasks.pool import _TaskPoolUnavailable


def spec(**kwargs: Any) -> ContainerSpec:
    return ContainerSpec(image=kwargs.pop("image", "img.sif"), **kwargs)


# Placement


def test_placement_spreads_groups_then_load() -> None:
    placement = Placement(ServiceConfig(max_containers_per_host=4))
    for key in ("a", "b"):
        placement.add_host(key)
    picks = []
    for _ in range(4):
        key = placement.pick(spec(group_key="g"))
        assert key is not None
        placement.reserve(key, spec(group_key="g"))
        picks.append(key)
    assert sorted(picks) == ["a", "a", "b", "b"]
    placement.reserve("a", spec())
    assert placement.pick(spec()) == "b"


def test_placement_limits_and_budgets() -> None:
    config = ServiceConfig(max_containers_per_host=2, max_cpus_per_host=4.0)
    placement = Placement(config)
    placement.add_host("a")
    placement.reserve("a", spec(cpus=3.0))
    assert placement.pick(spec(cpus=2.0)) is None
    assert placement.pick(spec(cpus=1.0)) == "a"
    placement.reserve("a", spec(cpus=1.0))
    assert placement.pick(spec()) is None  # count limit
    placement.release("a", spec(cpus=3.0))
    assert placement.pick(spec(cpus=2.0)) == "a"


def test_placement_oversized_container_runs_alone() -> None:
    placement = Placement(ServiceConfig(max_memory_gb_per_host=8.0))
    placement.add_host("a")
    assert placement.pick(spec(memory_gb=16.0)) == "a"


def test_placement_dead_hosts() -> None:
    placement = Placement(ServiceConfig())
    placement.add_host("a")
    placement.add_host("b", live=False)
    assert placement.pick(spec()) == "a"
    assert placement.dead_fraction() == 0.5
    placement.mark_dead("a")
    assert placement.pick(spec()) is None
    assert placement.total_slots() == 0


# Plain data


def test_spec_and_config_validation() -> None:
    with pytest.raises(ValueError):
        ContainerSpec(image="")
    with pytest.raises(ValueError):
        spec(cpus=0)
    with pytest.raises(ValueError):
        ServiceConfig(max_containers_per_host=0)
    assert ServiceConfig(max_containers_per_host=3).effective_task_pool_capacity == 14
    assert ServiceConfig(task_pool_capacity=5).effective_task_pool_capacity == 5


def _fake_token(**override: str) -> str:
    payload = {"token": "monarch-token", **_token._versions(), **override}
    return (
        _token._PREFIX + base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    )


def test_token_decode_checks_versions() -> None:
    assert _token.decode(_fake_token()) == "monarch-token"
    with pytest.raises(ServiceUnavailableError, match="torchmonarch"):
        _token.decode(_fake_token(torchmonarch="0.0.1"))
    with pytest.raises(ServiceUnavailableError, match="not an AgentBox"):
        _token.decode("garbage")
    with pytest.raises(ServiceUnavailableError, match="malformed"):
        _token.decode(_token._PREFIX + "%%%")


def test_ref_pickles_compares_by_id_and_hides_token() -> None:
    ref = ContainerRef("abc", "host1", "/w", {"instance_name": "ab-0"}, _token="secret")
    copy = pickle.loads(pickle.dumps(ref))
    assert copy == ref and hash(copy) == hash(ref)
    assert copy._token == "secret"
    assert "secret" not in repr(ref)
    assert ContainerRef("abc", "other", None, {}, _token="x") == ref


@pytest.mark.parametrize(
    ("kind", "error_type"),
    [
        ("start", ContainerStartError),
        ("not_found", ContainerNotFoundError),
        ("unavailable", ContainerUnavailableError),
        ("service", ServiceUnavailableError),
        ("acquire_timeout", AcquireTimeoutError),
        ("file", FileCopyError),
        ("internal", ContainerServiceError),
    ],
)
def test_decode_maps_error_kinds(kind: str, error_type: type[Exception]) -> None:
    with pytest.raises(error_type, match="boom"):
        client_module._decode(("err", kind, ("boom",)))
    assert client_module._decode(("ok", 42)) == 42


def test_errors_pickle() -> None:
    error = AcquireTimeoutError("no capacity")
    copy = pickle.loads(pickle.dumps(error))
    assert isinstance(copy, TimeoutError) and isinstance(copy, ContainerServiceError)


async def test_afrom_env_waits_for_token_file(tmp_path: Any, monkeypatch: Any) -> None:
    path = tmp_path / "token"
    monkeypatch.delenv(client_module.TOKEN_ENV, raising=False)
    monkeypatch.setenv(client_module.TOKEN_FILE_ENV, str(path))
    with pytest.raises(ServiceUnavailableError, match="no service token"):
        await AgentBoxClient.afrom_env(wait=0)

    async def write_later() -> None:
        await asyncio.sleep(0.2)
        write_token_file(str(path), _fake_token())

    writer = asyncio.ensure_future(write_later())
    client = await AgentBoxClient.afrom_env(wait=10)
    await writer
    assert client._token == _fake_token()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_load_hooks() -> None:
    assert load_hooks(None) is None
    assert isinstance(
        load_hooks("agentbox.service.hooks:ContainerHooks"), ContainerHooks
    )
    with pytest.raises(ValueError):
        load_hooks("agentbox.service.hooks")
    with pytest.raises(TypeError):
        load_hooks("agentbox.service._types:ContainerSpec", {"image": "x"})


# The actor, with fake Machines and containers


class FakePort:
    def __init__(self) -> None:
        self.replies: list[Any] = []

    def send(self, value: Any) -> None:
        self.replies.append(value)


class FakeMachine:
    def __init__(self, name: str) -> None:
        self.name = name
        self.taken = False
        self.released = False

    def owns_failure(self, failure: object) -> bool:
        return failure == f"failure-of-{self.name}"

    def _take_containers(self) -> list[Any]:
        self.taken = True
        return []

    async def arelease(self) -> None:
        self.released = True


class FakeContainer:
    def __init__(
        self, machine: FakeMachine, plan: ContainerPlan, spec: ContainerSpec
    ) -> None:
        self.machine = machine
        self.plan = plan
        self.labels = spec.labels
        self.stopped = 0
        self.gate: asyncio.Event | None = None
        self.error: BaseException | None = None

    async def astart(self) -> None:
        await asyncio.sleep(float(self.labels.get("start_delay", "0")))
        if self.labels.get("fail_start"):
            raise RuntimeError("bad image")

    async def arun(self, argv: list[str], **kwargs: Any) -> CompletedProcess[Any]:
        if self.error is not None:
            raise self.error
        if self.gate is not None:
            await self.gate.wait()
        return CompletedProcess(argv, 0, f"ran {argv} in {kwargs.get('cwd')}", "")

    async def astop(self) -> None:
        self.stopped += 1


class RecordingHooks(ContainerHooks):
    def __init__(self) -> None:
        self.events: list[str] = []

    async def prepare(
        self, machine: Any, spec: ContainerSpec, plan: ContainerPlan
    ) -> ContainerPlan:
        self.events.append("prepare")
        plan.workdir = "/work"
        plan.info["prepared"] = "yes"
        return plan

    async def started(self, machine: Any, container: Any, plan: ContainerPlan) -> None:
        self.events.append("started")

    async def cleanup(self, machine: Any, plan: ContainerPlan) -> None:
        self.events.append("cleanup")

    async def teardown_host(self, machine: Any) -> None:
        self.events.append("teardown")


def make_service(hosts: int = 2, **config: Any) -> ContainerService:
    service = ContainerService(
        ServiceConfig(**config),
        RecordingHooks(),
        lambda m, p, s: FakeContainer(m, p, s),
    )
    for i in range(hosts):
        key = f"h{i}"
        service._hosts[key] = _Host(key, FakeMachine(key), RecordingHooks(), f"host{i}")  # type: ignore[arg-type]
        service._placement.add_host(key)
    return service


async def start(
    service: ContainerService, name: str, port: FakePort, *args: Any
) -> None:
    """Deliver a message: run the endpoint body, which starts the request's task."""
    await call_endpoint(service, name, port, *args)


async def call(service: ContainerService, name: str, *args: Any) -> Any:
    port = FakePort()
    await start(service, name, port, *args)
    for _ in range(500):
        if port.replies:
            break
        await asyncio.sleep(0.01)
    assert port.replies, f"no reply from {name}"
    return client_module._decode(port.replies[0])


async def until(condition: Any, timeout: float = 5.0) -> None:
    """Wait until *condition()* holds (instead of sleeping a fixed time)."""
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never held")


def hooks_of(service: ContainerService, lease_id: str) -> RecordingHooks:
    return service._hosts[service._leases[lease_id].host].hooks  # type: ignore[index,return-value]


async def test_acquire_run_release_lifecycle() -> None:
    service = make_service()
    reply = await call(service, "acquire", "l1", spec(), None)
    assert reply["workdir"] == "/work" and reply["info"]["prepared"] == "yes"
    hooks = hooks_of(service, "l1")
    container = service._leases["l1"].container
    rc, out, _ = await call(
        service, "run", "c1", "l1", ["ls"], None, None, None, None, True
    )
    assert rc == 0 and "in /work" in out
    await call(service, "release", "l1")
    assert container.stopped == 1
    assert hooks.events == ["prepare", "started", "cleanup"]
    with pytest.raises(ContainerUnavailableError, match="released"):
        await call(service, "run", "c2", "l1", ["ls"], None, None, None, None, True)
    with pytest.raises(ContainerNotFoundError):
        await call(service, "run", "c3", "nope", ["ls"], None, None, None, None, True)
    assert await call(service, "release", "l1") is None  # idempotent


async def test_release_during_start_stops_container_once_started() -> None:
    service = make_service(hosts=1)
    port = FakePort()
    await start(
        service, "acquire", port, "l1", spec(labels={"start_delay": "0.2"}), None
    )
    await asyncio.sleep(0.05)
    lease = service._leases["l1"]
    await call(service, "release", "l1")
    await asyncio.sleep(0.4)
    with pytest.raises(ContainerUnavailableError, match="released"):
        client_module._decode(port.replies[0])
    assert lease.container.stopped == 1
    assert service._hosts["h0"].hooks.events == ["prepare", "cleanup"]  # type: ignore[attr-defined]
    assert service._placement.in_use() == 0


async def test_failed_start_cleans_up() -> None:
    service = make_service(hosts=1)
    with pytest.raises(ContainerStartError, match="bad image"):
        await call(service, "acquire", "l1", spec(labels={"fail_start": "1"}), None)
    assert service._hosts["h0"].hooks.events == ["prepare", "cleanup"]  # type: ignore[attr-defined]
    assert service._placement.in_use() == 0 and not service._leases


async def test_acquire_waits_for_capacity_and_times_out() -> None:
    service = make_service(hosts=1, max_containers_per_host=1)
    await call(service, "acquire", "l1", spec(), None)
    with pytest.raises(AcquireTimeoutError):
        await call(service, "acquire", "l2", spec(), 0.1)
    port = FakePort()
    await start(service, "acquire", port, "l3", spec(), None)
    await until(lambda: service._status().waiting == 1)
    assert not port.replies
    await call(service, "release", "l1")
    for _ in range(100):
        if port.replies:
            break
        await asyncio.sleep(0.01)
    assert client_module._decode(port.replies[0])["hostname"] == "host0"


async def test_host_death_forgets_its_containers() -> None:
    service = make_service(hosts=2, max_containers_per_host=1)
    await call(service, "acquire", "l1", spec(), None)
    await call(service, "acquire", "l2", spec(), None)
    dead_key = service._leases["l1"].host
    dead = service._leases["l1"].container
    gate = asyncio.Event()
    dead.gate = gate
    port = FakePort()
    await start(
        service, "run", port, "c1", "l1", ["sleep"], None, None, None, None, True
    )
    await asyncio.sleep(0.05)
    assert service.__supervise__(f"failure-of-{dead_key}") is True
    await asyncio.sleep(0.05)
    with pytest.raises(ContainerUnavailableError, match="died"):
        client_module._decode(port.replies[0])
    with pytest.raises(ContainerUnavailableError, match="died"):
        await call(service, "run", "c2", "l1", ["ls"], None, None, None, None, True)
    assert dead.stopped == 0  # no RPCs to a dead host
    machine = service._hosts[dead_key].machine
    assert machine.taken and machine.released  # type: ignore[attr-defined]
    assert service._status().hosts[dead_key].live is False
    # The other host keeps working; one dead of two is at the default threshold.
    rc, _, _ = await call(
        service, "run", "c3", "l2", ["ls"], None, None, None, None, True
    )
    assert rc == 0
    assert service.__supervise__("agentbox_taskpool_x-1") is True
    assert service.__supervise__("someone_else") is False


async def test_task_pool_failure_marks_host_dead_and_dead_fraction_fails_acquires() -> (
    None
):
    service = make_service(hosts=1, max_dead_fraction=0.5)
    await call(service, "acquire", "l1", spec(), None)
    service._leases["l1"].container.error = _TaskPoolUnavailable("pool died")
    with pytest.raises(ContainerUnavailableError, match="died"):
        await call(service, "run", "c1", "l1", ["ls"], None, None, None, None, True)
    with pytest.raises(ServiceUnavailableError, match="1 of 1 hosts are dead"):
        await call(service, "acquire", "l2", spec(), None)


async def test_timeout_and_file_errors() -> None:
    service = make_service(hosts=1)
    await call(service, "acquire", "l1", spec(), None)
    container = service._leases["l1"].container
    container.error = TimeoutExpired(["sleep"], 1.0, "partial", "")
    with pytest.raises(client_module._CommandTimeout):
        await call(service, "run", "c1", "l1", ["sleep"], None, None, None, None, True)
    container.error = None
    original = container.arun

    async def failing(argv: list[str], **kwargs: Any) -> CompletedProcess[Any]:
        return CompletedProcess(argv, 1, b"", b"Permission denied")

    container.arun = failing
    with pytest.raises(FileCopyError, match="Permission denied"):
        await call(service, "write_bytes", "c2", "l1", "/x", b"data")
    container.arun = original


async def test_cancel_stops_a_running_command() -> None:
    service = make_service(hosts=1)
    await call(service, "acquire", "l1", spec(), None)
    container = service._leases["l1"].container
    container.gate = asyncio.Event()
    port = FakePort()
    await start(
        service, "run", port, "c1", "l1", ["sleep"], None, None, None, None, True
    )
    await asyncio.sleep(0.05)
    await call(service, "cancel", "c1")
    await asyncio.sleep(0.05)
    with pytest.raises(ContainerUnavailableError, match="cancelled"):
        client_module._decode(port.replies[0])
    assert not service._leases["l1"].calls


async def test_max_age_expires_containers(monkeypatch: Any) -> None:
    monkeypatch.setattr(_service, "_REAP_INTERVAL", 0.05)
    service = make_service(hosts=1)
    await call(service, "acquire", "l1", spec(max_age=0.1), None)
    container = service._leases["l1"].container
    await until(lambda: container.stopped == 1)
    with pytest.raises(ContainerUnavailableError, match="expired"):
        await call(service, "run", "c1", "l1", ["ls"], None, None, None, None, True)


async def test_shutdown_stops_everything() -> None:
    service = make_service(hosts=2)
    await call(service, "acquire", "l1", spec(), None)
    await call(service, "acquire", "l2", spec(), None)
    containers = [lease.container for lease in service._leases.values()]
    await call(service, "shutdown")
    assert all(c.stopped == 1 for c in containers)
    assert all("teardown" in host.hooks.events for host in service._hosts.values())  # type: ignore[attr-defined]
    assert all(host.machine.released for host in service._hosts.values())  # type: ignore[attr-defined]
    with pytest.raises(ServiceUnavailableError, match="shutting down"):
        await call(service, "acquire", "l3", spec(), None)


def test_delivery_failures_never_fail_the_service() -> None:
    service = make_service(hosts=0)
    assert service._handle_delivery_failure_event(object()) is True


async def test_command_cancelled_before_it_starts_still_replies() -> None:
    service = make_service(hosts=1)
    await call(service, "acquire", "l1", spec(), None)
    port = FakePort()
    await start(service, "run", port, "c1", "l1", ["ls"], None, None, None, None, True)
    # The host dies before the command's task ever runs.
    service._mark_dead("h0", "test")
    await until(lambda: port.replies)
    with pytest.raises(ContainerUnavailableError):
        client_module._decode(port.replies[0])


async def test_host_in_setup_is_not_dead() -> None:
    service = make_service(hosts=0)
    gate = asyncio.Event()

    class SlowHooks(ContainerHooks):
        async def setup_host(self, machine: Any) -> None:
            await gate.wait()

    service._hooks = SlowHooks()

    async def acreate(proc_mesh: Any, **kwargs: Any) -> Any:
        machine = FakeMachine("h0")
        machine.ahostname = lambda: _value("host0")  # type: ignore[attr-defined]
        return machine

    async def _value(value: Any) -> Any:
        return value

    original = _service.Machine.acreate
    _service.Machine.acreate = acreate  # type: ignore[assignment]
    try:
        adding = FakePort()
        await start(service, "add_host", adding, "h0", object())
        acquiring = FakePort()
        await start(service, "acquire", acquiring, "l1", spec(), None)
        await until(lambda: service._status().waiting == 1)
        assert not acquiring.replies  # waits, instead of "1 of 1 hosts are dead"
        gate.set()
        await until(lambda: acquiring.replies)
        assert client_module._decode(acquiring.replies[0])["hostname"] == "host0"
    finally:
        _service.Machine.acreate = original  # type: ignore[assignment]


async def test_host_reported_dead_while_being_added_stays_dead() -> None:
    service = make_service(hosts=0)

    async def acreate(proc_mesh: Any, **kwargs: Any) -> Any:
        service._mark_dead("h0", "worker died")  # e.g. the runner's report
        machine = FakeMachine("h0")

        async def hostname() -> str:
            return "host0"

        machine.ahostname = hostname  # type: ignore[attr-defined]
        return machine

    original = _service.Machine.acreate
    _service.Machine.acreate = acreate  # type: ignore[assignment]
    try:
        with pytest.raises(ContainerUnavailableError, match="died while being added"):
            await call(service, "add_host", "h0", object())
    finally:
        _service.Machine.acreate = original  # type: ignore[assignment]
    assert service._placement.num_live == 0 and service._placement.num_hosts == 1


async def test_busy_service_is_not_idle() -> None:
    service = make_service(hosts=1)
    await call(service, "acquire", "l1", spec(), None)
    service._leases["l1"].container.gate = asyncio.Event()
    port = FakePort()
    await start(
        service, "run", port, "c1", "l1", ["sleep"], None, None, None, None, True
    )
    await until(lambda: service._leases["l1"].calls)
    service._last_request = 0.0  # long ago
    assert service._status().idle_seconds == 0.0
    service._leases["l1"].container.gate.set()
    await until(lambda: port.replies)
    assert service._status().idle_seconds > 0


async def test_stopping_a_container_stops_its_actor(monkeypatch: Any) -> None:
    stopped: list[Any] = []

    async def astop_mesh(mesh: Any, **kwargs: Any) -> None:
        stopped.append(mesh)

    monkeypatch.setattr(_service.Machine, "_astop_mesh", staticmethod(astop_mesh))
    service = make_service(hosts=1)
    await call(service, "acquire", "l1", spec(), None)
    container = service._leases["l1"].container
    container._actor_mesh = "actor-mesh"
    await call(service, "release", "l1")
    assert stopped == ["actor-mesh"] and container._actor_mesh is None


# The client, against a stand-in for the joined service mesh


class FakeEndpoint:
    def __init__(self, mesh: FakeMesh, name: str) -> None:
        self.mesh = mesh
        self.name = name

    async def call_one(self, *args: Any) -> Any:
        self.mesh.calls.append((self.name, args))
        reply = self.mesh.replies.get(self.name)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return await reply(*args)
        return reply

    def broadcast(self, *args: Any) -> None:
        self.mesh.sent.append((self.name, args))


class FakeMesh:
    def __init__(self) -> None:
        self.replies: dict[str, Any] = {}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.sent: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> FakeEndpoint:
        return FakeEndpoint(self, name)


class FakeConnection:
    def __init__(self, mesh: FakeMesh) -> None:
        self._fake = mesh
        self.resets = 0

    def mesh(self) -> FakeMesh:
        return self._fake

    def reset(self) -> None:
        self.resets += 1


@pytest.fixture
def mesh(monkeypatch: Any) -> FakeMesh:
    fake = FakeMesh()
    connection = FakeConnection(fake)
    monkeypatch.setattr(client_module, "_connection", lambda token: connection)
    fake.connection = connection  # type: ignore[attr-defined]
    return fake


def make_ref() -> ContainerRef:
    return ContainerRef("lease1", "host1", "/w", {}, _token="tok")


async def test_client_arun_builds_the_result_and_maps_errors(mesh: FakeMesh) -> None:
    from agentbox import CalledProcessError

    ref = make_ref()
    mesh.replies["run"] = ("ok", (2, "out", "err"))
    result = await ref.arun("echo hi")
    assert (result.args, result.returncode, result.stdout) == ("echo hi", 2, "out")
    assert mesh.calls[-1][1][2] == ["/bin/sh", "-c", "echo hi"]
    with pytest.raises(CalledProcessError):
        await ref.arun(["false"], check=True)
    mesh.replies["run"] = ("err", "timeout", (1.0, "partial", ""))
    with pytest.raises(TimeoutExpired) as info:
        await ref.arun(["sleep", "9"], timeout=1.0)
    assert info.value.cmd == ["sleep", "9"] and info.value.output == "partial"
    # A lost service: a ref's container is unavailable; the join is retried later.
    mesh.replies["run"] = RuntimeError("supervision")
    with pytest.raises(ContainerUnavailableError, match="unreachable"):
        await ref.arun("true")
    assert mesh.connection.resets == 1  # type: ignore[attr-defined]


async def test_client_cancel_and_release_are_forwarded(mesh: FakeMesh) -> None:
    ref = make_ref()

    async def hang(*args: Any) -> Any:
        await asyncio.Event().wait()

    mesh.replies["run"] = hang
    task = asyncio.ensure_future(ref.arun("sleep 60"))
    await until(lambda: mesh.calls)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    call_id = mesh.calls[-1][1][0]
    assert mesh.sent == [("cancel", (call_id,))]

    client = AgentBoxClient.__new__(AgentBoxClient)
    client._token, client._refs = "tok", {}
    mesh.replies["acquire"] = ("err", "acquire_timeout", ("full",))
    with pytest.raises(AcquireTimeoutError):
        await client.aacquire_container(spec(), timeout=1.0)
    lease_id = mesh.calls[-1][1][0]
    assert mesh.sent[-1] == ("release", (lease_id,))
    mesh.replies["acquire"] = ("ok", {"hostname": "h", "workdir": None, "info": {}})
    mesh.replies["release"] = ("ok", None)
    refs = [await client.aacquire_container(spec()) for _ in range(2)]
    await client.arelease_all()
    released = [args[0] for name, args in mesh.calls if name == "release"]
    assert released == [ref.container_id for ref in refs] and not client._refs
    mesh.replies["status"] = RuntimeError("gone")
    with pytest.raises(ServiceUnavailableError):
        await client.astatus()
