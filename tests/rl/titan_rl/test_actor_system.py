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


"""Tests for the TitanRL colocated actor system (need torchtitan)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torchtitan")
pytest.importorskip("verifiers.v1")

import torchtitan.rl.actors.monarch.system as titan_system  # noqa: E402
from agentbox.actors.mesh_schema import is_agentbox_failure  # noqa: E402
from agentbox.applications.container_pool import (  # noqa: E402
    ContainerPoolStatus,
    HostStatus,
)
from rl.titan_rl import actor_system as actor_system_module  # noqa: E402
from rl.titan_rl.actor_system import ColocatedActorSystem  # noqa: E402
from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker  # noqa: E402


def test_colocated_config() -> None:
    assert ColocatedActorSystem.Config().sif_dir == ""  # pulls each task's image
    config = ColocatedActorSystem.Config(sif_dir="/sif")
    assert type(config.build()) is ColocatedActorSystem


EVENTS: list[str] = []


class FakeProcs:
    def __init__(self, hosts: int) -> None:
        self.hosts = hosts
        self.stopped = False

    def flatten(self, dim: str) -> FakeProcs:
        return self

    def size(self) -> int:
        return self.hosts

    def slice(self, **coords: int) -> int:
        return coords["rank"]

    async def stop(self) -> None:
        self.stopped = True
        EVENTS.append("procs stopped")


class FakeHostMesh:
    def __init__(self, hosts: int) -> None:
        self.hosts = hosts
        self.spawned: list[dict[str, Any]] = []
        self.procs: list[FakeProcs] = []

    def spawn_procs(self, *, per_host: dict[str, int], name: str) -> FakeProcs:
        self.spawned.append({"per_host": per_host, "name": name})
        self.procs.append(FakeProcs(self.hosts))
        return self.procs[-1]


class FakeWorkerMesh:
    def __init__(self) -> None:
        self.spawned: dict[str, Any] = {}

    def spawn(self, name: str, actor: type, **kwargs: Any) -> str:
        self.spawned = {"name": name, "actor": actor, **kwargs}
        return "workers"

    async def stop(self) -> None:
        pass


class FakeMachine:
    def __init__(self, procs: Any, capacity: int) -> None:
        self.procs = procs
        self.capacity = capacity
        self.released = False

    @classmethod
    async def acreate(cls, procs: Any, *, task_pool_capacity: int) -> FakeMachine:
        if procs == "broken":
            raise RuntimeError("host down")
        return cls(procs, task_pool_capacity)

    async def arelease(self) -> None:
        self.released = True
        EVENTS.append("machine released")


class FakeService:
    def __init__(self, machines: list[Any], live: bool = True) -> None:
        self.url = "http://10.0.0.1:4321"
        self.token = "tok"
        self.machines = machines
        self.live = live
        self.shut_down = False

    def status(self) -> ContainerPoolStatus:
        hosts = {
            f"host{i}": HostStatus(f"h{i}", 0)
            for i in range(len(self.machines) if self.live else 0)
        }
        return ContainerPoolStatus(4, 0, 4, hosts, 0)

    async def aadd_machine(self, machine: Any) -> str:
        self.machines.append(machine)
        return f"h{len(self.machines)}"

    async def ashutdown(self, budget: float = 120.0) -> None:
        self.shut_down = True
        self.budget = budget
        EVENTS.append("service shut down")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"worker_mesh": FakeWorkerMesh(), "live": True}

    async def start(
        *, provision_hooks: Any, config: Any, install_fault_hook: bool
    ) -> FakeService:
        state.update(
            provisioner=provision_hooks, config=config, fault_hook=install_fault_hook
        )
        state["service"] = FakeService([], live=state["live"])
        state["machines"] = state["service"].machines
        return state["service"]

    EVENTS.clear()

    monkeypatch.setattr(actor_system_module, "start_container_pool", start)
    monkeypatch.setattr(actor_system_module, "Machine", FakeMachine)
    monkeypatch.setattr(titan_system, "spawn_cpu_procs", lambda n: state["worker_mesh"])
    monkeypatch.setattr(actor_system_module, "replace", lambda c, **kw: kw)
    return state


def make_system(
    host_meshes: list[Any], trainer: Any = None, **config: Any
) -> ColocatedActorSystem:
    meshes = type("HM", (), {"generators": host_meshes, "trainer": trainer})()
    return ColocatedActorSystem(
        ColocatedActorSystem.Config(sif_dir="/sif", install_fault_hook=False, **config),
        host_meshes=meshes,  # type: ignore[arg-type]
    )


def worker_config() -> Any:
    return AgentBoxVerifiersRolloutWorker.Config.__new__(
        AgentBoxVerifiersRolloutWorker.Config
    )


async def test_spawn_starts_the_service_and_hands_out_its_url(
    fakes: dict[str, Any],
) -> None:
    shared = FakeHostMesh(hosts=2)
    system = make_system([shared, shared])
    result = await system.spawn_rollout_workers(
        worker_config(), num_workers=3, num_threads=1
    )
    assert result == "workers"
    # Generators sharing a node share one HostMesh: AgentBox procs go there once.
    assert shared.spawned == [
        {"per_host": {"procs": 1}, "name": "agentbox_procs_titanrl_0"}
    ]
    # The fault hook must tell these procs' failures from the job's own.
    failure = SimpleNamespace(mesh_name=f"{shared.spawned[0]['name']}-AbCdEf")
    assert is_agentbox_failure(failure)
    assert [m.procs for m in fakes["machines"]] == [0, 1]
    assert fakes["machines"][0].capacity == 2 * 64 + 8
    assert fakes["provisioner"].sif_dir == "/sif"
    assert fakes["provisioner"].limits  # per-container caps on by default
    assert fakes["provisioner"].memory_headroom_gb == 4.0
    assert fakes["config"].max_containers_per_host == 64
    assert fakes["worker_mesh"].spawned["worker_config"] == {
        "service_url": "http://10.0.0.1:4321",
        "service_token": "tok",
    }
    assert fakes["fault_hook"] is False  # the test system turns it off
    await system.stop_rollout_workers()
    assert fakes["service"].shut_down and shared.procs[0].stopped
    # The pool gets most of the shutdown timeout, not its 120 s default.
    assert fakes["service"].budget == actor_system_module._SERVICE_SHUTDOWN_BUDGET
    assert all(m.released for m in fakes["machines"])
    assert EVENTS == [
        "service shut down",
        "machine released",
        "machine released",
        "procs stopped",
    ]
    await system.stop_rollout_workers()  # idempotent


async def test_spawn_fails_without_hosts(fakes: dict[str, Any]) -> None:
    fakes["live"] = False
    with pytest.raises(RuntimeError, match="no AgentBox host"):
        await make_system([FakeHostMesh(hosts=1)]).spawn_rollout_workers(
            worker_config(), num_workers=1, num_threads=1
        )


async def test_hosts_that_fail_to_start_are_left_out(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    system = make_system([FakeHostMesh(hosts=2)])
    monkeypatch.setattr(
        FakeProcs, "slice", lambda self, rank: "broken" if rank == 0 else rank
    )
    await system.spawn_rollout_workers(worker_config(), num_workers=1, num_threads=1)
    assert [m.procs for m in fakes["machines"]] == [1]
    await system.stop_rollout_workers()


async def test_trainer_hosts_are_opt_in(fakes: dict[str, Any]) -> None:
    generators, trainer = FakeHostMesh(hosts=2), FakeHostMesh(hosts=2)
    system = make_system([generators], trainer=trainer)
    await system.spawn_rollout_workers(worker_config(), num_workers=1, num_threads=1)
    assert not trainer.spawned and len(fakes["machines"]) == 2
    await system.stop_rollout_workers()
    fakes["machines"].clear()
    system = make_system([generators], trainer=trainer, trainer_hosts=True)
    await system.spawn_rollout_workers(worker_config(), num_workers=1, num_threads=1)
    assert trainer.spawned == [
        {"per_host": {"procs": 1}, "name": "agentbox_procs_titanrl_1"}
    ]
    assert len(fakes["machines"]) == 4  # 2 generator hosts + 2 trainer hosts
    await system.stop_rollout_workers()


async def test_spawn_rejects_other_worker_configs() -> None:
    system = make_system([FakeHostMesh(hosts=1)])
    with pytest.raises(TypeError, match="AgentBoxVerifiersRolloutWorker"):
        await system.spawn_rollout_workers(object(), num_workers=1, num_threads=1)  # type: ignore[arg-type]


def test_open_file_limit_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    limits = {"soft": 1024, "hard": 4096}
    monkeypatch.setattr(
        actor_system_module.resource,
        "getrlimit",
        lambda _: (limits["soft"], limits["hard"]),
    )
    monkeypatch.setattr(
        actor_system_module.resource, "setrlimit", lambda _, v: calls.append(v)
    )
    assert actor_system_module._raise_open_file_limit() == 4096
    assert calls == [(4096, 4096)]
    limits["soft"] = 8192  # already high enough: left alone
    calls.clear()
    assert actor_system_module._raise_open_file_limit() == 8192 and not calls
