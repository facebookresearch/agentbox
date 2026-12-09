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


"""Tests for the Verifiers runtime application (AgentBox container pool boxes).

The pool client is a stand-in; the Verifiers side is real
(``verifiers==0.4.1``, skipped when not installed).
"""

from __future__ import annotations

import asyncio
import pickle
import subprocess
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("verifiers")
import verifiers.v1 as vf  # noqa: E402
from agentbox.applications.container_pool import (  # noqa: E402
    ContainerFileError,
    ContainerSpec,
)
from agentbox.applications.verifiers_runtime import _backend as rt  # noqa: E402


class FakeRef:
    def __init__(self) -> None:
        self.hostname = "host-a"
        self.workdir = "/app"
        self.info = {"image_path": "/sifs/aarch64/x.sif"}
        self.runs: list[tuple[list[str], dict[str, Any]]] = []
        self.writes: list[tuple[str, bytes]] = []
        self.write_error: Exception | None = None

    async def arun(
        self, argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        self.runs.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, b"out\xff", b"err")

    async def awrite_bytes(self, path: str, data: bytes) -> None:
        if self.write_error is not None:
            raise self.write_error
        self.writes.append((path, data))


class FakeClient:
    def __init__(self) -> None:
        self.ref = FakeRef()
        self.acquired: list[tuple[ContainerSpec, float | None]] = []
        self.released: list[FakeRef] = []
        self.released_sync: list[FakeRef] = []

    async def aacquire_container(
        self, spec: ContainerSpec, *, wait_timeout: float | None
    ) -> FakeRef:
        self.acquired.append((spec, wait_timeout))
        return self.ref

    async def arelease_container(self, ref: FakeRef) -> None:
        self.released.append(ref)

    def release_container(self, ref: FakeRef) -> None:
        self.released_sync.append(ref)


class FakeRuntime:
    def process_env(self, env: dict[str, str]) -> dict[str, str]:
        return {"TASK_VAR": "1", **env}


@pytest.fixture
def client() -> Any:
    fake = FakeClient()

    async def get(wait: float = 0.0) -> FakeClient:
        return fake

    with patch.object(rt, "get_client", get):
        yield fake


def make_backend(**overrides: Any) -> rt.AgentBoxBackend:
    config = rt.AgentBoxRuntimeConfig(image="alexgshaw/fix-git:20251031", **overrides)
    return rt.AgentBoxBackend(config, name="trace-1")


def test_config_survives_agent_config_dump_and_pickle() -> None:
    config = rt.AgentBoxRuntimeConfig(acquire_timeout=60.0, run_timeout=30.0)
    agent = vf.AgentConfig(runtime=config)
    again = vf.AgentConfig.model_validate(agent.model_dump())
    assert isinstance(again.runtime, rt.AgentBoxRuntimeConfig)
    assert again.runtime.acquire_timeout == 60.0 and again.runtime.run_timeout == 30.0
    assert pickle.loads(pickle.dumps(agent)).runtime == agent.runtime
    minimal = vf.AgentConfig.model_validate(
        {"runtime": {"type": "custom", "import_path": config.import_path}}
    )
    assert isinstance(minimal.runtime, rt.AgentBoxRuntimeConfig)
    # The service's URL and token never live in the config (Verifiers copies it
    # into traces).
    assert not {"url", "token"} & set(config.model_dump())


async def test_start_run_write_teardown(client: FakeClient) -> None:
    backend = make_backend(cpu=2.0, memory=4.0, run_timeout=30.0, acquire_timeout=5.0)
    await backend.start()
    spec, timeout = client.acquired[0]
    assert (
        spec.image == "docker://alexgshaw/fix-git:20251031"
    )  # a bare Docker reference
    sif = rt.AgentBoxRuntimeConfig(image="/data/task.sif")
    assert rt.AgentBoxBackend(sif).spec().image == "/data/task.sif"
    assert (spec.cpus, spec.memory_gb, spec.workdir) == (2.0, 4.0, None)
    assert spec.start_timeout == 600.0
    assert timeout == 5.0
    assert backend.info.workdir == "/app"  # type: ignore[attr-defined]
    assert backend.info.hostname == "host-a"  # type: ignore[attr-defined]

    result = await backend.run(FakeRuntime(), ["ls"], {"X": "y"})  # type: ignore[arg-type]
    # Stray binary bytes are replaced, not fatal.
    assert (result.exit_code, result.stdout, result.stderr) == (0, "out\ufffd", "err")
    argv, kwargs = client.ref.runs[-1]
    assert argv == ["ls"] and kwargs["cwd"] == "/app" and kwargs["timeout"] == 30.0
    assert kwargs["text"] is False
    assert kwargs["env"] == {
        "TAR_OPTIONS": "--no-same-owner",
        "TASK_VAR": "1",
        "X": "y",
    }

    await backend.write(FakeRuntime(), "/a/b.txt", b"data")  # type: ignore[arg-type]
    assert client.ref.writes == [("/a/b.txt", b"data")]
    client.ref.write_error = ContainerFileError("writing /a failed: denied")
    with pytest.raises(RuntimeError, match="denied"):
        await backend.write(FakeRuntime(), "/a", b"x")  # type: ignore[arg-type]

    with pytest.raises(NotImplementedError):
        await backend.exec(FakeRuntime(), ["x"], {})  # type: ignore[arg-type]

    await backend.teardown()
    assert client.released == [client.ref]
    await backend.teardown()  # idempotent
    assert len(client.released) == 1


async def test_task_env_overrides_tar_options(client: FakeClient) -> None:
    backend = make_backend()
    await backend.start()
    await backend.run(FakeRuntime(), ["true"], {"TAR_OPTIONS": "-v"})  # type: ignore[arg-type]
    assert client.ref.runs[-1][1]["env"]["TAR_OPTIONS"] == "-v"


async def test_task_workdir_is_passed_to_the_service(client: FakeClient) -> None:
    await make_backend(workdir="/task").start()
    assert client.acquired[0][0].workdir == "/task"


async def test_missing_image_fails_before_leasing(client: FakeClient) -> None:
    backend = rt.AgentBoxBackend(rt.AgentBoxRuntimeConfig(), name="t")
    with pytest.raises(ValueError, match="image is empty"):
        await backend.start()
    assert not client.acquired


async def test_interrupted_teardown_leaves_the_box_to_cleanup(
    client: FakeClient,
) -> None:
    backend = make_backend()
    await backend.start()

    async def stuck(ref: FakeRef) -> None:
        await asyncio.sleep(3600)

    client.arelease_container = stuck  # type: ignore[method-assign]
    tearing_down = asyncio.ensure_future(backend.teardown())
    await asyncio.sleep(0)
    tearing_down.cancel()  # e.g. the event loop is going away
    with pytest.raises(asyncio.CancelledError):
        await tearing_down
    backend.cleanup()
    assert client.released_sync == [client.ref]


async def test_process_client_is_cached_until_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[Any] = []

    class Client:
        closed = False

        @classmethod
        async def afrom_env(cls, *, wait: float) -> Any:
            created.append(cls())
            return created[-1]

        async def aclose(self) -> None:
            self.closed = True

    monkeypatch.setattr(rt, "ContainerPoolClient", Client)
    await rt.aclose_client()
    assert rt.cached_client() is None
    first = await rt.get_client()
    assert await rt.get_client() is first and rt.cached_client() is first
    await rt.aclose_client()
    assert first.closed and rt.cached_client() is None and len(created) == 1


async def test_cleanup_releases_synchronously(client: FakeClient) -> None:
    backend = make_backend()
    await backend.start()
    backend.cleanup()
    assert client.released_sync == [client.ref]
    backend.cleanup()  # nothing left
    await backend.teardown()
    assert not client.released
