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


"""Tests for the Verifiers runtime application (AgentBox container pool containers).

The pool client is a stand-in; the Verifiers side is real
(``verifiers==0.5.0``, skipped when not installed).
"""

from __future__ import annotations

import asyncio
import os
import pickle
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("verifiers")
import verifiers.v1 as vf  # noqa: E402
from agentbox.applications.container_pool import (  # noqa: E402
    ContainerFileError,
    ContainerFileNotFoundError,
    ContainerSpec,
    PoolUnavailableError,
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
        self.files: dict[str, bytes] = {}
        self.reads: list[tuple[str, int | None]] = []
        self.output_limit = 1 << 20

    async def arun(
        self, argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        self.runs.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, b"out\xff", b"err")

    async def awrite_bytes(self, path: str, data: bytes) -> None:
        if self.write_error is not None:
            raise self.write_error
        self.writes.append((path, data))

    async def aread_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
        # As the service reads: at most max_bytes, and never a file cut at its
        # output limit.
        self.reads.append((path, max_bytes))
        if path not in self.files:
            raise ContainerFileNotFoundError(f"{path}: No such file or directory")
        limit = self.output_limit
        count = limit + 1 if max_bytes is None else min(max_bytes, limit + 1)
        data = self.files[path][:count]
        if len(data) > limit:
            raise ContainerFileError(
                f"{path} is larger than the service's output limit"
            )
        return data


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


async def test_reads_go_through_the_pool_file_api(client: FakeClient) -> None:
    """Verifiers' default read goes through run, whose output the pool cuts; a
    file read through the file API is whole or raises."""
    backend = make_backend()
    await backend.start()
    runtime = vf.Runtime(backend)
    client.ref.output_limit = 8
    client.ref.files = {"/app/reward.txt": b"1", "/logs/big": b"x" * 9}

    assert await runtime.read("reward.txt") == b"1"  # relative to the working directory
    assert await runtime.read("reward.txt", max_bytes=1) == b"1"
    # Runtime.read asks for one byte more to tell an exact fit from a longer file.
    assert client.ref.reads == [("/app/reward.txt", None), ("/app/reward.txt", 2)]
    with pytest.raises(vf.SandboxError, match="over the 4 byte limit"):
        await runtime.read("/logs/big", max_bytes=4)
    with pytest.raises(vf.SandboxError, match="output limit"):
        await runtime.read("/logs/big")
    with pytest.raises(vf.SandboxError, match="No such file"):
        await runtime.read("/logs/verifier/reward.json", max_bytes=4096)
    assert not client.ref.runs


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


async def test_interrupted_teardown_leaves_the_container_to_cleanup(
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


class StandInClient:
    """Stands in for ContainerPoolClient's creation and closing."""

    created: list[Any] = []
    failures = 0  # creations left to fail
    gate: asyncio.Event | None = None  # creations wait for it

    def __init__(self) -> None:
        self.closed = False

    @classmethod
    async def afrom_env(cls, *, wait: float) -> Any:
        await asyncio.sleep(0)  # let concurrent callers in
        if cls.gate is not None:
            await cls.gate.wait()
        if cls.failures:
            cls.failures -= 1
            raise PoolUnavailableError("no service yet")
        cls.created.append(cls())
        return cls.created[-1]

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def stand_in_client(monkeypatch: pytest.MonkeyPatch) -> type[StandInClient]:
    monkeypatch.setattr(StandInClient, "created", [])
    monkeypatch.setattr(rt, "ContainerPoolClient", StandInClient)
    return StandInClient


async def test_the_loops_client_is_cached_until_closed(
    stand_in_client: type[StandInClient],
) -> None:
    assert rt.cached_client() is None
    first = await rt.get_client()
    assert await rt.get_client() is first and rt.cached_client() is first
    await rt.aclose_client()
    assert first.closed and rt.cached_client() is None
    assert len(stand_in_client.created) == 1
    await rt.aclose_client()  # nothing left


async def test_concurrent_first_calls_share_one_client(
    stand_in_client: type[StandInClient],
) -> None:
    clients = await asyncio.gather(*(rt.get_client() for _ in range(32)))
    assert len(stand_in_client.created) == 1
    assert all(client is clients[0] for client in clients)
    await rt.aclose_client()


async def test_a_failed_creation_is_retried(
    stand_in_client: type[StandInClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stand_in_client, "failures", 1)
    with pytest.raises(PoolUnavailableError):
        await rt.get_client()
    assert rt.cached_client() is None
    client = await rt.get_client()
    assert stand_in_client.created == [client]
    await rt.aclose_client()


async def test_closing_cancels_a_creation_in_progress(
    stand_in_client: type[StandInClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stand_in_client, "gate", asyncio.Event())
    waiting = asyncio.ensure_future(rt.get_client())
    await asyncio.sleep(0.01)
    await rt.aclose_client()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert not stand_in_client.created and rt.cached_client() is None


def test_each_event_loop_gets_its_own_client(
    stand_in_client: type[StandInClient],
) -> None:
    async def evaluation() -> Any:
        client = await rt.get_client()
        assert rt.cached_client() is client
        return client

    # An evaluation per asyncio.run, without closing the client in between.
    first, second = asyncio.run(evaluation()), asyncio.run(evaluation())
    assert first is not second and stand_in_client.created == [first, second]
    assert rt.cached_client() is None  # no running loop


async def test_cleanup_releases_synchronously(client: FakeClient) -> None:
    backend = make_backend()
    await backend.start()
    backend.cleanup()
    assert client.released_sync == [client.ref]
    backend.cleanup()  # nothing left
    await backend.teardown()
    assert not client.released


# Verifiers' in-container relay runs on AgentBox containers and connects through
# the container's proxy (``_relay.py``). The tests below run it for real: a
# stand-in container runs commands locally, and a recording proxy is the only way
# to the upstream.

from agentbox.applications.verifiers_runtime import _relay  # noqa: E402
from verifiers.v1.configs.harness import HarnessConfig  # noqa: E402
from verifiers.v1.configs.interception import (  # noqa: E402
    CustomTunnelConfig,
    InterceptionServerConfig,
)
from verifiers.v1.harness import Harness  # noqa: E402
from verifiers.v1.interception import (  # noqa: E402
    InterceptionServer,
    relay as vf_relay,
)
from verifiers.v1.task import Task, TaskData  # noqa: E402

STOCK_RELAY = (Path(vf_relay.__file__).parent / "server.py").read_text()


def _scrubbed(env: dict[str, str]) -> dict[str, str]:
    """*env* without proxy variables (shells here may export them)."""
    return {k: v for k, v in env.items() if not k.lower().endswith("_proxy")}


class ConnectProxy:
    """A CONNECT-only proxy that records request lines and maps one trap
    address (unreachable directly) to a local port; refuses anything else."""

    def __init__(self, trap: tuple[str, int], target_port: int) -> None:
        self.trap, self.target_port = trap, target_port
        self.requests: list[str] = []
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self._listener.close()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = client.recv(4096)
            if not chunk:
                client.close()
                return
            head += chunk
        line = head.split(b"\r\n", 1)[0].decode()
        self.requests.append(line)
        method, target, _ = line.split(" ", 2)
        host, _, port = target.rpartition(":")
        if method != "CONNECT" or (host, int(port)) != self.trap:
            client.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            client.close()
            return
        upstream = socket.create_connection(("127.0.0.1", self.target_port))
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        threading.Thread(target=_pipe, args=(client, upstream), daemon=True).start()
        _pipe(upstream, client)


def _pipe(source: socket.socket, sink: socket.socket) -> None:
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass
    finally:
        for sock in (source, sink):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class LocalRef(FakeRef):
    """A container stand-in that really runs commands, locally, with the container's
    environment (*env*); Verifiers' uv step resolves to this interpreter."""

    def __init__(self, root: Path, env: dict[str, str]) -> None:
        super().__init__()
        self.workdir = str(root / "work")
        Path(self.workdir).mkdir(parents=True)
        self.env = env

    async def arun(
        self, argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        self.runs.append((argv, kwargs))
        if argv[:2] == ["sh", "-c"] and "uv sync --script" in argv[2]:
            # mv -f <tmp> <path> && <install uv> && uv sync ... && uv python find ...
            move = argv[2].split(" && ", 1)[0]
            argv = ["sh", "-c", f"{move} && echo {shlex.quote(sys.executable)}"]
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=kwargs.get("cwd") or self.workdir,
            env={**_scrubbed(dict(os.environ)), **self.env, **kwargs.get("env", {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(process.communicate(), 60)
        return subprocess.CompletedProcess(argv, process.returncode or 0, out, err)

    async def awrite_bytes(self, path: str, data: bytes) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)


class World:
    """The world of one end-to-end test: a stand-in container behind a recording
    proxy, and an interception server it reaches only through that proxy."""

    def __init__(self, tmp_path: Path, monkeypatch: Any) -> None:
        self.interception_port = _free_port()
        # The URL containers are told: nothing listens there (direct connections are
        # refused); the proxy maps it to the interception server.
        self.trap = ("127.0.0.2", _free_port())
        self.url = f"http://{self.trap[0]}:{self.trap[1]}"
        self.proxy = ConnectProxy(self.trap, self.interception_port)
        proxy = f"http://127.0.0.1:{self.proxy.port}"
        no_proxy = "localhost,127.0.0.1,::1"
        env = {"HTTP_PROXY": proxy, "http_proxy": proxy}
        env |= {"NO_PROXY": no_proxy, "no_proxy": no_proxy}
        self.client = FakeClient()
        self.client.ref = LocalRef(tmp_path, env)
        self.relay_root = tmp_path / "vf-relay"
        self.scripts = tmp_path / "vf-scripts"
        monkeypatch.setattr(vf_relay, "RELAY_ROOT", str(self.relay_root))
        monkeypatch.setattr(rt.AgentBoxBackend, "scripts_dir", str(self.scripts))
        for key in list(os.environ):  # the harness (this process) goes direct
            if key.lower().endswith("_proxy"):
                monkeypatch.delenv(key)

        async def get(wait: float = 0.0) -> FakeClient:
            return self.client

        monkeypatch.setattr(rt, "get_client", get)

    def relay_pids(self) -> list[int]:
        return [int(p.read_text()) for p in self.relay_root.glob("*/pid")]


class _ProbeHarness(Harness[HarnessConfig]):
    """Stands in for a harness program in the container: one chat completion against the
    endpoint Verifiers hands it (``launch_result`` replaces it, to fail;
    ``kill_relay`` first kills the rollout's relay, as an agent's pkill would)."""

    endpoints: list[str] = []
    launch_result: Any = None
    kill_relay: Any = None

    async def setup(self, runtime: Any) -> None:
        pass

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):  # type: ignore[no-untyped-def]
        import httpx
        from verifiers.v1.runtimes import ProgramResult

        type(self).endpoints.append(endpoint)
        if type(self).kill_relay is not None:
            type(self).kill_relay()
        if type(self).launch_result is not None:
            return type(self).launch_result
        async with httpx.AsyncClient(timeout=30, trust_env=False) as http:
            reply = await http.post(
                f"{endpoint}/chat/completions",
                headers={"Authorization": f"Bearer {secret}"},
                json={
                    "model": ctx.model,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        return ProgramResult(0 if reply.status_code == 200 else 1, reply.text, "")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _rollout(monkeypatch: Any, world: World) -> Any:
    """One real Verifiers rollout in *world*'s stand-in AgentBox container, whose
    harness calls a stub model through the relay, the container's proxy, and a real
    interception server on a custom tunnel."""
    import types

    from aiohttp import web

    async def chat(request: Any) -> Any:
        body = await request.json()
        return web.json_response({
            "id": "c1", "object": "chat.completion", "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })  # fmt: skip

    probe = types.ModuleType("agentbox_test_probe_harness")
    probe.ProbeHarness = _ProbeHarness  # type: ignore[attr-defined]
    probe.__all__ = ["ProbeHarness"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, probe.__name__, probe)
    monkeypatch.setenv("AGENTBOX_TEST_KEY", "k")
    monkeypatch.setattr(_ProbeHarness, "endpoints", [])
    model_port = _free_port()
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    model = web.AppRunner(app)
    await model.setup()
    await web.TCPSite(model, "127.0.0.1", model_port).start()
    tunnel = CustomTunnelConfig(url=world.url, port=world.interception_port)
    server = InterceptionServer(
        InterceptionServerConfig(tunnel=tunnel), requires_tunnel=True
    )
    config = vf.AgentConfig(
        model="m",
        harness=HarnessConfig(id=probe.__name__),
        runtime=rt.AgentBoxRuntimeConfig(image="python:3.12-slim"),
        client=vf.EvalClientConfig(
            base_url=f"http://127.0.0.1:{model_port}/v1",
            api_key_var="AGENTBOX_TEST_KEY",
        ),
    )
    try:
        async with server:
            return await vf.Agent(config, interception=server).run(
                Task(TaskData(prompt="hi", image="python:3.12-slim"))
            )
    finally:
        await model.cleanup()
        world.proxy.close()


async def test_a_rollout_reaches_the_server_through_the_relay_and_the_proxy(
    tmp_path: Any, monkeypatch: Any
) -> None:
    world = World(tmp_path, monkeypatch)
    trace = await _rollout(monkeypatch, world)
    assert not trace.errors and trace.num_turns == 1
    (endpoint,) = _ProbeHarness.endpoints
    assert endpoint.startswith("http://127.0.0.1:")  # the relay in the container
    assert endpoint != f"{world.url}/v1"
    tunnel = f"CONNECT {world.url.removeprefix('http://')} HTTP/1."  # 1.0 before 3.12
    assert any(line.startswith(tunnel) for line in world.proxy.requests)
    # The relay started detached, from the patched program.
    started = [argv for argv, _ in world.client.ref.runs if argv[2:3] == [rt._DETACH]]
    (relay_argv,) = started
    (script,) = [arg for arg in relay_argv if arg.endswith(".py")]
    assert _relay.MARKER in Path(script).read_text()
    assert world.client.released == [world.client.ref]


async def test_a_failed_harness_is_recorded_as_such(
    tmp_path: Any, monkeypatch: Any
) -> None:
    from verifiers.v1.runtimes import ProgramResult

    world = World(tmp_path, monkeypatch)
    monkeypatch.setattr(_ProbeHarness, "launch_result", ProgramResult(1, "", "boom"))
    trace = await _rollout(monkeypatch, world)
    assert [error.type for error in trace.errors] == ["HarnessError"]


async def test_a_harness_that_killed_its_relay_is_recorded_as_a_harness_failure(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """An agent's ``pkill -f python`` kills the relay with the harness; the
    trace keeps the HarnessError (stock Verifiers: "the relay exited")."""
    from verifiers.v1.runtimes import ProgramResult

    world = World(tmp_path, monkeypatch)

    def kill_relay() -> None:
        for pid in world.relay_pids():
            os.kill(pid, signal.SIGKILL)
            for _ in range(100):  # until it is gone (reaped by its session)
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)

    monkeypatch.setattr(_ProbeHarness, "kill_relay", staticmethod(kill_relay))
    monkeypatch.setattr(_ProbeHarness, "launch_result", ProgramResult(1, "", "boom"))
    trace = await _rollout(monkeypatch, world)
    assert [error.type for error in trace.errors] == ["HarnessError"]


def _relay_program(
    tmp_path: Path, source: str, env: dict[str, str], upstream: str
) -> tuple[subprocess.Popen[bytes], int, Path]:
    """Start the relay program *source* locally; return it, its port, its log."""
    script, config = tmp_path / "relay.py", tmp_path / "config.json"
    script.write_text(source)
    config.write_text(vf_relay.route_config(upstream, {"container": "real"}).decode())
    ready, log = tmp_path / "port", tmp_path / "relay.log"
    process = subprocess.Popen(
        [sys.executable, str(script), "--config", str(config), "--port", "0"]
        + ["--ready", str(ready), "--failures", str(tmp_path / "failures")],
        env={**_scrubbed(dict(os.environ)), **env},
        stdout=log.open("wb"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(200):
        if ready.exists() and ready.read_text().strip():
            return process, int(ready.read_text()), log
        time.sleep(0.05)
    process.kill()
    raise AssertionError(f"the relay did not start: {log.read_text()}")


def _call(port: int, timeout: float) -> int | str:
    import urllib.request

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=b"{}",
        headers={
            "Authorization": "Bearer container",
            "Content-Type": "application/json",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        return int(opener.open(request, timeout=timeout).status)
    except Exception as error:  # noqa: BLE001
        return repr(error)


class _Upstream:
    """A stub interception server recording what reached it."""

    def __init__(self) -> None:
        import http.server

        seen = self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.headers["Authorization"], self.headers["Host"]))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: Any) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def _proxy_env(port: int, no_proxy: str = "localhost,127.0.0.1,::1") -> dict[str, str]:
    url = f"http://127.0.0.1:{port}"
    return {"HTTP_PROXY": url, "http_proxy": url, "NO_PROXY": no_proxy}


def test_the_patched_relay_tunnels_through_the_proxy_and_the_stock_one_does_not(
    tmp_path: Any,
) -> None:
    upstream = _Upstream()
    trap = ("127.0.0.2", _free_port())
    for name, source in [
        ("stock", STOCK_RELAY),
        ("patched", _relay.patched_source(STOCK_RELAY)),
    ]:
        proxy = ConnectProxy(trap, upstream.port)
        work = tmp_path / name
        work.mkdir()
        process, port, _ = _relay_program(
            work, source, _proxy_env(proxy.port), f"http://{trap[0]}:{trap[1]}"
        )
        try:
            status = _call(port, timeout=3 if name == "stock" else 30)
        finally:
            process.kill()
            process.wait()
            proxy.close()
        if name == "stock":
            assert proxy.requests == [] and upstream.seen == []
        else:
            assert status == 200
            (line,) = proxy.requests  # HTTP/1.0 before Python 3.12
            assert line.startswith(f"CONNECT {trap[0]}:{trap[1]} HTTP/1.")
            # The relay swapped the container's token, and Host names the upstream.
            assert upstream.seen == [("Bearer real", f"{trap[0]}:{trap[1]}")]
    upstream.server.shutdown()


def test_the_patched_relay_connects_directly_without_a_proxy_for_the_upstream(
    tmp_path: Any,
) -> None:
    upstream = _Upstream()
    proxy = ConnectProxy(("127.0.0.2", 1), upstream.port)
    url = f"http://127.0.0.1:{upstream.port}"
    for name, env in [("no_proxy", _proxy_env(proxy.port)), ("unset", {})]:
        work = tmp_path / name
        work.mkdir()
        process, port, _ = _relay_program(
            work, _relay.patched_source(STOCK_RELAY), env, url
        )
        try:
            assert _call(port, timeout=30) == 200, name
        finally:
            process.kill()
            process.wait()
    assert proxy.requests == [] and len(upstream.seen) == 2
    proxy.close()
    upstream.server.shutdown()


def test_the_patched_relay_does_not_bypass_a_dead_proxy(tmp_path: Any) -> None:
    upstream = _Upstream()  # reachable directly, but the proxy applies to it
    closed = _free_port()  # nothing listens: the proxy is down
    process, port, log = _relay_program(
        tmp_path,
        _relay.patched_source(STOCK_RELAY),
        _proxy_env(closed, no_proxy="localhost"),
        f"http://127.0.0.1:{upstream.port}",
    )
    try:
        assert _call(port, timeout=3) != 200  # the relay keeps retrying
        for _ in range(100):
            if "unreachable" in log.read_text():
                break
            time.sleep(0.05)
        assert "unreachable" in log.read_text() and upstream.seen == []
    finally:
        process.kill()
        process.wait()
        upstream.server.shutdown()


async def test_the_relay_is_blamed_only_when_it_gave_up_on_a_request() -> None:
    from types import SimpleNamespace

    from verifiers.v1.errors import RelayError
    from verifiers.v1.runtimes import ProgramResult

    make_backend()  # installs the patch

    async def failure(stdout: str) -> Any:
        async def run(argv: list[str], env: dict[str, str]) -> ProgramResult:
            return ProgramResult(0, stdout, "")

        relay = SimpleNamespace(
            upstream="http://u", failures_path="f", pid_path="p",
            runtime=SimpleNamespace(run=run),
        )  # fmt: skip
        return await vf_relay.Relay.failure(relay)  # type: ignore[arg-type]

    assert await failure("the relay exited\n") is None  # died with the harness
    assert await failure("ok\nthe relay exited\n") is None
    gave_up = await failure("upstream unreachable (refused)\nthe relay exited\n")
    assert isinstance(gave_up, RelayError) and "upstream unreachable" in str(gave_up)
    assert isinstance(await failure("upstream unreachable (refused)\n"), RelayError)
    assert await failure("ok\n") is None


def test_install_is_idempotent_and_patches_the_relay_program() -> None:
    make_backend()
    make_backend()
    assert vf_relay.RELAY_SOURCE.count(_relay.MARKER) == 1
    assert vf_relay.RELAY_SOURCE == _relay.patched_source(STOCK_RELAY)
    assert vf_relay.Relay.failure.agentbox_keeps_harness_error  # type: ignore[attr-defined]
    compile(vf_relay.RELAY_SOURCE, "server.py", "exec")
    # The PEP 723 header (the relay's dependencies) is untouched.
    assert vf_relay.RELAY_SOURCE.startswith(STOCK_RELAY.split("\n\n", 1)[0])


def test_install_refuses_a_relay_program_it_does_not_know(monkeypatch: Any) -> None:
    monkeypatch.setattr(vf_relay, "RELAY_SOURCE", "print('a newer relay')\n")
    with pytest.raises(RuntimeError, match="relay patch"):
        make_backend()


def test_what_the_patch_relies_on_in_verifiers() -> None:
    """Fails when a Verifiers upgrade moves what the patch hooks into."""
    import ast
    import inspect

    # Each edit replaces one exact piece of the stock relay program.
    for stock, _ in _relay._EDITS:
        assert STOCK_RELAY.count(stock) == 1, stock[:60]
    # Each launch reads the module global, which install() swaps.
    package = Path(vf_relay.__file__).parents[2]
    users = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "RELAY_SOURCE" in path.read_text()
    )
    assert users == ["interception/relay/__init__.py"]
    start = inspect.getsource(vf_relay.Relay._start)
    names = {
        n.id for n in ast.walk(ast.parse(start.strip())) if isinstance(n, ast.Name)
    }
    assert "RELAY_SOURCE" in names
    # The harness-error rule keys on this exact reason.
    stock_failure = inspect.getsource(vf_relay.Relay.failure.__wrapped__)
    assert 'echo "the relay exited"' in stock_failure
    assert inspect.iscoroutinefunction(vf_relay.Relay.failure)


def test_backend_takes_no_memory_snapshots() -> None:
    # The direct route assumes it: with snapshots, rollouts would read relay state
    # and start tool relays.
    assert not rt.AgentBoxBackend.SUPPORTS_MEMORY_SNAPSHOTS


async def test_background_processes_start_detached(client: FakeClient) -> None:
    backend = make_backend()
    await backend.start()
    runtime = backend.bind()
    await backend.run_background(runtime, ["python3", "relay.py"], {"A": "1"}, "r.log")
    argv, kwargs = client.ref.runs[-1]
    assert argv[:2] == ["sh", "-c"] and argv[3:] == [
        "sh",
        "r.log",
        "python3",
        "relay.py",
    ]
    assert kwargs["env"]["A"] == "1" and kwargs["cwd"] == "/app"


def test_the_detached_job_holds_none_of_the_starters_pipes(tmp_path: Any) -> None:
    """The pool waits for a command's output pipes to close: a job that kept them
    would hang the start until its timeout."""
    import os
    import signal
    import time

    log, pidfile = tmp_path / "job.log", tmp_path / "job.pid"
    job = f"echo $$ > {pidfile}; exec sleep 60"
    started = time.monotonic()
    done = subprocess.run(
        ["sh", "-c", rt._DETACH, "sh", str(log), "sh", "-c", job],
        capture_output=True,
        start_new_session=True,
        timeout=10,
    )
    assert done.returncode == 0 and time.monotonic() - started < 5
    for _ in range(50):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.1)
    pid = int(pidfile.read_text())
    try:
        os.kill(pid, 0)  # still running after the starter returned
    finally:
        os.kill(pid, signal.SIGKILL)
    bad = subprocess.run(
        ["sh", "-c", rt._DETACH, "sh", str(tmp_path / "missing" / "x.log"), "true"],
        capture_output=True,
    )
    assert bad.returncode != 0  # an unwritable log fails the start
