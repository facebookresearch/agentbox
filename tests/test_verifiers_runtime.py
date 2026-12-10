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
(``verifiers==0.5.0``, skipped when not installed).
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


from agentbox.applications.verifiers_runtime import _relay  # noqa: E402
# Rollouts on AgentBox boxes skip Verifiers' in-box relay (``_relay.py``).

from verifiers.v1.configs.harness import HarnessConfig  # noqa: E402
from verifiers.v1.configs.interception import (  # noqa: E402
    CustomTunnelConfig,
    InterceptionServerConfig,
)
from verifiers.v1.harness import Harness  # noqa: E402
from verifiers.v1.interception import InterceptionServer  # noqa: E402
from verifiers.v1.task import Task, TaskData  # noqa: E402


class _ProbeHarness(Harness[HarnessConfig]):
    """Stands in for a harness program in the box: one chat completion against the
    endpoint Verifiers hands it (``launch_result`` replaces it, to fail)."""

    endpoints: list[str] = []
    launch_result: Any = None

    async def setup(self, runtime: Any) -> None:
        pass

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):  # type: ignore[no-untyped-def]
        import httpx
        from verifiers.v1.runtimes import ProgramResult

        type(self).endpoints.append(endpoint)
        if type(self).launch_result is not None:
            return type(self).launch_result
        async with httpx.AsyncClient(timeout=30) as http:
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
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _rollout(monkeypatch: Any, client: FakeClient) -> tuple[Any, str]:
    """One real Verifiers rollout on an AgentBox box (stand-in pool) whose harness
    calls a stub model through a real interception server on a custom tunnel."""
    import sys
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
    model_port, interception_port = _free_port(), _free_port()
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    model = web.AppRunner(app)
    await model.setup()
    await web.TCPSite(model, "127.0.0.1", model_port).start()
    url = f"http://127.0.0.1:{interception_port}"
    tunnel = CustomTunnelConfig(url=url, port=interception_port)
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
            trace = await vf.Agent(config, interception=server).run(
                Task(TaskData(prompt="hi", image="python:3.12-slim"))
            )
    finally:
        await model.cleanup()
    return trace, url


async def test_a_rollout_calls_the_interception_server_without_a_relay(
    client: FakeClient, monkeypatch: Any
) -> None:
    monkeypatch.setattr(_ProbeHarness, "endpoints", [])
    trace, url = await _rollout(monkeypatch, client)
    assert _ProbeHarness.endpoints == [f"{url}/v1"]  # not a relay on the box
    assert not trace.errors and trace.num_turns == 1
    assert not any("vf-relay" in " ".join(argv) for argv, _ in client.ref.runs)
    assert client.released == [client.ref]


async def test_a_failed_harness_is_recorded_as_such(
    client: FakeClient, monkeypatch: Any
) -> None:
    from verifiers.v1.runtimes import ProgramResult

    monkeypatch.setattr(_ProbeHarness, "launch_result", ProgramResult(1, "", "boom"))
    trace, _ = await _rollout(monkeypatch, client)
    assert [error.type for error in trace.errors] == ["HarnessError"]


def test_the_stand_in_covers_what_rollouts_use_of_their_relay() -> None:
    """Fails when a Verifiers upgrade changes how rollouts use their relay."""
    import ast
    import inspect
    from pathlib import Path

    from verifiers.v1 import rollout

    source = Path(inspect.getfile(rollout)).read_text()
    used, awaited, calls = set(), set(), []
    for node in ast.walk(ast.parse(source)):
        relay_attribute = (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "_relay"
        )
        if relay_attribute:
            used.add(node.attr)  # type: ignore[union-attr]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "Relay":
                calls.append({keyword.arg for keyword in node.keywords})
        if isinstance(node, (ast.Await, ast.Call)):
            inner = node.value if isinstance(node, ast.Await) else node
            func = getattr(inner, "func", None)
            if isinstance(func, ast.Attribute) and isinstance(
                func.value, ast.Attribute
            ):
                if func.value.attr == "_relay":
                    awaited.add(func.attr)
    provided = set(dir(_relay._DirectRoute(None)))
    assert used <= provided, used - provided
    for name in awaited | {"stop"}:  # stop is an async exit-stack callback
        assert inspect.iscoroutinefunction(getattr(_relay._DirectRoute, name)), name
    assert calls and all(keywords <= {"running", "direct"} for keywords in calls)
    # Rollouts are the only place that builds a relay, through the module global.
    package = Path(inspect.getfile(rollout)).parent
    builders = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "Relay(" in path.read_text() and "interception/relay" not in path.as_posix()
    ]
    assert builders == ["rollout.py"]


def test_the_relay_is_replaced_only_for_agentbox_runtimes(monkeypatch: Any) -> None:
    from types import SimpleNamespace

    from verifiers.v1 import rollout

    calls: list[tuple[Any, ...]] = []

    def original(*args: Any, **kwargs: Any) -> str:  # stands in for Relay
        calls.append(args)
        return "relay"

    monkeypatch.setattr(rollout, "Relay", original)
    _relay.install()
    _relay.install()  # idempotent: one wrapper
    assert rollout.Relay.__wrapped__ is original
    box = SimpleNamespace(backend=make_backend(), host_url=lambda url: url)
    other = SimpleNamespace(backend=object())
    assert isinstance(rollout.Relay(box, "t"), _relay._DirectRoute)
    assert rollout.Relay(other, "t") == "relay"
    # Tool server and restored relays need memory snapshots: never on AgentBox.
    assert rollout.Relay(box, "t", direct=True) == "relay"
    assert rollout.Relay(box, "t", running={"pid": 1}) == "relay"
    # Boxes with direct connectivity run the relay itself.
    for network in ("pasta", "pasta+proxy", "host"):
        backend = make_backend()
        backend._ref = SimpleNamespace(info={"network": network})  # type: ignore[assignment]
        direct = SimpleNamespace(backend=backend, host_url=lambda url: url)
        assert rollout.Relay(direct, "t") == "relay"
    assert len(calls) == 6


async def test_the_direct_route_hands_out_the_upstream_url() -> None:
    from verifiers.v1.errors import RelayError, TunnelError

    route = _relay._DirectRoute(type("R", (), {"host_url": lambda self, url: url})())
    assert await route.connect("http://h:1", {"s": "s"}) == "http://h:1"
    await route.reroute("http://h:1")  # the same URL: nothing to follow
    with pytest.raises(TunnelError):
        await route.reroute("http://other:2")
    with pytest.raises(RelayError):
        _ = route.state
    assert await route.failure() is None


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
