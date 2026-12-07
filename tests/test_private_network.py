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

"""Tests for the private network application.

The proxy, the service, and the fd hand-off run for real on loopback. The
namespace helper skips ``setns`` for namespaces that are already its own, so
attaching to this test process's PID exercises the whole helper path.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest
from agentbox import ApptainerOptions
from agentbox.applications.private_network import (
    netshim_service as svc,
    PrivateNetwork,
    proxy_env,
)
from agentbox.applications.private_network._network import SERVICE_SOURCE

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="private networks are Linux-only"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Loop:
    """An asyncio loop in a background thread."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro, timeout: float = 30.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def server(self, handler) -> int:
        server = self.run(asyncio.start_server(handler, "127.0.0.1", 0))
        return server.sockets[0].getsockname()[1]

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


async def _echo(reader, writer) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.close()


@pytest.fixture
def loop():
    lp = _Loop()
    yield lp
    lp.close()


@pytest.fixture
def echo_port(loop) -> int:
    return loop.server(_echo)


@pytest.fixture
def proxy(loop):
    p = svc.ForwardProxy()
    p.port = loop.server(p.handle)
    return p


def _tunnel(port: int, host: str, target_port: int) -> socket.socket:
    """Open a CONNECT tunnel through the proxy on *port*."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall(f"CONNECT {host}:{target_port} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = sock.recv(4096)
        assert chunk, f"proxy closed early: {head!r}"
        head += chunk
    assert head.startswith(b"HTTP/1.1 200"), head
    return sock


def _roundtrip(sock: socket.socket, payload: bytes) -> bytes:
    sock.sendall(payload)
    sock.shutdown(socket.SHUT_WR)
    out = bytearray()
    while chunk := sock.recv(1 << 16):
        out += chunk
    sock.close()
    return bytes(out)


def _status(port: int, request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(request)
        return sock.recv(4096).split(b"\r\n", 1)[0]


class TestForwardProxy:
    def test_connect_tunnel_relays_large_payload(self, proxy, echo_port) -> None:
        payload = os.urandom(4 * 1024 * 1024)
        assert _roundtrip(_tunnel(proxy.port, "127.0.0.1", echo_port), payload) == (
            payload
        )

    def test_plain_http_is_rewritten_to_origin_form(self, proxy, loop) -> None:
        seen: list[bytes] = []

        async def origin(reader, writer):
            seen.append(await reader.readuntil(b"\r\n\r\n"))
            writer.write(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()

        origin_port = loop.server(origin)
        status = _status(
            proxy.port,
            f"GET http://127.0.0.1:{origin_port}/a?b=1 HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\nProxy-Connection: keep-alive\r\n\r\n".encode(),
        )
        assert status == b"HTTP/1.1 204 No Content"
        head = seen[0].decode()
        assert head.startswith("GET /a?b=1 HTTP/1.1\r\n")
        assert "Proxy-Connection" not in head
        assert "Connection: close" in head

    def test_policy_sees_resolved_addresses_and_can_deny(self, proxy) -> None:
        calls = []

        def deny(host, port, addresses):
            calls.append((host, port, list(addresses)))
            return False

        proxy.policy = deny
        assert (
            _status(proxy.port, b"CONNECT localhost:443 HTTP/1.1\r\n\r\n")
            == b"HTTP/1.1 403 Forbidden"
        )
        host, port, addresses = calls[0]
        assert (host, port) == ("localhost", 443)
        assert addresses

    def test_unreachable_destination_is_bad_gateway(self, proxy) -> None:
        request = f"CONNECT 127.0.0.1:{_free_port()} HTTP/1.1\r\n\r\n".encode()
        assert _status(proxy.port, request) == b"HTTP/1.1 502 Bad Gateway"

    @pytest.mark.parametrize(
        "request_bytes",
        [
            b"garbage\r\n\r\n",
            b"CONNECT nohostport HTTP/1.1\r\n\r\n",
            b"GET https://example.com/ HTTP/1.1\r\n\r\n",
            b"GET /relative HTTP/1.1\r\n\r\n",
        ],
    )
    def test_malformed_requests_are_rejected(self, proxy, request_bytes) -> None:
        assert _status(proxy.port, request_bytes) == b"HTTP/1.1 400 Bad Request"


class TestService:
    def test_attach_serves_proxy_on_handed_off_listener(self, loop, echo_port):
        service = svc.Service(port=_free_port())
        assert loop.run(service.command(f"open-pid box {os.getpid()}")) == "ok"
        payload = os.urandom(1024 * 1024)
        sock = _tunnel(service.port, "127.0.0.1", echo_port)
        assert _roundtrip(sock, payload) == payload
        assert loop.run(service.command("stats")).startswith("ok boxes=1")
        assert loop.run(service.command("close box")) == "ok"
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", service.port), timeout=2).close()

    def test_many_concurrent_connections_complete(self, loop, echo_port) -> None:
        service = svc.Service(port=_free_port())
        loop.run(service.attach("box", os.getpid()))
        payload = os.urandom(256 * 1024)
        results: list[bool] = []

        def one() -> None:
            sock = _tunnel(service.port, "127.0.0.1", echo_port)
            results.append(_roundtrip(sock, payload) == payload)

        threads = [threading.Thread(target=one) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        service.detach("box")
        assert results == [True] * 16

    def test_upstream_mode_pipes_to_existing_proxy(self, loop, proxy, echo_port):
        service = svc.Service(port=_free_port(), upstream=("127.0.0.1", proxy.port))
        loop.run(service.attach("box", os.getpid()))
        try:
            sock = _tunnel(service.port, "127.0.0.1", echo_port)
            assert _roundtrip(sock, b"hello") == b"hello"
        finally:
            service.detach("box")

    def test_command_errors_are_replies(self, loop) -> None:
        service = svc.Service(port=_free_port())
        assert loop.run(service.command("bogus")).startswith("error: unknown")
        reply = loop.run(service.command(f"open-pid box {2**22 + 12345}"))
        assert reply.startswith("error:")
        assert service.boxes == {}
        loop.run(service.attach("box", os.getpid()))
        try:
            assert "already attached" in loop.run(
                service.command(f"open-pid box {os.getpid()}")
            )
        finally:
            service.detach("box")

    def test_instance_pid_reads_instance_list(self) -> None:
        listing = (
            '{"instances": [{"instance": "a", "pid": 1}, {"instance": "b", "pid": 7}]}'
        )
        done = subprocess.CompletedProcess([], 0, listing, "")
        with patch.object(svc.subprocess, "run", return_value=done) as run:
            assert svc.instance_pid("b") == 7
        assert run.call_args.args[0] == ["apptainer", "instance", "list", "--json"]
        with (
            patch.object(svc.subprocess, "run", return_value=done),
            pytest.raises(RuntimeError, match="not running"),
        ):
            svc.instance_pid("c")


def test_service_process_end_to_end(tmp_path, echo_port) -> None:
    """Run the uploaded script as a process: serve, then call over its socket."""
    control = str(tmp_path / "control.sock")
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, SERVICE_SOURCE, "serve", control, "--port", str(port)]
    )
    try:
        deadline = time.monotonic() + 10
        while not os.path.exists(control):
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.05)
        assert svc.call(control, ["open-pid", "box", str(os.getpid())]) == "ok"
        sock = _tunnel(port, "127.0.0.1", echo_port)
        assert _roundtrip(sock, b"ping") == b"ping"
        assert svc.call(control, ["close", "box"]) == "ok"
        assert oct(os.stat(control).st_mode & 0o777) == "0o600"
    finally:
        proc.terminate()
        proc.wait(10)


class _LocalMachine:
    """Stand-in for a Machine that runs everything on this host."""

    def run(self, cmd, check=False, **kwargs):
        return subprocess.run(cmd, capture_output=True, text=True, check=check)

    async def arun(self, cmd, **kwargs):
        return await asyncio.to_thread(self.run, cmd)

    def upload(self, local_path: str, remote_path: str) -> None:
        shutil.copy(local_path, remote_path)

    def spawn(self, cmd):
        return subprocess.Popen(cmd)


class _FakeContainer:
    instance_name = "agentbox-ctr-test"


class TestPrivateNetwork:
    def test_proxy_env(self) -> None:
        env = proxy_env(4000, "svc, localhost")
        assert env["HTTPS_PROXY"] == env["http_proxy"] == "http://127.0.0.1:4000"
        assert env["no_proxy"] == env["NO_PROXY"] == "svc,localhost,127.0.0.1,0.0.0.0"

    def test_container_options_require_own_user_namespace(self) -> None:
        net = PrivateNetwork(_LocalMachine())
        opts = net.container_options(ApptainerOptions(fakeroot=True))
        assert opts.network == "none" and opts.fakeroot
        assert net.container_options().network == "none"
        with pytest.raises(ValueError, match="own user namespace"):
            net.container_options(ApptainerOptions())
        with pytest.raises(ValueError, match="already set network"):
            net.container_options(ApptainerOptions(fakeroot=True, network="bridge"))

    def test_container_env_caller_values_win(self) -> None:
        net = PrivateNetwork(_LocalMachine(), port=4000)
        env = net.container_env({"HTTPS_PROXY": "http://mine:1", "no_proxy": "svc"})
        assert env["HTTPS_PROXY"] == "http://mine:1"
        assert env["https_proxy"] == "http://127.0.0.1:4000"
        assert env["no_proxy"] == "svc,localhost,127.0.0.1,0.0.0.0"

    def test_lifecycle_runs_service_on_the_machine(self) -> None:
        net = PrivateNetwork(_LocalMachine(), port=_free_port())
        with net:
            directory = net._dir
            assert directory and os.path.exists(os.path.join(directory, "control.sock"))
            assert net.stats().startswith("ok boxes=0")
            # No apptainer here: attach reports the service's error.
            with pytest.raises(RuntimeError, match="attach failed"):
                net.attach(_FakeContainer())
            net.detach(_FakeContainer())
        assert not os.path.exists(directory)

    async def test_async_attach_reports_errors(self) -> None:
        async with PrivateNetwork(_LocalMachine(), port=_free_port()) as net:
            with pytest.raises(RuntimeError, match="attach failed"):
                await net.aattach(_FakeContainer())
            await net.adetach(_FakeContainer())
