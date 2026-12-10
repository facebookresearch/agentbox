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

The proxy, the service and the fd hand-off run for real on loopback. The
namespace helper skips ``setns`` for namespaces that are already its own, so
attaching to a process on this host runs the whole helper except the namespace
join; ``ci/ci_private_network_smoketest.py`` covers that with real containers.
"""

from __future__ import annotations

import asyncio
import errno
import ipaddress
import os
import shutil
import socket
import struct
import subprocess
import sys
import time

import pytest
from agentbox import ApptainerOptions
from agentbox.applications.private_network import netshim_service as svc, PrivateNetwork

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="private networks are Linux-only"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _allow_all(host: str, port: int, addresses: object) -> bool:
    return True  # the tests' destinations are on loopback


async def _echo(reader, writer) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.close()


@pytest.fixture
async def serve():
    """Start loopback servers for a test: ``port = await serve(handler)``."""
    servers = []

    async def start(handler) -> int:
        servers.append(await asyncio.start_server(handler, "127.0.0.1", 0))
        return servers[-1].sockets[0].getsockname()[1]

    yield start
    for server in servers:
        server.close()


@pytest.fixture
async def echo_port(serve) -> int:
    return await serve(_echo)


async def _attached(proxy: svc.ForwardProxy) -> svc.Service:
    """A service on a free port with this process attached as ``box``."""
    for _ in range(5):
        service = svc.Service(port=_free_port(), proxy=proxy)
        try:
            await service.attach("box", pid=os.getpid())
            return service
        except RuntimeError as error:  # the port was taken meanwhile
            if "Address already in use" not in str(error):
                raise
    raise AssertionError("no free port")


@pytest.fixture
async def service():
    """A service with this process attached as ``box``, allowing loopback."""
    service = await _attached(svc.ForwardProxy(_allow_all))
    yield service
    for key in list(service.boxes):
        service.detach(key)
    await asyncio.sleep(0.05)  # let the box tasks close their sockets


async def _status(port: int, request: bytes) -> bytes:
    """Send *request* to the proxy; return its status line once it has closed
    the connection."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    writer.write_eof()
    try:
        return (await asyncio.wait_for(reader.read(), 10)).split(b"\r\n")[0]
    finally:
        writer.close()


async def _tunnel(port: int, target_port: int):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"CONNECT 127.0.0.1:{target_port} HTTP/1.1\r\n\r\n".encode())
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
    assert head.startswith(b"HTTP/1.1 200"), head
    return reader, writer


async def _echoed(port: int, echo_port: int, payload: bytes) -> bytes:
    reader, writer = await _tunnel(port, echo_port)
    writer.write(payload)
    writer.write_eof()
    try:
        return await asyncio.wait_for(reader.read(), 30)
    finally:
        writer.close()


async def _closed(reader: asyncio.StreamReader) -> bool:
    return await asyncio.wait_for(reader.read(), 5) == b""


def _reset(writer: asyncio.StreamWriter) -> None:
    """Close *writer*'s connection with a reset."""
    sock = writer.get_extra_info("socket")
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    writer.transport.abort()


async def _reset_seen(reader: asyncio.StreamReader) -> bool:
    try:
        await asyncio.wait_for(reader.read(), 5)
    except ConnectionResetError:
        return True
    return False


class TestProxy:
    async def test_tunnels_relay_concurrent_large_payloads(
        self, service, echo_port
    ) -> None:
        payloads = [os.urandom(1 << 20) for _ in range(16)]
        echoed = await asyncio.gather(
            *(_echoed(service.port, echo_port, p) for p in payloads)
        )
        assert echoed == payloads
        for _ in range(100):  # the connections' tasks end shortly after
            stats = await service.command("stats")
            if "active=0" in stats:
                break
            await asyncio.sleep(0.01)
        assert stats == "ok containers=1 active=0 connections=16"

    async def test_plain_http_is_rewritten_to_origin_form(self, service, serve) -> None:
        seen: list[bytes] = []

        async def origin(reader, writer):  # echoes the request body
            seen.append(await reader.readuntil(b"\r\n\r\n"))
            body = await reader.readexactly(4)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n" + body)
            writer.close()

        reader, writer = await asyncio.open_connection("127.0.0.1", service.port)
        writer.write(
            f"POST http://127.0.0.1:{await serve(origin)}/a?b=1 HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\nProxy-Connection: keep-alive\r\n"
            "Content-Length: 4\r\n\r\nbody".encode()
        )
        reply = await asyncio.wait_for(reader.read(), 10)
        writer.close()
        assert reply.startswith(b"HTTP/1.1 200 OK") and reply.endswith(b"\r\n\r\nbody")
        head = seen[0].decode()
        assert head.startswith("POST /a?b=1 HTTP/1.1\r\n")
        assert "Proxy-Connection" not in head
        assert "Connection: close" in head

    async def test_policy_checks_resolved_addresses(self, service) -> None:
        service.proxy = svc.ForwardProxy()  # the default policy
        request = b"CONNECT localhost:443 HTTP/1.1\r\n\r\n"  # resolves to loopback
        assert await _status(service.port, request) == b"HTTP/1.1 403 Forbidden"

    @pytest.mark.parametrize(
        ("addresses", "allowed"),
        [
            (["127.0.0.1"], False),
            (["::1"], False),
            (["::ffff:127.0.0.1"], False),
            (["0.0.0.0"], False),
            (["169.254.169.254"], False),
            (["fd00:ec2::254"], False),
            (["10.1.2.3", "127.0.0.1"], False),  # any refused address refuses
            (["10.1.2.3"], True),
            (["2a03:83e4::1"], True),
            (["169.254.170.2"], False),
            (["169.254.1.1"], True),  # some clusters' DNS answers for egress
        ],
    )
    def test_default_policy_refuses_the_workers_own_services(
        self, addresses, allowed
    ) -> None:
        assert svc.allow_destination("h", 443, addresses) is allowed

    async def test_unreachable_destination_is_bad_gateway(self, service) -> None:
        request = f"CONNECT 127.0.0.1:{_free_port()} HTTP/1.1\r\n\r\n".encode()
        assert await _status(service.port, request) == b"HTTP/1.1 502 Bad Gateway"

    @pytest.mark.parametrize(
        ("request_bytes", "status"),
        [
            (b"garbage\r\n\r\n", b"HTTP/1.1 400 Bad Request"),
            (b"CONNECT a..b:443 HTTP/1.1\r\n\r\n", b"HTTP/1.1 400 Bad Request"),
            (b"CONNECT h:99999 HTTP/1.1\r\n\r\n", b"HTTP/1.1 400 Bad Request"),
            (b"GET https://example.com/ HTTP/1.1\r\n\r\n", b"HTTP/1.1 400 Bad Request"),
            (b"GET http://h:abc/ HTTP/1.1\r\n\r\n", b"HTTP/1.1 400 Bad Request"),
            (b"GET http://h/ HTTP/1.1\r\n", b""),  # ends before the head does
        ],
    )
    async def test_malformed_requests_are_rejected(
        self, service, request_bytes, status
    ) -> None:
        assert await _status(service.port, request_bytes) == status

    async def test_a_client_reset_resets_the_destination(self, service, serve) -> None:
        seen = asyncio.get_running_loop().create_future()

        async def destination(reader, writer):
            seen.set_result(await _reset_seen(reader))
            writer.close()

        reader, writer = await _tunnel(service.port, await serve(destination))
        _reset(writer)
        assert await asyncio.wait_for(seen, 5)

    @pytest.mark.parametrize("plain_http", [False, True])
    async def test_a_destination_reset_resets_the_client(
        self, service, serve, plain_http
    ) -> None:
        async def egress(reader, writer):  # resets requests, as egress proxies do
            await reader.read(1)
            _reset(writer)

        port = await serve(egress)
        if plain_http:
            reader, writer = await asyncio.open_connection("127.0.0.1", service.port)
            writer.write(f"GET http://127.0.0.1:{port}/ HTTP/1.1\r\n\r\n".encode())
        else:
            reader, writer = await _tunnel(service.port, port)
            writer.write(b"\x16\x03\x01")  # a TLS handshake starts
        try:
            assert await _reset_seen(reader)
        finally:
            writer.close()


class TestService:
    async def test_detach_closes_the_listener_and_open_tunnels(
        self, service, serve
    ) -> None:
        upstream_closed = asyncio.Event()

        async def silent(reader, writer):
            await reader.read()
            upstream_closed.set()
            writer.close()

        reader, writer = await _tunnel(service.port, await serve(silent))
        assert await service.command("detach box") == "ok"
        assert await _closed(reader)
        await asyncio.wait_for(upstream_closed.wait(), 5)
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", service.port)
        writer.close()

    async def test_a_process_exit_detaches_it(self) -> None:
        service = svc.Service(port=_free_port())
        sleeper = await asyncio.create_subprocess_exec("sleep", "60")
        await service.attach("box", pid=sleeper.pid)
        sleeper.kill()
        await sleeper.wait()
        for _ in range(100):
            if not service.boxes:
                break
            await asyncio.sleep(0.05)
        assert service.boxes == {}
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", service.port)

    async def test_a_failed_accept_does_not_stop_the_box(
        self, monkeypatch, echo_port
    ) -> None:
        loop = asyncio.get_running_loop()
        real_accept, failures = loop.sock_accept, []

        async def flaky_accept(sock):
            if not failures:
                failures.append(1)
                raise OSError(errno.EMFILE, "Too many open files")
            return await real_accept(sock)

        monkeypatch.setattr(loop, "sock_accept", flaky_accept)
        service = await _attached(svc.ForwardProxy(_allow_all))
        try:
            assert await _echoed(service.port, echo_port, b"ping") == b"ping"
            assert failures == [1]
        finally:
            service.detach("box")

    async def test_command_errors_are_replies(
        self, service, tmp_path, monkeypatch
    ) -> None:
        # Instances are looked up with `apptainer instance list`; one that shares
        # the worker's network is refused.
        apptainer = tmp_path / "apptainer"
        listing = f'{{"instances": [{{"instance": "shared", "pid": {os.getpid()}}}]}}'
        apptainer.write_text(f"#!/bin/sh\necho '{listing}'\n")
        apptainer.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
        assert "already attached" in await service.command("attach box")
        assert "not running" in await service.command("attach missing")
        assert "shares the worker's network" in await service.command("attach shared")
        assert list(service.boxes) == ["box"]

    async def test_a_taken_port_is_reported(self) -> None:
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            service = svc.Service(port=taken.getsockname()[1])
            with pytest.raises(RuntimeError, match="listen on .* already in use"):
                await service.attach("box", pid=os.getpid())
        assert service.boxes == {}

    async def test_upstream_mode_pipes_to_another_proxy(self, serve, echo_port) -> None:
        upstream = await serve(svc.ForwardProxy(_allow_all).handle)
        service = await _attached(svc.ForwardProxy(upstream=("127.0.0.1", upstream)))
        try:
            assert await _echoed(service.port, echo_port, b"hello") == b"hello"
            service.proxy.upstream = ("127.0.0.1", _free_port())
            request = b"CONNECT example.com:443 HTTP/1.1\r\n\r\n"
            assert await _status(service.port, request) == b"HTTP/1.1 502 Bad Gateway"
        finally:
            service.detach("box")


def _dns_query(name: str, qtype: int = 1, ident: int = 7) -> bytes:
    labels = b"".join(bytes([len(p)]) + p.encode() for p in name.split("."))
    header = struct.pack("!HHHHHH", ident, 0x0100, 1, 0, 0, 0)
    return header + labels + b"\0" + struct.pack("!HH", qtype, 1)


def _dns_reply(response: bytes | None) -> tuple[int, int, list[str]]:
    """Return the id, result code and IPv4 answers of a response to one of
    :func:`_dns_query`'s queries."""
    assert response is not None
    ident, flags, _, count = struct.unpack("!HHHH", response[:8])
    assert flags & 0x8000  # a response
    answers = response[len(response) - 16 * count :]
    addresses = [
        socket.inet_ntoa(answers[i + 12 : i + 16]) for i in range(0, len(answers), 16)
    ]
    return ident, flags & 0xF, addresses


class TestFakeDns:
    async def test_names_get_addresses_that_map_back(self) -> None:
        dns = svc.FakeDns(check=False)
        ident, rcode, (address,) = _dns_reply(await dns.answer(_dns_query("Pypi.ORG")))
        assert (ident, rcode) == (7, 0)
        assert dns.owns(address) and dns.name(address) == "pypi.org"
        assert _dns_reply(await dns.answer(_dns_query("pypi.org")))[2] == [address]
        other = _dns_reply(await dns.answer(_dns_query("github.com")))[2]
        assert other != [address]
        assert dns.name("10.0.0.1") is None and not dns.owns("10.0.0.1")

    async def test_other_types_get_an_empty_answer(self) -> None:
        dns = svc.FakeDns(check=False)
        reply = _dns_reply(await dns.answer(_dns_query("pypi.org", qtype=28)))
        assert reply == (7, 0, [])

    async def test_checked_names_that_dont_resolve_are_nxdomain(
        self, monkeypatch
    ) -> None:
        def getaddrinfo(host, *args, **kwargs):
            if host == "missing.example":
                raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure")

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        dns = svc.FakeDns(check=True)
        assert _dns_reply(await dns.answer(_dns_query("missing.example")))[1] == 3
        assert _dns_reply(await dns.answer(_dns_query("flaky.example")))[1] == 2
        unchecked = svc.FakeDns(check=False)  # e.g. behind an upstream proxy
        assert _dns_reply(await unchecked.answer(_dns_query("missing.example")))[2]

    def test_the_oldest_names_lose_their_addresses_when_they_run_out(self) -> None:
        dns = svc.FakeDns(check=False, network=ipaddress.IPv4Network("10.9.0.0/29"))
        first = [dns.address(f"n{i}") for i in range(6)]  # 6 usable addresses
        assert len(set(first)) == 6
        assert dns.address("n7") == first[0]
        assert dns.name(first[0]) == "n7"
        assert dns.address("n1") == first[1]  # the others keep theirs

    @pytest.mark.parametrize(
        ("query", "rcode"),
        [
            (b"\0\1", None),  # too short
            (_dns_query("a.b")[:2] + b"\x81\x80" + _dns_query("a.b")[4:], None),
            (_dns_query("a.b")[:4] + b"\0\2" + _dns_query("a.b")[6:], 4),
            (_dns_query("a.b")[:12] + b"\xc0\x0c\0\1\0\1", 4),  # compressed name
            (_dns_query("a.b")[:-3], 4),  # truncated question
            (_dns_query("a.b")[:2] + b"\x28\0" + _dns_query("a.b")[4:], 4),  # update
        ],
    )
    async def test_malformed_queries(self, query, rcode) -> None:
        response = await svc.FakeDns(check=False).answer(query)
        if rcode is None:
            assert response is None
        else:
            assert response is not None and response[3] & 0xF == rcode


async def _redirected(service: svc.Service, monkeypatch, destination) -> socket.socket:
    """Hand *service* a connection as if redirected from *destination*;
    return the client's end."""
    with socket.create_server(("127.0.0.1", 0)) as listener:  # TCP, for resets
        client = socket.create_connection(listener.getsockname())
        server, _ = listener.accept()
    monkeypatch.setattr(svc, "original_destination", lambda sock: destination)
    client.setblocking(False)
    task = asyncio.get_running_loop().create_task(service._handle_redirected(server))
    _redirected.tasks.add(task)  # type: ignore[attr-defined]
    task.add_done_callback(_redirected.tasks.discard)  # type: ignore[attr-defined]
    return client


_redirected.tasks = set()  # type: ignore[attr-defined]


async def _exchange(client: socket.socket, payload: bytes) -> bytes:
    """Send *payload* and end the stream; return what comes back until EOF."""
    loop = asyncio.get_running_loop()
    with client:
        await loop.sock_sendall(client, payload)
        client.shutdown(socket.SHUT_WR)
        received = b""
        while data := await asyncio.wait_for(loop.sock_recv(client, 65536), 10):
            received += data
        return received


class TestRedirected:
    async def test_a_name_address_reaches_the_name(
        self, monkeypatch, echo_port
    ) -> None:
        service = svc.Service(proxy=svc.ForwardProxy(_allow_all))
        address = service.dns.address("localhost")
        client = await _redirected(service, monkeypatch, (address, echo_port))
        assert await _exchange(client, b"ping") == b"ping"

    async def test_other_addresses_are_reached_directly(
        self, monkeypatch, echo_port
    ) -> None:
        service = svc.Service(proxy=svc.ForwardProxy(_allow_all))
        client = await _redirected(service, monkeypatch, ("127.0.0.1", echo_port))
        assert await _exchange(client, b"ping") == b"ping"

    @pytest.mark.parametrize("case", ["unknown address", "policy", "bad port"])
    async def test_failures_reset_the_client(self, monkeypatch, case) -> None:
        service = svc.Service()  # the default policy refuses loopback
        destination = {
            "unknown address": ("198.18.0.99", 443),
            "policy": (service.dns.address("localhost"), 443),
            "bad port": ("192.0.2.1", 0),
        }[case]
        client = await _redirected(service, monkeypatch, destination)
        with pytest.raises(ConnectionResetError):
            await _exchange(client, b"ping")

    async def test_upstream_mode_tunnels_through_the_proxy(
        self, monkeypatch, serve, echo_port
    ) -> None:
        upstream = await serve(svc.ForwardProxy(_allow_all).handle)
        proxy = svc.ForwardProxy(upstream=("127.0.0.1", upstream))
        service = svc.Service(proxy=proxy)
        assert not service.dns.check  # the upstream proxy resolves names
        address = service.dns.address("localhost")
        client = await _redirected(service, monkeypatch, (address, echo_port))
        assert await _exchange(client, b"ping") == b"ping"
        # An upstream proxy that refuses (its default policy refuses loopback).
        proxy.upstream = ("127.0.0.1", await serve(svc.ForwardProxy().handle))
        client = await _redirected(service, monkeypatch, (address, echo_port))
        with pytest.raises(ConnectionResetError):
            await _exchange(client, b"ping")


# Runs in the namespace: resolve a name through some DNS server, connect to its
# address, and check that other UDP is refused.
_NAMESPACE_CLIENT = r"""
import socket, struct, sys
port = int(sys.argv[1])
query = struct.pack("!HHHHHH", 9, 0x0100, 1, 0, 0, 0) + b"\x09localhost\0\0\1\0\1"
dns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
dns.settimeout(5)
dns.sendto(query, ("192.0.2.53", 53))
address = socket.inet_ntoa(dns.recv(512)[-4:])
with socket.create_connection((address, port), timeout=5) as conn:
    conn.sendall(b"through")
    conn.shutdown(socket.SHUT_WR)
    print(address, conn.recv(100).decode())
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
udp.settimeout(5)
udp.connect(("192.0.2.1", 9))
try:
    udp.send(b"x")  # refused in the output path: EPERM
except PermissionError:
    print("udp refused")
"""


@pytest.fixture
def namespace(monkeypatch):
    """A process in its own user and network namespaces, as in a fakeroot
    container; skips where unprivileged user namespaces, ``ip`` or ``nft``
    are unavailable."""
    monkeypatch.setenv("PATH", f"{os.environ['PATH']}:/usr/sbin:/sbin")
    for tool in ("unshare", "nsenter", "ip", "nft"):
        if not shutil.which(tool):
            pytest.skip(f"needs {tool}")
    probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip(f"no unprivileged user namespaces: {probe.stderr.decode()}")
    proc = subprocess.Popen(
        ["unshare", "-rn", "sh", "-c", "ip link set lo up && exec sleep 60"]
    )
    deadline = time.monotonic() + 10
    while os.readlink(f"/proc/{proc.pid}/ns/net") == os.readlink("/proc/self/ns/net"):
        assert time.monotonic() < deadline, "unshare did not start"
        time.sleep(0.01)
    time.sleep(0.2)  # for lo to come up
    yield proc.pid
    proc.kill()
    proc.wait()


class TestTransparentNamespace:
    async def test_clients_without_proxy_settings_get_out(
        self, namespace, echo_port
    ) -> None:
        service = svc.Service(
            port=_free_port(), proxy=svc.ForwardProxy(_allow_all), transparent=True
        )
        await service.attach("box", pid=namespace)
        try:
            client = await asyncio.create_subprocess_exec(
                "nsenter", "-t", str(namespace), "-U", "-n", "--preserve-credentials",
                sys.executable, "-I", "-c", _NAMESPACE_CLIENT, str(echo_port),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )  # fmt: skip
            out, err = await asyncio.wait_for(client.communicate(), 60)
            assert client.returncode == 0, err.decode()
            address, echoed, *rest = out.decode().split()
            assert service.dns.name(address) == "localhost"
            assert echoed == "through"
            assert rest == ["udp", "refused"]
        finally:
            service.detach("box")

    async def test_the_workers_own_network_is_never_redirected(self) -> None:
        service = svc.Service(port=_free_port(), transparent=True)
        with pytest.raises(RuntimeError, match="this host's own network"):
            await service.attach("box", pid=os.getpid())
        assert service.boxes == {}


@pytest.mark.parametrize(
    ("soft", "hard", "expected"),
    [
        (1024, 4096, 4096),  # raised to the hard limit
        (1024, 1 << 20, 65536),  # raised by at most 65536
        (1 << 20, 1 << 20, 1 << 20),  # kept
    ],
)
def test_open_file_limit(monkeypatch, soft, hard, expected) -> None:
    calls = []
    monkeypatch.setattr(svc.resource, "getrlimit", lambda kind: (soft, hard))
    monkeypatch.setattr(svc.resource, "setrlimit", lambda k, lim: calls.append(lim))
    assert svc.raise_open_file_limit() == expected
    assert calls == ([] if expected == soft else [(expected, hard)])


class _LocalMachine:
    """Stand-in for a Machine that runs everything on this host."""

    def __init__(self) -> None:
        self.dirs: list[str] = []  # made by mktemp
        self.procs: list[subprocess.Popen] = []  # spawned

    def run(self, cmd, check=False, **kwargs):
        result = subprocess.run(cmd, capture_output=True, text=True, check=check)
        if cmd[0] == "mktemp":
            self.dirs.append(result.stdout.strip())
        return result

    async def arun(self, cmd, **kwargs):
        return await asyncio.to_thread(self.run, cmd)

    def upload(self, local_path: str, remote_path: str) -> None:
        shutil.copy(local_path, remote_path)

    def spawn(self, cmd):
        self.procs.append(subprocess.Popen(cmd))
        return self.procs[-1]


class _FakeContainer:
    instance_name = "agentbox-ctr-test"


class TestPrivateNetwork:
    def test_container_options_require_own_user_namespace(self) -> None:
        net = PrivateNetwork(_LocalMachine())
        opts = net.container_options(ApptainerOptions(fakeroot=True))
        assert opts.network == "none" and opts.fakeroot
        assert net.container_options().network == "none"
        with pytest.raises(ValueError, match="own user namespace"):
            net.container_options(ApptainerOptions())
        with pytest.raises(ValueError, match="already set network"):
            net.container_options(ApptainerOptions(fakeroot=True, network="bridge"))

    def test_container_env_points_both_spellings_at_the_proxy(self) -> None:
        net = PrivateNetwork(_LocalMachine(), port=4000)
        env = net.container_env(
            {"HTTPS_PROXY": "http://mine:1", "NO_PROXY": "a", "no_proxy": "b", "X": "1"}
        )
        url = "http://127.0.0.1:4000"
        assert env["HTTPS_PROXY"] == env["https_proxy"] == env["http_proxy"] == url
        no_proxy = "a,b,localhost,127.0.0.1,::1,0.0.0.0"
        assert env["NO_PROXY"] == env["no_proxy"] == no_proxy
        assert env["X"] == "1"

    def test_lifecycle_runs_service_on_the_machine(self) -> None:
        machine = _LocalMachine()
        net = PrivateNetwork(machine, python=sys.executable, port=_free_port())
        with net:
            (directory,), log = machine.dirs, net.log_path
            assert os.stat(directory).st_mode & 0o777 == 0o700  # this user's only
            assert os.path.exists(os.path.join(directory, "control.sock"))
            assert net.stats() == {"containers": 0, "active": 0, "connections": 0}
            # No apptainer here: attach reports the service's error.
            with pytest.raises(RuntimeError, match="attach failed"):
                net.attach(_FakeContainer())
            net.detach(_FakeContainer())
            machine.procs[0].kill()
            machine.procs[0].wait()
            with pytest.raises(RuntimeError, match="service exited with -9"):
                net.attach(_FakeContainer())
        assert not os.path.exists(directory)
        os.unlink(log)  # the log stays

    def test_a_failed_start_reports_the_log_and_cleans_up(self) -> None:
        machine = _LocalMachine()
        net = PrivateNetwork(machine, python=sys.executable, upstream="https://p:443")
        with pytest.raises(RuntimeError, match="(?s)did not start.*plain-HTTP proxy"):
            net.start()
        (directory,) = machine.dirs
        assert not os.path.exists(directory)
        os.unlink(f"{directory}.log")

    async def test_async_lifecycle(self) -> None:
        machine = _LocalMachine()
        net = PrivateNetwork(machine, python=sys.executable, port=_free_port())
        with pytest.raises(TimeoutError):  # a cancelled start stops the service
            async with asyncio.timeout(0.01):
                await net.astart()
        assert not os.path.exists(machine.dirs[0])
        async with net:
            with pytest.raises(RuntimeError, match="attach failed"):
                await net.aattach(_FakeContainer())
            await net.adetach(_FakeContainer())
        for directory in machine.dirs:
            os.unlink(f"{directory}.log")
