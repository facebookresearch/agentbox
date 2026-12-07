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

"""Worker-host service giving private-network containers a way out.

Standard library only: :mod:`private_network` uploads this file to the worker
host and runs it there with the host's ``python3`` (3.12+). One service per
worker serves every container:

* ``serve CTL``: listen on the Unix control socket ``CTL``.
* ``call CTL WORD...``: send one command to a running service and print the
  reply; exit status 0 when it starts with ``ok``.

Control commands (one line each):

* ``open KEY INSTANCE``: look up the Apptainer instance's PID with
  ``apptainer instance list --json`` and attach to its namespaces.
* ``open-pid KEY PID``: attach to the namespaces of ``PID``.
* ``close KEY``: stop serving that container.
* ``stats``: counters, for diagnostics.

Attaching runs a short-lived single-threaded helper that joins the target's
user and network namespaces, binds ``127.0.0.1:PORT`` there, and sends the
listening socket back over a Unix socket. A socket keeps the namespace it was
created in, so the service accepts on it without joining the namespace. Each
connection is served by :class:`ForwardProxy` (HTTP ``CONNECT`` and plain-HTTP
absolute-URI requests), which connects out from the host network, or piped to
an upstream proxy given with ``--upstream``.

Every destination passes :func:`allow_destination`, the one place to add
egress rules. It allows everything for now.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
from typing import Callable, Sequence
from urllib.parse import urlsplit

DEFAULT_PORT = 3128

_PIPE_CHUNK = 64 * 1024
_HELPER_TIMEOUT = 30.0

# Run with ``python -I -c`` so the helper imports only the standard library and
# stays single-threaded: setns(2) into a user namespace fails in a
# multithreaded process. A namespace that is already the helper's own is not
# joined, which lets tests run the helper against their own process.
HELPER_SOURCE = """
import os, socket, sys
pid, fd, port = (int(a) for a in sys.argv[1:4])
channel = socket.socket(fileno=fd)
try:
    userns = os.open(f"/proc/{pid}/ns/user", os.O_RDONLY)
    netns = os.open(f"/proc/{pid}/ns/net", os.O_RDONLY)
    for kind, nsfd, flag in (
        ("user", userns, os.CLONE_NEWUSER),
        ("net", netns, os.CLONE_NEWNET),
    ):
        if os.readlink(f"/proc/{pid}/ns/{kind}") != os.readlink(f"/proc/self/ns/{kind}"):
            os.setns(nsfd, flag)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(512)
    socket.send_fds(channel, [b"ok"], [listener.fileno()])
except Exception as error:
    channel.sendall(f"{type(error).__name__}: {error}".encode())
    sys.exit(1)
"""


def allow_destination(host: str, port: int, addresses: Sequence[str]) -> bool:
    """Egress policy hook: may a container reach *host*:*port*?

    *addresses* are the IPs *host* resolved to on the worker; the proxy dials
    only these, so rules should check them rather than the name. Allows
    everything for now.
    """
    return True


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy *reader* to *writer* until EOF, then half-close *writer*."""
    try:
        while data := await reader.read(_PIPE_CHUNK):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (ConnectionError, OSError):
        pass


async def _splice(
    a: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    b: tuple[asyncio.StreamReader, asyncio.StreamWriter],
) -> None:
    """Relay bytes both ways between two streams until both directions end."""
    try:
        await asyncio.gather(_pipe(a[0], b[1]), _pipe(b[0], a[1]))
    finally:
        for writer in (a[1], b[1]):
            writer.close()


class ForwardProxy:
    """Minimal asyncio HTTP forward proxy (``CONNECT`` and absolute-URI HTTP)."""

    def __init__(
        self, policy: Callable[[str, int, Sequence[str]], bool] = allow_destination
    ) -> None:
        self.policy = policy

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Serve one client connection."""
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
            writer.close()
            return
        try:
            request_line, _, rest = head.partition(b"\r\n")
            method, target, version = request_line.decode("latin-1").split(" ", 2)
        except ValueError:
            await self._reply(writer, 400, "Bad Request")
            return
        if method.upper() == "CONNECT":
            host, _, port_text = target.rpartition(":")
            try:
                port = int(port_text)
            except ValueError:
                await self._reply(writer, 400, "Bad Request")
                return
            upstream = await self._connect(writer, host.strip("[]"), port)
            if upstream is not None:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await _splice((reader, writer), upstream)
            return
        parts = urlsplit(target)
        if parts.scheme != "http" or not parts.hostname:
            await self._reply(writer, 400, "Bad Request")
            return
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        headers = [
            line
            for line in rest.split(b"\r\n")
            if line
            and not line.lower().startswith((b"proxy-connection:", b"connection:"))
        ]
        upstream = await self._connect(writer, parts.hostname, parts.port or 80)
        if upstream is None:
            return
        upstream[1].write(
            b"\r\n".join(
                [f"{method} {path} {version}".encode("latin-1"), *headers]
                + [b"Connection: close", b"", b""]
            )
        )
        await _splice((reader, writer), upstream)

    async def _connect(
        self, writer: asyncio.StreamWriter, host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
        """Resolve, apply the policy, connect; reply with an error on failure."""
        if not host or not 0 < port < 65536:
            await self._reply(writer, 400, "Bad Request")
            return None
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            await self._reply(writer, 502, "Bad Gateway")
            return None
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
        if not self.policy(host, port, addresses):
            await self._reply(writer, 403, "Forbidden")
            return None
        for address in addresses:
            try:
                return await asyncio.open_connection(address, port)
            except OSError:
                continue
        await self._reply(writer, 502, "Bad Gateway")
        return None

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, code: int, reason: str) -> None:
        try:
            writer.write(
                f"HTTP/1.1 {code} {reason}\r\nContent-Length: 0\r\n"
                "Connection: close\r\n\r\n".encode()
            )
            await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()


def receive_listener(pid: int, port: int) -> socket.socket:
    """Run the namespace helper for *pid* and return the listener it sends back."""
    parent, child = socket.socketpair()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                HELPER_SOURCE,
                str(pid),
                str(child.fileno()),
                str(port),
            ],
            pass_fds=[child.fileno()],
            capture_output=True,
            text=True,
            timeout=_HELPER_TIMEOUT,
        )
        child.close()
        message, fds, _, _ = socket.recv_fds(parent, 4096, 1)
    finally:
        child.close()
        parent.close()
    if not fds:
        detail = message.decode(errors="replace") or proc.stderr.strip()[-500:]
        raise RuntimeError(detail or f"helper exited with rc={proc.returncode}")
    return socket.socket(fileno=fds[0])


def instance_pid(instance: str) -> int:
    """Return the host PID of a running Apptainer instance."""
    out = subprocess.run(
        ["apptainer", "instance", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    for row in json.loads(out).get("instances") or []:
        if row.get("instance") == instance and row.get("pid"):
            return int(row["pid"])
    raise RuntimeError(f"instance {instance!r} is not running")


class Service:
    """Serve the proxy port of every attached container from one event loop."""

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        upstream: tuple[str, int] | None = None,
        proxy: ForwardProxy | None = None,
    ) -> None:
        self.port = port
        self.upstream = upstream
        self.proxy = proxy or ForwardProxy()
        self.boxes: dict[str, tuple[socket.socket, asyncio.Task[None]]] = {}
        # asyncio keeps only weak references to tasks; hold every connection
        # task here or it can be garbage-collected mid-transfer.
        self.live: set[asyncio.Task[None]] = set()
        self.connections = 0

    async def attach(self, key: str, pid: int) -> None:
        if key in self.boxes:
            raise RuntimeError(f"{key!r} is already attached")
        listener = await asyncio.to_thread(receive_listener, pid, self.port)
        listener.setblocking(False)
        task = asyncio.get_running_loop().create_task(self._accept(listener))
        self.boxes[key] = (listener, task)

    def detach(self, key: str) -> None:
        entry = self.boxes.pop(key, None)
        if entry is not None:
            entry[1].cancel()
            entry[0].close()

    async def _accept(self, listener: socket.socket) -> None:
        loop = asyncio.get_running_loop()
        try:
            while True:
                conn, _ = await loop.sock_accept(listener)
                self.connections += 1
                task = loop.create_task(self._handle(conn))
                self.live.add(task)
                task.add_done_callback(self.live.discard)
        except (asyncio.CancelledError, OSError):
            pass

    async def _handle(self, conn: socket.socket) -> None:
        reader, writer = await asyncio.open_connection(sock=conn)
        if self.upstream is None:
            await self.proxy.handle(reader, writer)
            return
        try:
            upstream = await asyncio.open_connection(*self.upstream)
        except OSError:
            writer.close()
            return
        await _splice((reader, writer), upstream)

    async def command(self, line: str) -> str:
        """Execute one control command and return the reply."""
        words = line.split()
        try:
            if words[:1] == ["open"] and len(words) == 3:
                pid = await asyncio.to_thread(instance_pid, words[2])
                await self.attach(words[1], pid)
            elif words[:1] == ["open-pid"] and len(words) == 3:
                await self.attach(words[1], int(words[2]))
            elif words[:1] == ["close"] and len(words) == 2:
                self.detach(words[1])
            elif words == ["stats"]:
                return (
                    f"ok boxes={len(self.boxes)} active={len(self.live)} "
                    f"connections={self.connections}"
                )
            else:
                return f"error: unknown command {line!r}"
        except Exception as error:  # report to the caller instead of crashing
            return f"error: {type(error).__name__}: {error}"
        return "ok"

    async def serve(self, control_path: str) -> None:
        async def on_control(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            reply = await self.command((await reader.readline()).decode().strip())
            writer.write(reply.encode() + b"\n")
            await writer.drain()
            writer.close()

        server = await asyncio.start_unix_server(on_control, control_path)
        os.chmod(control_path, 0o600)
        async with server:
            await server.serve_forever()


def call(control_path: str, words: Sequence[str], timeout: float = 60.0) -> str:
    """Send one command to a running service and return its reply."""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(timeout)
        sock.connect(control_path)
        sock.sendall((" ".join(words) + "\n").encode())
        reply = b""
        while not reply.endswith(b"\n"):
            chunk = sock.recv(4096)
            if not chunk:
                break
            reply += chunk
    return reply.decode().strip()


def _parse_upstream(text: str) -> tuple[str, int]:
    host, _, port = text.split("://", 1)[-1].rstrip("/").rpartition(":")
    return host.strip("[]"), int(port)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("control")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--upstream", help="host:port of an existing proxy")
    calling = sub.add_parser("call")
    calling.add_argument("control")
    calling.add_argument("words", nargs="+")
    args = parser.parse_args(argv)
    if args.mode == "call":
        reply = call(args.control, args.words)
        print(reply)
        return 0 if reply.startswith("ok") else 1
    upstream = _parse_upstream(args.upstream) if args.upstream else None
    asyncio.run(Service(args.port, upstream).serve(args.control))
    return 0


if __name__ == "__main__":
    sys.exit(main())
