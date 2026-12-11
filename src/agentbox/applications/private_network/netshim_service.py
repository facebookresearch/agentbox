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

One service runs on every worker host. From outside the containers, it serves
an HTTP(S) forward proxy on each container's ``127.0.0.1:PORT`` and connects out
from the host's network (or to an upstream proxy given with ``--upstream``)::

    container A netns (loopback only)
      tool --> 127.0.0.1:PORT --+
    container B netns           |        host netns
      tool --> 127.0.0.1:PORT --+--> service --> host sockets --> destinations
    container C netns           |   (copies bytes)
      tool --> 127.0.0.1:PORT --+

Each container gets its own listening socket. They all listen on
``127.0.0.1:PORT`` without clashing, because ports belong to a network
namespace and each socket is in its container's; one event loop accepts on all
of them. A tool's connection stays inside its container, on its loopback; the
service copies its bytes to a second connection it opens from the host.

It can listen inside a container's network from outside because a socket stays
in the network namespace it was created in, and a socket can be handed to
another process. On ``attach``, a short-lived helper joins the container's user
and network namespaces (:func:`os.setns`; a separate process because that needs a
single-threaded one), creates the listening socket there, sends it to the
service over a Unix socket (``SCM_RIGHTS``) and exits. ``detach``, or the
container exiting, closes it and the container's connections.

Without ``--upstream``, :func:`allow_destination` holds the egress rules; with
it, bytes go to the upstream proxy unparsed and only its rules apply.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import dataclasses
import functools
import ipaddress
import json
import logging
import os
import platform
import resource
import socket
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

DEFAULT_PORT = 3128

_PIPE_CHUNK = 64 * 1024
_HELPER_TIMEOUT = 30.0
_HEAD_TIMEOUT = 30.0  # for a client to send its request head
_LOOKUP_TIMEOUT = 10.0  # for a DNS lookup
_CONNECT_TIMEOUT = 15.0  # for each address of a destination
_LOOKUP_THREADS = 128  # DNS lookups run in threads: one slow name blocks one
_ACCEPT_RETRY = 0.1  # pause after a failed accept, e.g. out of open files

logger = logging.getLogger("netshim")
# The container a connection came from, for log lines.
_container_key: contextvars.ContextVar[str] = contextvars.ContextVar(
    "container", default="-"
)

# Run with ``python -I -S -c`` so the helper imports only the standard library
# and stays single-threaded: setns(2) into a user namespace fails in a
# multithreaded process. A namespace that is already the helper's own is not
# joined, which lets tests run the helper against their own process.
HELPER_SOURCE = """
import os, socket, sys
pid, fd, port = (int(a) for a in sys.argv[1:4])
channel = socket.socket(fileno=fd)
step = "open namespaces"
try:
    userns = os.open(f"/proc/{pid}/ns/user", os.O_RDONLY)
    netns = os.open(f"/proc/{pid}/ns/net", os.O_RDONLY)
    for kind, nsfd, flag in (
        ("user", userns, os.CLONE_NEWUSER),
        ("net", netns, os.CLONE_NEWNET),
    ):
        step = f"join {kind} namespace"
        if os.readlink(f"/proc/{pid}/ns/{kind}") != os.readlink(f"/proc/self/ns/{kind}"):
            os.setns(nsfd, flag)
    step = f"listen on 127.0.0.1:{port} in the container"
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(512)
    socket.send_fds(channel, [b"ok"], [listener.fileno()])
except Exception as error:
    channel.sendall(f"{step}: {type(error).__name__}: {error}".encode())
    sys.exit(1)
"""

# Cloud metadata and credential services, which hand out the worker's
# credentials (EC2, ECS, EKS, Alibaba, Azure). Not all of 169.254.0.0/16: some
# clusters' DNS answers with link-local addresses that the worker redirects to
# an egress proxy.
_METADATA = {
    ipaddress.ip_address(address)
    for address in (
        "169.254.169.254",
        "fd00:ec2::254",
        "169.254.170.2",
        "169.254.170.23",
        "fd00:ec2::23",
        "100.100.100.200",
        "168.63.129.16",
    )
}


def allow_destination(host: str, port: int, addresses: Sequence[str]) -> bool:
    """Egress policy: may a container reach *host*:*port*?

    *addresses* are the IPs *host* resolved to on the worker; the proxy dials
    only these, so rules should check them rather than the name. Refuses
    loopback, unspecified and cloud metadata addresses, where a container
    would reach services that trust the worker itself; allows everything else.
    """
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if ip.is_loopback or ip.is_unspecified or ip in _METADATA:
            return False
    return True


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy *reader* to *writer* until EOF, then half-close *writer*."""
    while data := await reader.read(_PIPE_CHUNK):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _splice(
    a: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    b: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    label: str,
) -> None:
    """Relay bytes both ways between two streams until both directions end.

    If one direction fails (e.g. a reset), reset both connections, so the
    client sees the failure instead of a clean end; if the relay is cancelled,
    drop both. Either way, unsent data is discarded.
    """
    try:
        await asyncio.gather(_pipe(a[0], b[1]), _pipe(b[0], a[1]))
    except OSError as error:
        logger.info("[%s] %s: %s", _container_key.get(), label, _reason(error))
        for writer in (a[1], b[1]):
            # The failed side is already closing; reset (RST) the other, rather
            # than ending it cleanly (FIN).
            if not writer.transport.is_closing():
                sock = writer.get_extra_info("socket")
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _RESET)
            writer.transport.abort()
        raise
    except BaseException:
        for writer in (a[1], b[1]):
            writer.transport.abort()
        raise
    for writer in (a[1], b[1]):
        writer.close()


_RESET = struct.pack("ii", 1, 0)  # SO_LINGER on, 0 s: close() sends a reset


def _reason(error: BaseException) -> str:
    return str(error) or type(error).__name__  # a timeout's str() is empty


class ForwardProxy:
    """Minimal asyncio HTTP forward proxy (``CONNECT`` and absolute-URI HTTP),
    or a relay to an *upstream* proxy at ``(host, port)``."""

    def __init__(
        self,
        policy: Callable[[str, int, Sequence[str]], bool] = allow_destination,
        upstream: tuple[str, int] | None = None,
    ) -> None:
        self.policy = policy
        self.upstream = upstream

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Serve one client connection, then close it."""
        try:
            if self.upstream is not None:
                await self._relay(self.upstream, reader, writer)
            else:
                await self._serve(await self._head(reader), reader, writer)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
            pass  # e.g. no complete request head, or a reset (OSError includes timeouts)
        except Exception:
            logger.exception("[%s] proxy error", _container_key.get())
        finally:
            writer.close()

    @staticmethod
    async def _head(reader: asyncio.StreamReader) -> bytes:
        return await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), _HEAD_TIMEOUT)

    async def _relay(
        self,
        upstream: tuple[str, int],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Pipe the connection to the *upstream* proxy, unparsed."""
        dial = asyncio.open_connection(*upstream)
        try:
            remote = await asyncio.wait_for(dial, _CONNECT_TIMEOUT)
        except OSError as error:
            logger.warning(
                "[%s] upstream proxy: %s", _container_key.get(), _reason(error)
            )
            # Read the request first: closing on unread data would reset the
            # connection and lose the reply.
            await self._head(reader)
            await self._reply(writer, 502, "Bad Gateway")
            return
        await _splice((reader, writer), remote, f"upstream {upstream[0]}:{upstream[1]}")

    async def _serve(
        self, head: bytes, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        request_line, _, rest = head.partition(b"\r\n")
        try:
            method, target, version = request_line.decode("latin-1").split(" ", 2)
            connect = method.upper() == "CONNECT"
            if connect:
                host, _, port_text = target.rpartition(":")
                host, port = host.strip("[]"), int(port_text)
            else:
                parts = urlsplit(target)
                if parts.scheme != "http":
                    raise ValueError(target)
                host, port = parts.hostname or "", parts.port or 80
        except ValueError:  # includes a bad port or IPv6 literal in the URL
            await self._reply(writer, 400, "Bad Request")
            return
        upstream = await self._connect(writer, host, port)
        if upstream is None:
            return
        if connect:
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        else:
            path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            headers = [
                line
                for line in rest.split(b"\r\n")
                if line
                and not line.lower().startswith((b"proxy-connection:", b"connection:"))
            ]
            upstream[1].write(
                b"\r\n".join(
                    [f"{method} {path} {version}".encode("latin-1"), *headers]
                    + [b"Connection: close", b"", b""]
                )
            )
        await _splice((reader, writer), upstream, f"{host}:{port}")

    async def _connect(
        self, writer: asyncio.StreamWriter, host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
        """Resolve, apply the policy, connect; reply with an error on failure."""
        if not host or not 0 < port < 65536:
            await self._reply(writer, 400, "Bad Request")
            return None
        loop = asyncio.get_running_loop()
        lookup = loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        try:
            infos = await asyncio.wait_for(lookup, _LOOKUP_TIMEOUT)
        except UnicodeError:  # not a valid host name
            await self._reply(writer, 400, "Bad Request")
            return None
        except TimeoutError:
            logger.warning("[%s] %s: lookup timed out", _container_key.get(), host)
            await self._reply(writer, 504, "Gateway Timeout")
            return None
        except OSError as error:
            logger.warning("[%s] %s: %s", _container_key.get(), host, error)
            await self._reply(writer, 502, "Bad Gateway")
            return None
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
        if not self.policy(host, port, addresses):
            logger.warning(
                "[%s] %s:%d (%s): refused by policy",
                _container_key.get(), host, port, ", ".join(addresses),
            )  # fmt: skip
            await self._reply(writer, 403, "Forbidden")
            return None
        errors = []
        for address in addresses:
            dial = asyncio.open_connection(address, port)
            try:
                return await asyncio.wait_for(dial, _CONNECT_TIMEOUT)
            except OSError as error:  # includes the timeout
                errors.append(f"{address}: {_reason(error)}")
        logger.warning(
            "[%s] %s:%d unreachable (%s)",
            _container_key.get(), host, port, "; ".join(errors),
        )  # fmt: skip
        await self._reply(writer, 502, "Bad Gateway")
        return None

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, code: int, reason: str) -> None:
        writer.write(
            f"HTTP/1.1 {code} {reason}\r\nContent-Length: 0\r\n"
            "Connection: close\r\n\r\n".encode()
        )
        await writer.drain()


async def _run(
    args: Sequence[str], timeout: float, **kwargs: Any
) -> tuple[int, bytes, bytes]:
    """Run a command and return its exit code, stdout and stderr; kill it if it
    takes over *timeout* seconds or the caller is cancelled."""
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **kwargs,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        raise TimeoutError(f"{args[0]} took over {timeout:g}s") from None
    finally:
        if proc.returncode is None:
            proc.kill()
    assert proc.returncode is not None
    return proc.returncode, out, err


async def receive_listener(pid: int, port: int) -> socket.socket:
    """Run the namespace helper for *pid* and return the listener it sends back."""
    parent, child = socket.socketpair()
    with parent:
        try:
            helper = [sys.executable, "-I", "-S", "-c", HELPER_SOURCE]
            args = [str(pid), str(child.fileno()), str(port)]
            code, _, err = await _run(
                helper + args, _HELPER_TIMEOUT, pass_fds=[child.fileno()]
            )
        finally:
            child.close()
        parent.setblocking(False)  # the helper has exited: its message is queued
        try:
            message, fds, flags, _ = socket.recv_fds(
                parent, 4096, 1, socket.MSG_CMSG_CLOEXEC
            )
        except BlockingIOError:
            message, fds, flags = b"", [], 0
    if flags & socket.MSG_CTRUNC:
        raise RuntimeError("could not receive the listener (out of open files?)")
    if not fds:
        detail = message.decode(errors="replace") or err.decode(errors="replace")
        raise RuntimeError(detail.strip()[-500:] or f"helper exited with rc={code}")
    return socket.socket(fileno=fds[0])


async def instance_pid(instance: str) -> int:
    """Return the host PID of a running Apptainer instance."""
    code, out, err = await _run(["apptainer", "instance", "list", "--json"], 30.0)
    if code != 0:
        raise RuntimeError(f"apptainer instance list: {err.decode(errors='replace')}")
    for row in json.loads(out).get("instances") or []:
        if row.get("instance") == instance and row.get("pid"):
            return int(row["pid"])
    raise RuntimeError(f"instance {instance!r} is not running")


@dataclasses.dataclass(eq=False)
class _Container:
    """An attached container: the task serving its listener, and the tasks of
    its connections."""

    task: asyncio.Task[None]
    connections: set[asyncio.Task[None]]


class PrivateNetworkService:
    """Serve the proxy port of every attached container from one event loop."""

    def __init__(self, port: int = DEFAULT_PORT, proxy: ForwardProxy | None = None):
        self.port = port
        self.proxy = proxy or ForwardProxy()
        self.containers: dict[str, _Container] = {}
        self.connections = 0

    async def attach(self, key: str, pid: int | None = None) -> None:
        """Serve the proxy port in the network of the Apptainer instance named
        *key* (or of process *pid*, which may share the service's network:
        tests attach themselves), until :meth:`detach` or the process exits."""
        if key in self.containers:
            raise RuntimeError(f"{key!r} is already attached")
        if pid is None:
            pid = await instance_pid(key)
            if os.readlink(f"/proc/{pid}/ns/net") == os.readlink("/proc/self/ns/net"):
                raise RuntimeError(
                    f"{key!r} shares the worker's network; start it with "
                    "PrivateNetwork.container_options()"
                )
        exited = os.pidfd_open(pid)
        try:
            listener = await receive_listener(pid, self.port)
        except BaseException:
            os.close(exited)
            raise
        if key in self.containers:  # attached while the helper ran
            listener.close()
            os.close(exited)
            raise RuntimeError(f"{key!r} is already attached")
        loop = asyncio.get_running_loop()
        listener.setblocking(False)
        connections: set[asyncio.Task[None]] = set()
        task = loop.create_task(self._accept(key, listener, connections))
        container = self.containers[key] = _Container(task, connections)
        loop.add_reader(exited, self._exited, key, container)
        # A done callback, unlike a finally, also runs for a task cancelled
        # before it started.
        task.add_done_callback(
            functools.partial(self._release, key, container, listener, exited)
        )
        logger.info("[%s] attached (pid %d)", key, pid)

    def detach(self, key: str) -> None:
        """Stop serving *key*: close its listener and its open connections."""
        container = self.containers.pop(key, None)
        if container is not None:
            logger.info("[%s] detached", key)
            container.task.cancel()

    def _exited(self, key: str, container: _Container) -> None:
        if self.containers.get(key) is container:
            logger.info("[%s] process exited", key)
            self.detach(key)

    def _release(
        self,
        key: str,
        container: _Container,
        listener: socket.socket,
        exited: int,
        task: asyncio.Task[None],
    ) -> None:
        task.get_loop().remove_reader(exited)
        os.close(exited)
        listener.close()
        for connection in container.connections:
            connection.cancel()
        if not task.cancelled() and self.containers.get(key) is container:  # it failed
            logger.error("[%s] stopped serving: %r", key, task.exception())
            del self.containers[key]

    async def _accept(
        self, key: str, listener: socket.socket, connections: set[asyncio.Task[None]]
    ) -> None:
        """Accept connections on *listener* until cancelled."""
        _container_key.set(key)  # connection tasks inherit it
        loop = asyncio.get_running_loop()
        failing = False
        while True:
            try:
                conn, _ = await loop.sock_accept(listener)
            except OSError as error:  # keep serving: it may pass (e.g. EMFILE)
                if not failing:
                    logger.warning("[%s] accept failing: %s", key, error)
                failing = True
                await asyncio.sleep(_ACCEPT_RETRY)
                continue
            failing = False
            self.connections += 1
            # asyncio keeps only weak references to tasks; hold each one or it
            # can be garbage-collected mid-transfer.
            task = loop.create_task(self._handle(conn))
            connections.add(task)
            task.add_done_callback(connections.discard)

    async def _handle(self, conn: socket.socket) -> None:
        reader, writer = await asyncio.open_connection(sock=conn)
        await self.proxy.handle(reader, writer)

    async def command(self, line: str) -> str:
        """Execute one control command and return the reply."""
        words = line.split()
        try:
            if words[:1] == ["attach"] and len(words) == 2:
                await self.attach(words[1])
            elif words[:1] == ["detach"] and len(words) == 2:
                self.detach(words[1])
            elif words == ["stats"]:
                active = sum(
                    len(container.connections) for container in self.containers.values()
                )
                return (
                    f"ok containers={len(self.containers)} active={active} "
                    f"connections={self.connections}"
                )
            else:
                return f"error: unknown command {line!r}"
        except Exception as error:  # report to the caller instead of crashing
            logger.warning("%r failed: %s: %s", line, type(error).__name__, error)
            return f"error: {type(error).__name__}: {error}"
        return "ok"

    async def serve(self, control_path: str) -> None:
        async def on_control(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                line = (await reader.readline()).decode(errors="replace").strip()
                writer.write((await self.command(line)).encode() + b"\n")
                await writer.drain()
            except (OSError, ValueError):  # the caller left, or sent too long a line
                pass
            finally:
                writer.close()

        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(_LOOKUP_THREADS))
        # Only this user can use the socket: its directory is private (0700).
        server = await asyncio.start_unix_server(on_control, control_path)
        async with server:
            await server.serve_forever()


def call(control_path: str, words: Sequence[str], timeout: float = 120.0) -> str:
    """Send one command to a running service and return its reply."""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(timeout)
        sock.connect(control_path)
        sock.sendall((" ".join(words) + "\n").encode())
        with sock.makefile("rb") as replies:
            return replies.readline().decode().strip()


def _upstream(text: str) -> tuple[str, int]:
    """Parse ``[http://]host:port`` for ``--upstream``."""
    parts = urlsplit(text if "://" in text else f"http://{text}")
    try:
        port = parts.port
    except ValueError:  # out of range or not a number
        port = None
    if not (parts.scheme == "http" and parts.hostname and port) or parts.username:
        raise argparse.ArgumentTypeError(
            f"expected host:port of a plain-HTTP proxy without credentials: {text!r}"
        )
    return parts.hostname, port


# Each container's listener plus two sockets per open connection (one in the
# container, one on the host): dozens of containers per host can exceed a
# common default soft limit of 1024 open files.
_OPEN_FILES = 65536


def raise_open_file_limit(wanted: int = _OPEN_FILES) -> int:
    """Raise the soft limit on open files to *wanted* (at most the hard limit)
    if it is lower, and return the soft limit."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < min(hard, wanted):  # Linux has no unlimited open files
        soft = min(hard, wanted)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    return soft


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("control")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--upstream", type=_upstream, help="host:port of a proxy")
    calling = sub.add_parser("call")
    calling.add_argument("control")
    calling.add_argument("words", nargs="+")
    args = parser.parse_args(argv)
    if args.mode == "call":
        try:
            reply = call(args.control, args.words)
        except OSError as error:  # includes a timeout
            reply = f"error: no reply from the service at {args.control}: {error}"
        print(reply)
        return 0 if reply.startswith("ok") else 1
    if sys.version_info < (3, 12):  # for os.setns
        parser.error(f"needs Python 3.12+, not {platform.python_version()}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    files = raise_open_file_limit()
    logger.info(
        "serving port %d, upstream %s, open-file limit %d",
        args.port, args.upstream, files,
    )  # fmt: skip
    proxy = ForwardProxy(upstream=args.upstream)
    asyncio.run(PrivateNetworkService(args.port, proxy).serve(args.control))
    return 0


if __name__ == "__main__":
    sys.exit(main())
