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

With ``--transparent``, clients that ignore the proxy variables get out too.
The helper also gives the container a default route over its loopback and
nftables rules that redirect all its outgoing TCP to a second listener
(``TRANSPARENT_PORT``) and all its DNS queries, whatever server they are for,
to a third (``DNS_PORT``, UDP and TCP). Both are served like the proxy port,
from outside the container::

    tool --> connect(pypi.org:443)
      DNS query for pypi.org --> DNS_PORT --> service: "198.18.0.7"
      connect(198.18.0.7:443) --> redirected to TRANSPARENT_PORT --> service:
        original destination 198.18.0.7:443 (SO_ORIGINAL_DST) is pypi.org:443
        --> policy --> host sockets (or CONNECT through --upstream)

DNS answers are addresses from a range reserved for benchmarking
(``198.18.0.0/15``) that the service maps back to the names, so it knows the
name for every connection, whatever its protocol, and reaches it the way the
proxy does. The rules and route are kernel state of the container's network
namespace: nothing runs in the container. Other UDP and IPv6 destinations are
refused.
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
from http import HTTPStatus
from typing import Any, Callable, Coroutine, Sequence
from urllib.parse import urlsplit

DEFAULT_PORT = 3128
# Ports taken in each container in transparent mode.
TRANSPARENT_PORT = 3129
DNS_PORT = 3053

_PIPE_CHUNK = 64 * 1024
_HELPER_TIMEOUT = 30.0
_HEAD_TIMEOUT = 30.0  # for a client to send its request head
_LOOKUP_TIMEOUT = 10.0  # for a DNS lookup
_CONNECT_TIMEOUT = 15.0  # for each address of a destination
_LOOKUP_THREADS = 128  # DNS lookups run in threads: one slow name blocks one
_ACCEPT_RETRY = 0.1  # pause after a failed accept, e.g. out of open files

logger = logging.getLogger("netshim")
# The container a connection came from, for log lines.
_box_key: contextvars.ContextVar[str] = contextvars.ContextVar("box", default="-")

# Run with ``python -I -S -c`` so the helper imports only the standard library
# and stays single-threaded: setns(2) into a user namespace fails in a
# multithreaded process. A namespace that is already the helper's own is not
# joined, which lets tests run the helper against their own process.
#
# With the two transparent-mode ports as extra arguments, it also routes and
# redirects the container's traffic (see the module docstring) with the host's
# ``ip`` and ``nft``, which it runs with CAP_NET_ADMIN as an ambient
# capability: joining the user namespace grants it, but exec drops it unless
# the helper's uid in there is 0 (fakeroot gives 0, userns doesn't).
HELPER_SOURCE = """
import os, socket, subprocess, sys
pid, fd, port, *transparent = (int(a) for a in sys.argv[1:])
channel = socket.socket(fileno=fd)
step = "open namespaces"

def listen(kind, port):
    sock = socket.socket(socket.AF_INET, kind)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    if kind == socket.SOCK_STREAM:
        sock.listen(512)
    return sock

def raise_ambient_net_admin():
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)  # _LINUX_CAPABILITY_VERSION_3
    data = (ctypes.c_uint32 * 6)()  # (effective, permitted, inheritable) x 2
    cap_net_admin, pr_cap_ambient, pr_cap_ambient_raise = 12, 47, 2
    if libc.capget(header, data) != 0:
        raise OSError(ctypes.get_errno(), "capget")
    data[2] |= 1 << cap_net_admin
    if libc.capset(header, data) != 0:
        raise OSError(ctypes.get_errno(), "capset")
    if libc.prctl(pr_cap_ambient, pr_cap_ambient_raise, cap_net_admin, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_CAP_AMBIENT_RAISE)")

def run(cmd, stdin=None):
    result = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {result.stderr.strip()}")

try:
    userns = os.open(f"/proc/{pid}/ns/user", os.O_RDONLY)
    netns = os.open(f"/proc/{pid}/ns/net", os.O_RDONLY)
    shared_net = os.readlink(f"/proc/{pid}/ns/net") == os.readlink("/proc/self/ns/net")
    if transparent and shared_net:
        raise RuntimeError("won't redirect the traffic of this host's own network")
    for kind, nsfd, flag in (
        ("user", userns, os.CLONE_NEWUSER),
        ("net", netns, os.CLONE_NEWNET),
    ):
        step = f"join {kind} namespace"
        if os.readlink(f"/proc/{pid}/ns/{kind}") != os.readlink(f"/proc/self/ns/{kind}"):
            os.setns(nsfd, flag)
    step = f"listen on 127.0.0.1:{port} in the container"
    sockets = [listen(socket.SOCK_STREAM, port)]
    if transparent:
        tcp_port, dns_port = transparent
        step = "raise CAP_NET_ADMIN"
        raise_ambient_net_admin()
        step = "route"
        # Without "src", connections get source address 0.0.0.0 and no replies.
        run(["ip", "route", "replace", "default", "dev", "lo", "src", "127.0.0.1"])
        step = "nftables"
        run(["nft", "-f", "-"], stdin=RULES.format(tcp_port=tcp_port, dns_port=dns_port))
        step = f"listen on 127.0.0.1:{tcp_port} and {dns_port} in the container"
        sockets += [
            listen(socket.SOCK_STREAM, tcp_port),
            listen(socket.SOCK_DGRAM, dns_port),
            listen(socket.SOCK_STREAM, dns_port),
        ]
    socket.send_fds(channel, [b"ok"], [sock.fileno() for sock in sockets])
except Exception as error:
    channel.sendall(f"{step}: {type(error).__name__}: {error}".encode())
    sys.exit(1)
"""

# nftables rules for transparent mode. NAT runs before the filter, so the
# filter sees redirected packets with their new, loopback destination and
# refuses everything else that would leave over the default route: other UDP
# (e.g. QUIC, which clients retry over TCP) and TCP the NAT rule skipped. The
# first lines replace the rules of an earlier attach.
_RULES = """
table inet agentbox
delete table inet agentbox
table inet agentbox {{
  chain nat_out {{
    type nat hook output priority -100; policy accept;
    meta l4proto {{ tcp, udp }} th dport 53 redirect to :{dns_port}
    ip daddr 127.0.0.0/8 return
    meta nfproto ipv4 meta l4proto tcp redirect to :{tcp_port}
  }}
  chain filter_out {{
    type filter hook output priority 0; policy accept;
    ip daddr 127.0.0.0/8 accept
    ip6 daddr ::1 accept
    meta l4proto tcp reject with tcp reset
    reject
  }}
}}
"""
HELPER_SOURCE = f"RULES = {_RULES!r}\n{HELPER_SOURCE}"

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
        logger.info("[%s] %s: %s", _box_key.get(), label, _reason(error))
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
            logger.exception("[%s] proxy error", _box_key.get())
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
            logger.warning("[%s] upstream proxy: %s", _box_key.get(), _reason(error))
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
        remote = await self._dial(host, port)
        if isinstance(remote, HTTPStatus):
            await self._reply(writer, remote.value, remote.phrase)
            return None
        return remote

    async def _dial(
        self, host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | HTTPStatus:
        """Resolve, apply the policy, connect; return the error on failure."""
        if not host or not 0 < port < 65536:
            return HTTPStatus.BAD_REQUEST
        loop = asyncio.get_running_loop()
        lookup = loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        try:
            infos = await asyncio.wait_for(lookup, _LOOKUP_TIMEOUT)
        except UnicodeError:  # not a valid host name
            return HTTPStatus.BAD_REQUEST
        except TimeoutError:
            logger.warning("[%s] %s: lookup timed out", _box_key.get(), host)
            return HTTPStatus.GATEWAY_TIMEOUT
        except OSError as error:
            logger.warning("[%s] %s: %s", _box_key.get(), host, error)
            return HTTPStatus.BAD_GATEWAY
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
        if not self.policy(host, port, addresses):
            logger.warning(
                "[%s] %s:%d (%s): refused by policy",
                _box_key.get(), host, port, ", ".join(addresses),
            )  # fmt: skip
            return HTTPStatus.FORBIDDEN
        errors = []
        for address in addresses:
            dial = asyncio.open_connection(address, port)
            try:
                return await asyncio.wait_for(dial, _CONNECT_TIMEOUT)
            except OSError as error:  # includes the timeout
                errors.append(f"{address}: {_reason(error)}")
        logger.warning(
            "[%s] %s:%d unreachable (%s)",
            _box_key.get(), host, port, "; ".join(errors),
        )  # fmt: skip
        return HTTPStatus.BAD_GATEWAY

    async def forward(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        host: str,
        port: int,
    ) -> None:
        """Relay a redirected connection to *host*:*port*, then close it. The
        client didn't ask a proxy, so failures reset its connection."""
        try:
            if self.upstream is not None:
                remote = await self._tunnel(self.upstream, host, port)
            else:
                remote = await self._dial(host, port)
            if isinstance(remote, HTTPStatus):
                sock = writer.get_extra_info("socket")
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _RESET)
                writer.transport.abort()
                return
            await _splice((reader, writer), remote, f"{host}:{port}")
        except OSError:
            pass  # a reset or timeout, as in handle()
        except Exception:
            logger.exception("[%s] proxy error", _box_key.get())
        finally:
            writer.close()

    async def _tunnel(
        self, upstream: tuple[str, int], host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | HTTPStatus:
        """Open a ``CONNECT`` tunnel to *host*:*port* through the *upstream*
        proxy; return the error on failure."""
        target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        try:
            remote = await asyncio.wait_for(
                asyncio.open_connection(*upstream), _CONNECT_TIMEOUT
            )
        except OSError as error:
            logger.warning("[%s] upstream proxy: %s", _box_key.get(), _reason(error))
            return HTTPStatus.BAD_GATEWAY
        try:
            remote[1].write(
                f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode()
            )
            head = await self._head(remote[0])
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
            head = b""
        status = head.partition(b"\r\n")[0].decode("latin-1")
        if status.split(" ")[1:2] != ["200"]:
            logger.warning(
                "[%s] upstream proxy refused %s: %r",
                _box_key.get(), target, status or "no reply",
            )  # fmt: skip
            remote[1].transport.abort()
            return HTTPStatus.BAD_GATEWAY
        return remote

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, code: int, reason: str) -> None:
        writer.write(
            f"HTTP/1.1 {code} {reason}\r\nContent-Length: 0\r\n"
            "Connection: close\r\n\r\n".encode()
        )
        await writer.drain()


_SO_ORIGINAL_DST = 80  # from linux/netfilter_ipv4.h; not in the socket module


def original_destination(sock: socket.socket) -> tuple[str, int]:
    """Return the address a redirected IPv4 connection was sent to."""
    raw = sock.getsockopt(socket.SOL_IP, _SO_ORIGINAL_DST, 16)  # a sockaddr_in
    port, address = struct.unpack("!2xH4s8x", raw)
    return socket.inet_ntoa(address), port


_DNS_A, _DNS_IN = 1, 1
_NOERROR, _SERVFAIL, _NXDOMAIN, _NOTIMP = 0, 2, 3, 4
_DNS_TTL = 60  # seconds; a name keeps its address while the service runs
# Reserved for benchmarking (RFC 2544), so not anyone's real address.
_FAKE_NETWORK = ipaddress.IPv4Network("198.18.0.0/15")


class FakeDns:
    """DNS server for transparent mode: answers each name with an address from
    *network* that stands for it, and maps the address back.

    Answers only ``A`` queries for IPv4 addresses; other types of an existing
    name get an empty answer, so clients use IPv4. With *check* (no upstream
    proxy), names that don't resolve on the worker get ``NXDOMAIN``; behind an
    upstream proxy the worker may not resolve names at all, so every name
    gets an address and an unknown one fails when connecting. Once the
    addresses run out, the oldest names lose theirs.
    """

    def __init__(
        self,
        check: bool = True,
        network: ipaddress.IPv4Network = _FAKE_NETWORK,
    ) -> None:
        self.check = check
        self.network = network
        self._addresses: dict[str, str] = {}  # name -> address, oldest first
        self._names: dict[str, str] = {}  # address -> name
        self._next = 1  # offset in *network*; skips the network address

    def name(self, address: str) -> str | None:
        """The name *address* stands for, if it is one of this server's."""
        return self._names.get(address)

    def owns(self, address: str) -> bool:
        return ipaddress.IPv4Address(address) in self.network

    def address(self, name: str) -> str:
        """The address standing for *name*, assigned on first use."""
        if (address := self._addresses.get(name)) is not None:
            return address
        if self._next >= self.network.num_addresses - 1:  # skips broadcast
            self._next = 1
        address = str(self.network.network_address + self._next)
        self._next += 1
        if (old := self._names.pop(address, None)) is not None:
            del self._addresses[old]
        self._addresses[name], self._names[address] = address, name
        return address

    async def answer(self, query: bytes) -> bytes | None:
        """Return the response to a DNS *query*, or ``None`` to ignore it."""
        if len(query) < 12:
            return None
        ident, flags, questions = struct.unpack("!HHH", query[:6])
        if flags & 0x8000:  # a response, not a query
            return None
        reply_flags = 0x8080 | (flags & 0x7900)  # QR, RA; opcode and RD copied
        try:
            if questions != 1 or flags & 0x7800:  # one standard query only
                raise ValueError
            name, end = _dns_name(query, 12)
            qtype, qclass = struct.unpack("!HH", query[end : end + 4])
        except (ValueError, IndexError, struct.error, UnicodeError):
            return struct.pack("!HHHHHH", ident, reply_flags | _NOTIMP, 0, 0, 0, 0)
        question = query[12 : end + 4]
        answers = b""
        rcode = _NOERROR if qclass == _DNS_IN else _NOTIMP
        if rcode == _NOERROR and self.check:
            rcode = await self._lookup(name)
        if rcode == _NOERROR and qtype == _DNS_A:
            address = socket.inet_aton(self.address(name))
            answers = b"\xc0\x0c" + struct.pack("!HHIH", _DNS_A, _DNS_IN, _DNS_TTL, 4)
            answers += address  # the name is a pointer to the question's
        header = struct.pack(
            "!HHHHHH", ident, reply_flags | rcode, 1, int(bool(answers)), 0, 0
        )
        return header + question + answers

    @staticmethod
    async def _lookup(name: str) -> int:
        """Look *name* up on the worker; return the DNS result code."""
        lookup = asyncio.get_running_loop().getaddrinfo(name, None)
        try:
            await asyncio.wait_for(lookup, _LOOKUP_TIMEOUT)
        except socket.gaierror as error:
            if error.errno in (socket.EAI_NONAME, getattr(socket, "EAI_NODATA", None)):
                return _NXDOMAIN
            return _SERVFAIL
        except (OSError, UnicodeError):  # includes the timeout
            return _SERVFAIL
        return _NOERROR


def _dns_name(message: bytes, offset: int) -> tuple[str, int]:
    """Parse the uncompressed name at *offset*; return it, lowercased, and the
    offset after it."""
    labels = []
    while length := message[offset]:
        if length > 63:  # a compression pointer: not used in questions
            raise ValueError("compressed name")
        labels.append(message[offset + 1 : offset + 1 + length].decode("ascii"))
        offset += 1 + length
    if not labels:
        raise ValueError("root name")
    return ".".join(labels).lower(), offset + 1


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


async def receive_sockets(
    pid: int, port: int, transparent: bool = False
) -> list[socket.socket]:
    """Run the namespace helper for *pid* and return the sockets it sends
    back: the proxy listener, then in *transparent* mode the redirect listener
    and the UDP and TCP DNS sockets."""
    parent, child = socket.socketpair()
    count = 4 if transparent else 1
    with parent:
        try:
            helper = [sys.executable, "-I", "-S", "-c", HELPER_SOURCE]
            args = [str(pid), str(child.fileno()), str(port)]
            if transparent:
                args += [str(TRANSPARENT_PORT), str(DNS_PORT)]
            code, _, err = await _run(
                helper + args, _HELPER_TIMEOUT, pass_fds=[child.fileno()]
            )
        finally:
            child.close()
        parent.setblocking(False)  # the helper has exited: its message is queued
        try:
            message, fds, flags, _ = socket.recv_fds(
                parent, 4096, count, socket.MSG_CMSG_CLOEXEC
            )
        except BlockingIOError:
            message, fds, flags = b"", [], 0
    sockets = [socket.socket(fileno=fd) for fd in fds]
    if flags & socket.MSG_CTRUNC or 0 < len(sockets) < count:
        for sock in sockets:
            sock.close()
        raise RuntimeError("could not receive the sockets (out of open files?)")
    if not sockets:
        detail = message.decode(errors="replace") or err.decode(errors="replace")
        raise RuntimeError(detail.strip()[-500:] or f"helper exited with rc={code}")
    return sockets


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
class _Box:
    """An attached container: the task serving its sockets, and the tasks of
    its connections."""

    task: asyncio.Task[None]
    connections: set[asyncio.Task[None]]


class Service:
    """Serve the proxy port of every attached container from one event loop,
    and in *transparent* mode its redirected connections and DNS queries."""

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        proxy: ForwardProxy | None = None,
        transparent: bool = False,
    ):
        self.port = port
        self.proxy = proxy or ForwardProxy()
        self.transparent = transparent
        self.dns = FakeDns(check=self.proxy.upstream is None)
        self.boxes: dict[str, _Box] = {}
        self.connections = 0

    async def attach(self, key: str, pid: int | None = None) -> None:
        """Serve the proxy port in the network of the Apptainer instance named
        *key* (or of process *pid*, which may share the service's network:
        tests attach themselves), until :meth:`detach` or the process exits."""
        if key in self.boxes:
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
            sockets = await receive_sockets(pid, self.port, self.transparent)
        except BaseException:
            os.close(exited)
            raise
        if key in self.boxes:  # attached while the helper ran
            for sock in sockets:
                sock.close()
            os.close(exited)
            raise RuntimeError(f"{key!r} is already attached")
        loop = asyncio.get_running_loop()
        for sock in sockets:
            sock.setblocking(False)
        connections: set[asyncio.Task[None]] = set()
        task = loop.create_task(self._serve_box(key, sockets, connections))
        box = self.boxes[key] = _Box(task, connections)
        loop.add_reader(exited, self._exited, key, box)
        # A done callback, unlike a finally, also runs for a task cancelled
        # before it started.
        task.add_done_callback(
            functools.partial(self._release, key, box, sockets, exited)
        )
        logger.info("[%s] attached (pid %d)", key, pid)

    def detach(self, key: str) -> None:
        """Stop serving *key*: close its sockets and its open connections."""
        box = self.boxes.pop(key, None)
        if box is not None:
            logger.info("[%s] detached", key)
            box.task.cancel()

    def _exited(self, key: str, box: _Box) -> None:
        if self.boxes.get(key) is box:
            logger.info("[%s] process exited", key)
            self.detach(key)

    def _release(
        self,
        key: str,
        box: _Box,
        sockets: list[socket.socket],
        exited: int,
        task: asyncio.Task[None],
    ) -> None:
        task.get_loop().remove_reader(exited)
        os.close(exited)
        for sock in sockets:
            sock.close()
        for connection in box.connections:
            connection.cancel()
        if not task.cancelled() and self.boxes.get(key) is box:  # it failed
            logger.error("[%s] stopped serving: %r", key, task.exception())
            del self.boxes[key]

    async def _serve_box(
        self,
        key: str,
        sockets: list[socket.socket],
        connections: set[asyncio.Task[None]],
    ) -> None:
        """Serve a container's sockets (see :func:`receive_sockets`) until
        cancelled."""
        _box_key.set(key)  # connection tasks inherit it
        serving = [self._accept(key, sockets[0], connections, self._handle)]
        if len(sockets) > 1:
            redirected, dns_udp, dns_tcp = sockets[1:]
            serving += [
                self._accept(key, redirected, connections, self._handle_redirected),
                self._serve_dns(dns_udp, connections),
                self._accept(key, dns_tcp, connections, self._handle_dns),
            ]
        await asyncio.gather(*serving)

    async def _accept(
        self,
        key: str,
        listener: socket.socket,
        connections: set[asyncio.Task[None]],
        handler: Callable[[socket.socket], Coroutine[Any, Any, None]],
    ) -> None:
        """Accept connections on *listener* and serve each with *handler*,
        until cancelled."""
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
            task = loop.create_task(handler(conn))
            connections.add(task)
            task.add_done_callback(connections.discard)

    async def _handle(self, conn: socket.socket) -> None:
        reader, writer = await asyncio.open_connection(sock=conn)
        await self.proxy.handle(reader, writer)

    async def _handle_redirected(self, conn: socket.socket) -> None:
        """Serve a connection the container's rules redirected here."""
        try:
            address, port = original_destination(conn)
        except OSError as error:  # e.g. connected to the port directly
            logger.warning("[%s] no original destination: %s", _box_key.get(), error)
            conn.close()
            return
        host = self.dns.name(address) if self.dns.owns(address) else address
        reader, writer = await asyncio.open_connection(sock=conn)
        if host is None:  # an address that no longer stands for a name
            logger.warning("[%s] %s: unknown address", _box_key.get(), address)
            writer.get_extra_info("socket").setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, _RESET
            )
            writer.transport.abort()
            return
        await self.proxy.forward(reader, writer, host, port)

    async def _serve_dns(
        self, sock: socket.socket, connections: set[asyncio.Task[None]]
    ) -> None:
        """Answer DNS queries on a UDP socket until cancelled."""
        loop = asyncio.get_running_loop()

        async def reply(query: bytes, peer: Any) -> None:
            if (response := await self.dns.answer(query)) is not None:
                await loop.sock_sendto(sock, response, peer)

        while True:
            try:
                query, peer = await loop.sock_recvfrom(sock, 4096)
            except OSError as error:  # e.g. an ICMP error from an earlier reply
                logger.debug("[%s] DNS receive: %s", _box_key.get(), error)
                continue
            # Lookups can take a while: answer each query in its own task.
            task = loop.create_task(reply(query, peer))
            connections.add(task)
            task.add_done_callback(connections.discard)

    async def _handle_dns(self, conn: socket.socket) -> None:
        """Answer DNS queries over TCP (length-prefixed) until the client closes."""
        reader, writer = await asyncio.open_connection(sock=conn)
        try:
            while True:
                (length,) = struct.unpack("!H", await reader.readexactly(2))
                query = await asyncio.wait_for(
                    reader.readexactly(length), _HEAD_TIMEOUT
                )
                if (response := await self.dns.answer(query)) is None:
                    break
                writer.write(struct.pack("!H", len(response)) + response)
                await writer.drain()
        except (asyncio.IncompleteReadError, OSError):
            pass  # the client closed, reset or stalled
        finally:
            writer.close()

    async def command(self, line: str) -> str:
        """Execute one control command and return the reply."""
        words = line.split()
        try:
            if words[:1] == ["attach"] and len(words) == 2:
                await self.attach(words[1])
            elif words[:1] == ["detach"] and len(words) == 2:
                self.detach(words[1])
            elif words == ["stats"]:
                active = sum(len(box.connections) for box in self.boxes.values())
                return (
                    f"ok containers={len(self.boxes)} active={active} "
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
    serve.add_argument(
        "--transparent",
        action="store_true",
        help="also redirect traffic of clients that ignore the proxy variables",
    )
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
        "serving port %d, upstream %s, transparent %s, open-file limit %d",
        args.port, args.upstream, args.transparent, files,
    )  # fmt: skip
    proxy = ForwardProxy(upstream=args.upstream)
    asyncio.run(Service(args.port, proxy, args.transparent).serve(args.control))
    return 0


if __name__ == "__main__":
    sys.exit(main())
