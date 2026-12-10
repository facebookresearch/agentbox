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

"""The :class:`PrivateNetwork` class; see ``README.md`` in this directory."""

from __future__ import annotations

import asyncio
import dataclasses
import os
import shlex
import time
from typing import Any

from agentbox import ApptainerOptions, Container, Machine, Popen

SERVICE_SOURCE = os.path.join(os.path.dirname(__file__), "netshim_service.py")

# Destinations reached directly inside the container, never through the proxy.
_NO_PROXY_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0")
_START_TIMEOUT = 30.0  # seconds for the service to come up


class PrivateNetwork:
    """Runs the private-network service on one worker and wires its containers
    to it; see the README in this directory.

    Args:
        machine: The worker whose containers get private networks.
        python: Python 3.12+ interpreter on the worker host, for the service.
        port: Proxy port inside each container.
        upstream: ``host:port`` of a plain-HTTP proxy (no credentials) to send
            all traffic through instead of connecting from the worker, e.g.
            when the worker reaches the internet only through one. It replaces
            the built-in egress rules.
        transparent: Also give a way out to clients that ignore the proxy
            variables: redirect each container's outgoing TCP and DNS to the
            service (see the README). Needs ``ip`` and ``nft`` on the worker
            host, and takes ports 3129 and 3053 in each container.
    """

    def __init__(
        self,
        machine: Machine,
        *,
        python: str = "python3",
        port: int = 3128,
        upstream: str | None = None,
        transparent: bool = False,
    ) -> None:
        self._machine = machine
        self._python = python
        self._port = port
        self._upstream = upstream
        self._transparent = transparent
        self._dir: str | None = None
        self._log: str | None = None
        self._service: Popen | None = None
        self._stopping: asyncio.Task[None] | None = None

    @property
    def log_path(self) -> str:
        """The service's log on the worker; kept after :meth:`stop`."""
        if self._log is None:
            raise RuntimeError("PrivateNetwork not started; call start() first")
        return self._log

    def _paths(self) -> tuple[str, str]:
        if self._dir is None:
            raise RuntimeError("PrivateNetwork not started; call start() first")
        return (
            os.path.join(self._dir, "netshim_service.py"),
            os.path.join(self._dir, "control.sock"),
        )

    def _call_cmd(self, *words: str) -> list[str]:
        script, control = self._paths()
        return [self._python, script, "call", control, *words]

    # Lifecycle

    def start(self) -> None:
        """Upload and start the service on the worker.

        Raises:
            RuntimeError: The service did not come up; the message includes its
                log.
        """
        if self._service is not None:
            return
        try:
            # A fixed short base: Unix socket paths are limited to ~108 bytes,
            # and the worker's TMPDIR can be long.
            self._dir = self._machine.run(
                ["mktemp", "-d", "-p", "/tmp", "agentbox-netshim-XXXXXX"], check=True
            ).stdout.strip()
            self._log = f"{self._dir}.log"
            script, control = self._paths()
            self._machine.upload(SERVICE_SOURCE, script)
            cmd = [self._python, script, "serve", control, "--port", str(self._port)]
            if self._upstream is not None:
                cmd += ["--upstream", self._upstream]
            if self._transparent:
                cmd.append("--transparent")
            # Log to a file: nothing reads the spawned process's pipes.
            log = shlex.quote(self.log_path)
            self._service = self._machine.spawn(
                ["sh", "-c", f"exec {shlex.join(cmd)} >{log} 2>&1"]
            )
            deadline = time.monotonic() + _START_TIMEOUT
            while self._machine.run(["test", "-S", control]).returncode != 0:
                if self._service.poll() is not None or time.monotonic() > deadline:
                    tail = self._machine.run(["tail", "-c", "2000", self.log_path])
                    raise RuntimeError(
                        f"private network service did not start: {tail.stdout}"
                    )
                time.sleep(0.2)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Stop the service (attached containers lose their network) and remove
        its files from the worker, except its log; safe to call more than
        once."""
        service, self._service = self._service, None
        if service is not None:
            service.terminate()
            try:
                service.wait(timeout=10)
            except Exception:
                service.kill()
        directory, self._dir = self._dir, None
        if directory is not None:
            self._machine.run(["rm", "-rf", directory])

    async def astart(self) -> None:
        """Async counterpart of :meth:`start`."""
        starting = asyncio.ensure_future(asyncio.to_thread(self.start))
        try:
            await asyncio.shield(starting)
        except asyncio.CancelledError:
            # The thread can't be cancelled: stop once it is done, even if this
            # is cancelled again.
            self._stopping = asyncio.ensure_future(self._stop_after(starting))
            await asyncio.shield(self._stopping)
            raise

    async def _stop_after(self, starting: asyncio.Future[None]) -> None:
        await asyncio.wait([starting])
        if not starting.cancelled():
            starting.exception()  # retrieved: a failed start already cleaned up
        await self.astop()

    async def astop(self) -> None:
        """Async counterpart of :meth:`stop`."""
        await asyncio.to_thread(self.stop)

    def __enter__(self) -> PrivateNetwork:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    async def __aenter__(self) -> PrivateNetwork:
        await self.astart()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.astop()

    # Container wiring

    def container_options(
        self, options: ApptainerOptions | None = None
    ) -> ApptainerOptions:
        """Return *options* (default ``ApptainerOptions(fakeroot=True)``) with
        a loopback-only network namespace.

        Raises:
            ValueError: *options* sets neither ``fakeroot`` nor ``userns``, or
                sets another network.
        """
        options = options or ApptainerOptions(fakeroot=True)
        if not (options.fakeroot or options.userns):
            raise ValueError(
                "private networks need the container in its own user namespace: "
                "set fakeroot=True or userns=True"
            )
        if options.network not in (None, "none"):
            raise ValueError(f"options already set network={options.network!r}")
        return dataclasses.replace(options, network="none")

    def container_env(self, env: dict[str, str] | None = None) -> dict[str, str]:
        """Return a copy of *env* with the proxy variables pointing at this
        network's proxy (replacing any in *env*: chain to your own with
        ``upstream=``) and the loopback names added to ``NO_PROXY``. Other
        ``NO_PROXY`` entries stay, but are reachable only if they resolve to the
        container's loopback."""
        merged = dict(env or {})
        url = f"http://127.0.0.1:{self._port}"
        hosts = [
            host.strip()
            for key in ("NO_PROXY", "no_proxy")
            for host in merged.get(key, "").split(",")
            if host.strip()
        ]
        no_proxy = ",".join(dict.fromkeys([*hosts, *_NO_PROXY_HOSTS]))
        for key in ("HTTP_PROXY", "HTTPS_PROXY"):
            merged[key] = merged[key.lower()] = url
        merged["NO_PROXY"] = merged["no_proxy"] = no_proxy
        return merged

    def _check(self, result: Any, what: str) -> str:
        if result.returncode == 0:
            return str(result.stdout)
        if self._service is not None and self._service.poll() is not None:
            raise RuntimeError(
                f"private network service exited with {self._service.poll()}; "
                f"see {self.log_path} on the worker"
            )
        detail = (result.stdout or result.stderr or "").strip()
        raise RuntimeError(
            f"private network {what} failed: {detail.removeprefix('error: ')}"
        )

    def attach(self, container: Container) -> None:
        """Serve the proxy port inside a started *container*, until
        :meth:`detach` or the container stops. In transparent mode, also
        redirect its traffic: attach before running anything that needs the
        network.

        Raises:
            RuntimeError: The service is not running or could not attach it;
                the message says why.
        """
        cmd = self._call_cmd("attach", container.instance_name)
        self._check(self._machine.run(cmd), "attach")

    def detach(self, container: Container) -> None:
        """Stop serving *container* and close its connections; safe to call
        more than once."""
        if self._dir is not None:
            self._machine.run(self._call_cmd("detach", container.instance_name))

    async def aattach(self, container: Container) -> None:
        """Async counterpart of :meth:`attach`."""
        cmd = self._call_cmd("attach", container.instance_name)
        self._check(await self._machine.arun(cmd), "attach")

    async def adetach(self, container: Container) -> None:
        """Async counterpart of :meth:`detach`."""
        if self._dir is not None:
            await self._machine.arun(self._call_cmd("detach", container.instance_name))

    def stats(self) -> dict[str, int]:
        """Return the service's counters, for diagnostics: attached
        ``containers``, open connections (``active``) and all ``connections``
        so far."""
        reply = self._check(self._machine.run(self._call_cmd("stats")), "stats")
        return {k: int(v) for k, v in (w.split("=") for w in reply.split()[1:])}
