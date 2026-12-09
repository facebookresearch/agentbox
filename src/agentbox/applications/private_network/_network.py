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

"""Private networks for AgentBox containers, built on AgentBox's public API.

Containers on one worker normally share its network: two of them binding the
same port collide, and one can reach another's servers on ``localhost``.
:class:`PrivateNetwork` gives each container its own network namespace with
internet access through a forward proxy on the worker host::

    with PrivateNetwork(machine) as net:
        with net.container(image, options=ApptainerOptions(fakeroot=True)) as box:
            box.run(["pip", "install", "requests"])

How it works:

* Containers start with ``ApptainerOptions(network="none")``: a namespace with
  only loopback, so ports and ``localhost`` are private.
* :meth:`PrivateNetwork.start` uploads ``netshim_service.py`` to the worker
  and runs it there with :meth:`Machine.spawn`: one service per worker.
* :meth:`PrivateNetwork.attach` asks the service to bind
  ``127.0.0.1:<port>`` inside a started container's namespace. Connections
  to it are served by the service's forward proxy from the worker's network.
* The container's environment points ``HTTP(S)_PROXY`` at that port.

Limits: only proxy-aware clients get out; the container has no DNS (proxied
clients don't need it); there is no egress filtering yet (the hook is
``netshim_service.allow_destination``); Linux workers only; the container
needs its own user namespace (``fakeroot=True`` or ``userns=True``) so the
service can join its network namespace; the worker host needs ``python3``
3.12+.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
import shlex
import time
from typing import Any, AsyncIterator, Iterator

from agentbox import ApptainerOptions, Container, Machine, Popen

SERVICE_SOURCE = os.path.join(os.path.dirname(__file__), "netshim_service.py")

# Destinations reached directly inside the container, never through the proxy.
NO_PROXY_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0")


def proxy_env(port: int, no_proxy: str = "") -> dict[str, str]:
    """Environment pointing proxy-aware clients at ``127.0.0.1:port``.

    *no_proxy* is a caller-supplied ``no_proxy`` value to keep; the loopback
    names in :data:`NO_PROXY_HOSTS` are added to it.
    """
    url = f"http://127.0.0.1:{port}"
    hosts = [h.strip() for h in no_proxy.split(",") if h.strip()]
    hosts += [h for h in NO_PROXY_HOSTS if h not in hosts]
    keep = ",".join(hosts)
    return {
        "HTTP_PROXY": url,
        "HTTPS_PROXY": url,
        "http_proxy": url,
        "https_proxy": url,
        "NO_PROXY": keep,
        "no_proxy": keep,
    }


class PrivateNetwork:
    """Per-worker service giving containers private networks with proxied egress.

    Args:
        machine: The worker whose containers get private networks.
        python: Python 3.12+ interpreter on the worker host for the service.
        port: Proxy port inside each container namespace.
        upstream: ``host:port`` of an existing forward proxy reachable from
            the worker; ``None`` uses the service's built-in proxy.
        start_timeout: Seconds to wait for the service to come up.
    """

    def __init__(
        self,
        machine: Machine,
        *,
        python: str = "python3",
        port: int = 3128,
        upstream: str | None = None,
        start_timeout: float = 30.0,
    ) -> None:
        self._machine = machine
        self._python = python
        self._port = port
        self._upstream = upstream
        self._start_timeout = start_timeout
        self._dir: str | None = None
        self._service: Popen | None = None

    @property
    def port(self) -> int:
        return self._port

    def _paths(self) -> tuple[str, str]:
        if self._dir is None:
            raise RuntimeError("PrivateNetwork not started; call start() first")
        return (
            os.path.join(self._dir, "netshim_service.py"),
            os.path.join(self._dir, "control.sock"),
        )

    def _serve_cmd(self) -> list[str]:
        script, control = self._paths()
        cmd = [self._python, script, "serve", control, "--port", str(self._port)]
        if self._upstream is not None:
            cmd += ["--upstream", self._upstream]
        # Keep the service quiet on the spawned pipes; log to a file instead.
        log = os.path.join(os.path.dirname(control), "service.log")
        return ["sh", "-c", f"exec {shlex.join(cmd)} >{shlex.quote(log)} 2>&1"]

    def _call_cmd(self, *words: str) -> list[str]:
        script, control = self._paths()
        return [self._python, script, "call", control, *words]

    # Lifecycle

    def start(self) -> PrivateNetwork:
        """Upload and start the service on the worker; return ``self``."""
        if self._service is not None:
            return self
        # A fixed short base: Unix socket paths are limited to ~108 bytes, and
        # the worker's TMPDIR can be long.
        self._dir = self._machine.run(
            ["mktemp", "-d", "-p", "/tmp", "agentbox-netshim-XXXXXX"], check=True
        ).stdout.strip()
        script, control = self._paths()
        self._machine.upload(SERVICE_SOURCE, script)
        self._service = self._machine.spawn(self._serve_cmd())
        deadline = time.monotonic() + self._start_timeout
        while self._machine.run(["test", "-S", control]).returncode != 0:
            if self._service.poll() is not None or time.monotonic() > deadline:
                log = self._machine.run(
                    ["tail", "-c", "2000", os.path.join(self._dir, "service.log")]
                ).stdout
                self.close()
                raise RuntimeError(f"private network service did not start: {log}")
            time.sleep(0.2)
        return self

    def close(self) -> None:
        """Stop the service and remove its files from the worker."""
        service, self._service = self._service, None
        if service is not None and service.poll() is None:
            service.terminate()
            try:
                service.wait(timeout=10)
            except Exception:
                service.kill()
        directory, self._dir = self._dir, None
        if directory is not None:
            remove = "import shutil, sys; shutil.rmtree(sys.argv[1], True)"
            self._machine.run([self._python, "-c", remove, directory])

    def __enter__(self) -> PrivateNetwork:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> PrivateNetwork:
        return await asyncio.to_thread(self.start)

    async def __aexit__(self, *exc: object) -> None:
        await asyncio.to_thread(self.close)

    # Container wiring

    def container_options(
        self, options: ApptainerOptions | None = None
    ) -> ApptainerOptions:
        """Return *options* with a loopback-only network namespace."""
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
        """Return *env* plus the proxy variables; the caller's values win."""
        merged = dict(env or {})
        user_no_proxy = merged.get("no_proxy", merged.get("NO_PROXY", ""))
        for key, value in proxy_env(self._port, user_no_proxy).items():
            if key.lower() == "no_proxy" or key not in merged:
                merged[key] = value
        return merged

    def _check(self, result: Any, what: str) -> None:
        if result.returncode != 0:
            detail = (result.stdout or result.stderr or "").strip()
            raise RuntimeError(f"private network {what} failed: {detail}")

    def _open_cmd(self, container: Container) -> list[str]:
        name = container.instance_name  # the key to close it by, and the instance
        return self._call_cmd("open", name, name)

    def attach(self, container: Container) -> None:
        """Serve the proxy port inside a started *container*."""
        self._check(self._machine.run(self._open_cmd(container)), "attach")

    def detach(self, container: Container) -> None:
        """Stop serving *container*; safe to call more than once."""
        if self._dir is not None:
            self._machine.run(self._call_cmd("close", container.instance_name))

    async def aattach(self, container: Container) -> None:
        """Async counterpart of :meth:`attach`."""
        self._check(await self._machine.arun(self._open_cmd(container)), "attach")

    async def adetach(self, container: Container) -> None:
        """Async counterpart of :meth:`detach`."""
        if self._dir is not None:
            await self._machine.arun(self._call_cmd("close", container.instance_name))

    def stats(self) -> str:
        """Service counters, for diagnostics."""
        return self._machine.run(self._call_cmd("stats")).stdout.strip()

    @contextlib.contextmanager
    def container(
        self,
        image: str,
        *,
        options: ApptainerOptions | None = None,
        env: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Iterator[Container]:
        """Start a :class:`Container` with a private network; stop it on exit."""
        box = Container(
            self._machine,
            image,
            options=self.container_options(options),
            env=self.container_env(env),
            **kwargs,
        )
        box.start()
        try:
            self.attach(box)
            yield box
        finally:
            try:
                self.detach(box)
            finally:
                box.stop()

    @contextlib.asynccontextmanager
    async def acontainer(
        self,
        image: str,
        *,
        options: ApptainerOptions | None = None,
        env: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Container]:
        """Async counterpart of :meth:`container`."""
        box = Container(
            self._machine,
            image,
            options=self.container_options(options),
            env=self.container_env(env),
            **kwargs,
        )
        await box.astart()
        try:
            await self.aattach(box)
            yield box
        finally:
            try:
                await self.adetach(box)
            finally:
                await box.astop()
