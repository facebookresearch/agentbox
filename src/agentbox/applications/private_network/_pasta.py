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

"""Prototype: private networks with direct connectivity from pasta.

Containers still start with ``network="none"`` (their own namespace), but each
gets a pasta process (https://passt.top, rootless Podman's default network) on
the worker that gives it a network interface, routes and DNS, translated to
the worker's sockets. Unlike the proxy (:class:`PrivateNetwork`), any client
and protocol works, including ones that ignore ``HTTP(S)_PROXY`` such as
Verifiers' in-box relay. pasta runs with:

* a private address (``10.0.2.15/24``, gateway ``10.0.2.2``) instead of a copy
  of the worker's, so the container reaches the worker's own addresses;
* no port forwarding either way (``-t/-u/-T/-U none``) and no gateway mapping
  (``--no-map-gw``), so the worker's loopback services stay out of reach.

``proxy=True`` also serves :class:`PrivateNetwork`'s proxy in each container and
sets ``HTTP(S)_PROXY``, for sites whose egress refuses pasta's connections:
proxy-aware tools then reach the internet through it, everything else goes
direct.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from typing import Any

from agentbox import ApptainerOptions, Container, Machine, Popen
from agentbox.applications.private_network._network import PrivateNetwork

_ADDRESS, _PREFIX, _GATEWAY = "10.0.2.15", "24", "10.0.2.2"
_READY_TIMEOUT = 15.0  # seconds for pasta to configure the container's network


class PastaNetwork:
    """Gives each container on one worker its own network namespace, connected
    by a pasta process on the worker. Same wiring as :class:`PrivateNetwork`:
    ``container_options``, ``container_env``, ``attach``/``detach``.

    Args:
        machine: The worker whose containers get networks.
        pasta: The pasta binary on the worker.
        proxy: Also give containers :class:`PrivateNetwork`'s proxy (and
            ``HTTP(S)_PROXY``), for sites whose egress refuses pasta.
        python: Python 3.12+ on the worker, for the proxy.
    """

    def __init__(
        self,
        machine: Machine,
        *,
        pasta: str = "pasta",
        proxy: bool = False,
        python: str = "python3",
    ) -> None:
        self._machine = machine
        self._pasta = pasta
        self._proxy = PrivateNetwork(machine, python=python) if proxy else None
        self._processes: dict[str, Popen] = {}

    # Lifecycle

    def start(self) -> None:
        """Check pasta is on the worker; start the proxy if asked for."""
        found = self._machine.run(["sh", "-c", f'command -v "{self._pasta}"'])
        if found.returncode != 0:
            raise RuntimeError(f"pasta ({self._pasta!r}) is not on the worker")
        if self._proxy is not None:
            self._proxy.start()

    def stop(self) -> None:
        """Stop every container's pasta and the proxy; safe to call twice."""
        for name in list(self._processes):
            self._stop_pasta(name)
        if self._proxy is not None:
            self._proxy.stop()

    async def astart(self) -> None:
        await asyncio.to_thread(self.start)

    async def astop(self) -> None:
        await asyncio.to_thread(self.stop)

    def __enter__(self) -> PastaNetwork:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    async def __aenter__(self) -> PastaNetwork:
        await self.astart()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.astop()

    # Container wiring

    def container_options(
        self, options: ApptainerOptions | None = None
    ) -> ApptainerOptions:
        """Return *options* (default ``ApptainerOptions(fakeroot=True)``) with
        an empty network namespace for pasta to connect."""
        options = options or ApptainerOptions(fakeroot=True)
        if not (options.fakeroot or options.userns):
            raise ValueError(
                "pasta joins the container's user namespace: set fakeroot=True "
                "or userns=True"
            )
        if options.network not in (None, "none"):
            raise ValueError(f"options already set network={options.network!r}")
        return dataclasses.replace(options, network="none")

    def container_env(self, env: dict[str, str] | None = None) -> dict[str, str]:
        """Return *env*, with the proxy variables when ``proxy=True``."""
        if self._proxy is not None:
            return self._proxy.container_env(env)
        return dict(env or {})

    def attach(self, container: Container) -> None:
        """Connect a started *container*: start its pasta, wait until its
        network is configured, and attach the proxy if asked for."""
        name = container.instance_name
        pid = self._instance_pid(name)
        self._processes[name] = self._machine.spawn(
            [
                self._pasta, "-f", "-q", "--config-net",
                "-a", _ADDRESS, "-n", _PREFIX, "-g", _GATEWAY, "--no-map-gw",
                "-t", "none", "-u", "none", "-T", "none", "-U", "none",
                "--userns", f"/proc/{pid}/ns/user",
                "--netns", f"/proc/{pid}/ns/net",
            ]
        )  # fmt: skip
        deadline = time.monotonic() + _READY_TIMEOUT
        route = ["grep", "-q", "^[^\t]*\t00000000\t", f"/proc/{pid}/net/route"]
        while self._machine.run(route).returncode != 0:  # no default route yet
            if self._processes[name].poll() is not None or time.monotonic() > deadline:
                self._stop_pasta(name)
                raise RuntimeError(f"pasta did not configure {name}'s network")
            time.sleep(0.1)
        if self._proxy is not None:
            self._proxy.attach(container)

    def detach(self, container: Container) -> None:
        """Disconnect *container*; safe to call twice. (pasta also exits by
        itself when the container stops.)"""
        if self._proxy is not None:
            self._proxy.detach(container)
        self._stop_pasta(container.instance_name)

    async def aattach(self, container: Container) -> None:
        await asyncio.to_thread(self.attach, container)

    async def adetach(self, container: Container) -> None:
        await asyncio.to_thread(self.detach, container)

    def _instance_pid(self, name: str) -> int:
        listing = self._machine.run(
            ["apptainer", "instance", "list", "--json"], check=True
        ).stdout
        for row in json.loads(listing).get("instances") or []:
            if row.get("instance") == name and row.get("pid"):
                return int(row["pid"])
        raise RuntimeError(f"instance {name!r} is not running")

    def _stop_pasta(self, name: str) -> None:
        process: Any = self._processes.pop(name, None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except Exception:
                process.kill()
