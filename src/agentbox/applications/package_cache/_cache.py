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


"""A per-host package cache for the containers on a host."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import sys
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentbox.actors.machine import Machine
    from agentbox.remote.subprocess import Popen

# Run with the host's Python: is the service up and is it ours? (No proxies.)
_CHECK = """
import json, sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
reply = json.load(opener.open(sys.argv[1], timeout=5))
sys.exit(0 if reply.get("service") == "agentbox-package-cache" else 1)
"""


class PackageCache:
    """A pip and uv package cache on one host, for the containers on it.

    Each container on a host downloads the same packages (e.g. an agent
    harness's dependencies) through the same network; a cache on the host
    downloads each file once and serves the host's containers from disk. The
    service is proxpi (a PyPI caching proxy) plus a pass-through cache for uv's
    Python downloads; see ``_server.py``. It needs ``agentbox[package-cache]``
    installed for the host's *python*.

    Use one per host::

        async with PackageCache(machine) as cache:
            env = cache.container_env(env)  # pip and uv in the container use it

    Containers reach it at the host's address, directly or through a private
    network's proxy. Its files stay in *cache_dir* after :meth:`close`, so
    later caches on the host start warm.

    Args:
        machine: The host.
        python: Python on the host with ``agentbox[package-cache]``; default:
            this process's interpreter (e.g. a venv on shared storage).
        port: Port the cache listens on, on all of the host's addresses.
        host: Address containers reach the host at; default: the host's
            first IPv4 address (``hostname -I``).
        cache_dir: Node-local directory for the cached files and the log.
        max_size_gb: Size limit of the cached package files (least frequently
            used are evicted).
        download_timeout: Seconds a request for a file being downloaded waits
            for it before it is redirected to the upstream file.
        threads: Requests served at once (waiting ones hold a thread).
        index_url: Upstream package index; default: PyPI.
        start_timeout: Seconds to wait for the service to come up.
    """

    def __init__(
        self,
        machine: Machine,
        *,
        python: str = sys.executable,
        port: int = 3141,
        host: str | None = None,
        cache_dir: str = "/tmp/agentbox-package-cache",
        max_size_gb: float = 100.0,
        download_timeout: float = 600.0,
        threads: int = 128,
        index_url: str | None = None,
        start_timeout: float = 120.0,
    ) -> None:
        self._machine = machine
        self._python = python
        self._port = port
        self._host = host
        self._cache_dir = cache_dir
        self._max_size_gb = max_size_gb
        self._download_timeout = download_timeout
        self._threads = threads
        self._index_url = index_url
        self._start_timeout = start_timeout
        self._service: Popen | None = None

    @property
    def url(self) -> str:
        """The cache's base URL, as containers reach it."""
        if self._host is None:
            raise RuntimeError("PackageCache not started; call start() first")
        return f"http://{self._host}:{self._port}"

    def container_env(self, env: dict[str, str] | None = None) -> dict[str, str]:
        """Return *env* plus the variables that point pip and uv at the cache.

        *env*'s own values win.
        """
        host = self.url.removeprefix("http://").rsplit(":", 1)[0]
        return {
            "UV_DEFAULT_INDEX": f"{self.url}/index/",
            "PIP_INDEX_URL": f"{self.url}/index/",
            "PIP_TRUSTED_HOST": host,  # pip refuses a plain-HTTP index otherwise
            "UV_PYTHON_INSTALL_MIRROR": f"{self.url}/python",
            **(env or {}),
        }

    # Lifecycle

    def start(self) -> PackageCache:
        """Start the cache on the host; return ``self``."""
        if self._service is not None:
            return self
        if self._host is None:
            self._host = self._first_ipv4()
        self._machine.run(["mkdir", "-p", self._cache_dir], check=True)
        log = os.path.join(self._cache_dir, f"server-{self._port}.log")
        cmd = [
            self._python, "-m", "gunicorn",
            "--workers", "1",  # proxpi's cache lives in memory
            "--threads", str(self._threads),
            "--timeout", str(int(self._download_timeout) + 60),
            "--bind", f"0.0.0.0:{self._port}",
            "agentbox.applications.package_cache._server:app",
        ]  # fmt: skip
        env = {
            "PROXPI_CACHE_DIR": self._cache_dir,
            "PROXPI_CACHE_SIZE": str(int(self._max_size_gb * 1024**3)),
            "PROXPI_DOWNLOAD_TIMEOUT": str(self._download_timeout),
        }
        if self._index_url is not None:
            env["PROXPI_INDEX_URL"] = self._index_url
        self._service = self._machine.spawn(
            ["sh", "-c", f"exec {shlex.join(cmd)} >>{shlex.quote(log)} 2>&1"],
            env=env,
        )
        check = [
            self._python, "-c", _CHECK, f"http://127.0.0.1:{self._port}/agentbox"
        ]  # fmt: skip
        deadline = time.monotonic() + self._start_timeout
        while self._machine.run(check).returncode != 0:
            if self._service.poll() is not None or time.monotonic() > deadline:
                tail = self._machine.run(["tail", "-c", "2000", log]).stdout
                self.close()
                raise RuntimeError(f"package cache did not start: {tail}")
            time.sleep(0.5)
        return self

    def _first_ipv4(self) -> str:
        addresses = self._machine.run(["hostname", "-I"], check=True).stdout.split()
        for address in addresses:
            if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", address) and not address.startswith(
                "127."
            ):
                return address
        raise RuntimeError(f"no IPv4 address for the host in {addresses}; pass host=")

    def close(self) -> None:
        """Stop the service (its cached files stay)."""
        service, self._service = self._service, None
        if service is not None and service.poll() is None:
            service.terminate()
            try:
                service.wait(timeout=10)
            except Exception:
                service.kill()

    def __enter__(self) -> PackageCache:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> PackageCache:
        return await asyncio.to_thread(self.start)

    async def __aexit__(self, *exc: object) -> None:
        await asyncio.to_thread(self.close)
