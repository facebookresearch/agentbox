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

"""Tests for the package cache: its host lifecycle (stand-in Machine) and its
server (proxpi plus the per-file lock and Python downloads) against a local
fake upstream. The server tests need proxpi (skipped without it)."""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import importlib
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agentbox.applications.package_cache import PackageCache


@dataclasses.dataclass
class Result:
    returncode: int = 0
    stdout: str = ""


class FakeService:
    def __init__(self, exit_code: int | None = None) -> None:
        self.exit_code = exit_code
        self.terminated = False

    def poll(self) -> int | None:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        self.exit_code = -15

    def wait(self, timeout: float | None = None) -> int:
        return self.exit_code or 0

    def kill(self) -> None:
        self.exit_code = -9


class FakeMachine:
    def __init__(self, *, up_after: int = 1, exits: bool = False) -> None:
        self.commands: list[list[str]] = []
        self.spawned: list[tuple[list[str], dict[str, str]]] = []
        self.checks = 0
        self.up_after = up_after
        self.service = FakeService(1 if exits else None)

    def run(self, cmd: list[str], check: bool = False, **kwargs: Any) -> Result:
        self.commands.append(cmd)
        if cmd == ["hostname", "-I"]:
            return Result(stdout="fe80::1 127.0.1.1 10.0.0.5 172.17.0.1\n")
        if cmd[:2] == ["tail", "-c"]:
            return Result(stdout="Address already in use")
        if "-c" in cmd and "agentbox-package-cache" in cmd[cmd.index("-c") + 1]:
            self.checks += 1
            return Result(0 if self.checks >= self.up_after else 1)
        return Result()

    def spawn(
        self, cmd: list[str], env: dict[str, str] | None = None, **kw: Any
    ) -> FakeService:
        self.spawned.append((cmd, dict(env or {})))
        return self.service


def test_lifecycle_and_container_env() -> None:
    machine = FakeMachine(up_after=3)
    cache = PackageCache(machine, python="/venv/bin/python", cache_dir="/tmp/pc")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not started"):
        cache.container_env()
    cache.start()
    assert cache.url == "http://10.0.0.5:3141"
    ((cmd, env),) = machine.spawned
    assert "--bind 0.0.0.0:3141" in cmd[-1] and "package_cache._server:app" in cmd[-1]
    assert "--workers 1" in cmd[-1] and cmd[-1].startswith(
        "exec /venv/bin/python -m gunicorn"
    )
    assert (
        env["PROXPI_CACHE_DIR"] == "/tmp/pc"
        and env["PROXPI_DOWNLOAD_TIMEOUT"] == "600.0"
    )
    assert machine.checks == 3
    assert cache.container_env({"PIP_INDEX_URL": "mine", "A": "1"}) == {
        "UV_DEFAULT_INDEX": "http://10.0.0.5:3141/index/",
        "PIP_INDEX_URL": "mine",
        "PIP_TRUSTED_HOST": "10.0.0.5",
        "UV_PYTHON_INSTALL_MIRROR": "http://10.0.0.5:3141/python",
        "A": "1",
    }
    cache.close()
    assert machine.service.terminated
    cache.close()  # idempotent


def test_start_failure_reports_the_log() -> None:
    machine = FakeMachine(up_after=10**9, exits=True)
    cache = PackageCache(machine, host="h1", port=4000)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="Address already in use"):
        cache.start()
    assert cache.url == "http://h1:4000" and ["hostname", "-I"] not in machine.commands


# The server against a fake upstream (an index, its files, Python downloads).

WHEEL = b"wheel bytes " * 1000
SHA = hashlib.sha256(WHEEL).hexdigest()
PYTHON = b"python build " * 1000


class Upstream(http.server.ThreadingHTTPServer):
    hits: Counter[str]


class UpstreamHandler(http.server.BaseHTTPRequestHandler):
    server: Upstream

    def log_message(self, *args: Any) -> None:
        pass

    def _body(self) -> tuple[int, bytes, str]:
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        if self.path == "/simple/":
            return (
                200,
                b'<html><body><a href="demo/">demo</a> <a href="flaky/">flaky</a>'
                b"</body></html>",
                "text/html",
            )
        if self.path == "/simple/demo/":
            link = f'<a href="{base}/files/demo-1.0-py3-none-any.whl#sha256={SHA}">demo-1.0-py3-none-any.whl</a>'
            return 200, f"<html><body>{link}</body></html>".encode(), "text/html"
        if self.path == "/simple/flaky/":
            link = f'<a href="{base}/files/flaky-1.0-py3-none-any.whl#sha256={SHA}">flaky-1.0-py3-none-any.whl</a>'
            return 200, f"<html><body>{link}</body></html>".encode(), "text/html"
        if self.path == "/files/demo-1.0-py3-none-any.whl":
            return 200, WHEEL, "application/octet-stream"
        if self.path == "/files/flaky-1.0-py3-none-any.whl":
            # The first download fails, as on a transient upstream error.
            if self.command == "GET" and self.server.hits[self.path] == 1:
                return 503, b"try again", "text/plain"
            return 200, WHEEL, "application/octet-stream"
        if self.path == "/python/20261201/cpython.tar.gz":
            return 200, PYTHON, "application/octet-stream"
        return 404, b"missing", "text/plain"

    def do_HEAD(self) -> None:
        status, body, kind = self._body()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()

    def do_GET(self) -> None:
        self.server.hits[self.path] += 1
        if self.path == "/python/20261201/truncated.tar.gz":  # the body stops early
            self.send_response(200)
            self.send_header("Content-Length", str(len(PYTHON)))
            self.end_headers()
            self.wfile.write(PYTHON[:100])
            return
        status, body, kind = self._body()
        if status == 200 and not self.path.startswith("/simple/"):
            time.sleep(0.3)  # slow enough for requests to overlap
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def served(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Any, Upstream]]:
    pytest.importorskip("proxpi")
    upstream = Upstream(("127.0.0.1", 0), UpstreamHandler)
    upstream.hits = Counter()
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{upstream.server_address[1]}"
    env = {
        "PROXPI_INDEX_URL": f"{base}/simple/",
        "PROXPI_CACHE_DIR": str(tmp_path_factory.mktemp("cache")),
        "PROXPI_DOWNLOAD_TIMEOUT": "30",
        "AGENTBOX_PYTHON_DOWNLOADS_URL": f"{base}/python",
    }
    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    for name in [
        n
        for n in sys.modules
        if n.startswith(("proxpi", "agentbox.applications.package_cache._server"))
    ]:
        del sys.modules[name]  # proxpi reads its configuration at import
    try:
        server = importlib.import_module("agentbox.applications.package_cache._server")
        yield server.app, upstream
    finally:
        upstream.shutdown()
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def get_all(app: Any, path: str, n: int) -> list[Any]:
    replies: list[Any] = [None] * n

    def get(i: int) -> None:
        replies[i] = app.test_client().get(path)

    threads = [threading.Thread(target=get, args=(i,)) for i in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return replies


def test_concurrent_requests_download_a_file_once(served: tuple[Any, Upstream]) -> None:
    app, upstream = served
    replies = get_all(app, "/index/demo/demo-1.0-py3-none-any.whl", 8)
    assert [r.status_code for r in replies] == [200] * 8
    assert all(r.data == WHEEL for r in replies)
    assert upstream.hits["/files/demo-1.0-py3-none-any.whl"] == 1
    assert sorted(r.headers["X-Cache"] for r in replies) == ["HIT"] * 7 + ["MISS"]


def test_a_failed_download_is_retried(served: tuple[Any, Upstream]) -> None:
    app, upstream = served
    path = "/index/flaky/flaky-1.0-py3-none-any.whl"
    first = app.test_client().get(path)  # upstream answered 503
    assert first.status_code == 302 and first.headers["X-Cache"] == "REDIRECT"
    second = app.test_client().get(path)  # proxpi alone would redirect again
    assert second.status_code == 200 and second.data == WHEEL
    assert second.headers["X-Cache"] == "MISS"
    assert app.test_client().get(path).headers["X-Cache"] == "HIT"
    assert upstream.hits["/files/flaky-1.0-py3-none-any.whl"] == 2


def test_python_downloads_are_fetched_once(
    served: tuple[Any, Upstream], tmp_path: Path
) -> None:
    app, upstream = served
    replies = get_all(app, "/python/20261201/cpython.tar.gz", 6)
    assert [r.status_code for r in replies] == [200] * 6
    assert all(r.data == PYTHON for r in replies)
    assert upstream.hits["/python/20261201/cpython.tar.gz"] == 1
    missing = app.test_client().get("/python/20261201/missing.tar.gz")
    assert missing.status_code == 302 and missing.location.endswith(
        "/python/20261201/missing.tar.gz"
    )
    assert app.test_client().get("/python/../etc/passwd").status_code in (400, 404)
    identity = app.test_client().get("/agentbox").json
    assert identity["service"] == "agentbox-package-cache"
    assert (
        identity["stats"]["python_miss"] == 1 and identity["stats"]["python_hit"] == 5
    )


def test_a_truncated_python_download_is_not_kept(served: tuple[Any, Upstream]) -> None:
    app, upstream = served
    from agentbox.applications.package_cache import _server

    reply = app.test_client().get("/python/20261201/truncated.tar.gz")
    assert reply.status_code == 302 and reply.headers["X-Cache"] == "REDIRECT"
    folder = os.path.join(_server._PYTHON_DIR, "20261201")
    left = os.listdir(folder) if os.path.isdir(folder) else []
    assert not [name for name in left if name.startswith("truncated")]
