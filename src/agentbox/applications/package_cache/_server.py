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


"""The package cache's WSGI app: proxpi plus two additions (runs on each host).

:class:`~agentbox.applications.package_cache.PackageCache` runs it with
gunicorn (one process, many threads: proxpi's cache lives in memory). It is
proxpi's PyPI caching proxy (``/index/...``; configured by its ``PROXPI_*``
environment variables) with:

* a lock per file around proxpi's file cache: upstream proxpi checks for a
  download in progress, checks the cache and starts a download without a lock,
  so two simultaneous first requests can both download into the same partial
  file. With the lock, requests for a file that is being downloaded wait for
  that download (``PROXPI_DOWNLOAD_TIMEOUT`` must cover it; after it, or if
  the download fails, proxpi redirects the client to the upstream file). A
  failed download is retried by the next request (proxpi alone keeps
  redirecting that file upstream until it restarts);
* ``/python/<path>``: a pass-through cache for uv's Python downloads
  (``UV_PYTHON_INSTALL_MIRROR``), fetched once per file from
  ``AGENTBOX_PYTHON_DOWNLOADS_URL`` (python-build-standalone's releases) into
  a temporary file that is checked against ``Content-Length`` and synced
  before it is renamed into place; a failed fetch redirects the client
  upstream;
* an ``X-Cache: HIT|MISS|REDIRECT`` header on file responses, and the counts
  of each at ``/agentbox``, which also identifies the service (health checks).

The lock patches proxpi's private ``_FileCache``; the ``package-cache`` extra
pins proxpi to the series it was written against.
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import threading
from collections import Counter
from typing import Any

import flask
import requests
from proxpi import _cache
from proxpi.server import app

logger = logging.getLogger(__name__)

PYTHON_DOWNLOADS_URL = os.environ.get(
    "AGENTBOX_PYTHON_DOWNLOADS_URL",
    "https://github.com/astral-sh/python-build-standalone/releases/download",
).rstrip("/")
_PYTHON_DIR = os.path.join(os.environ.get("PROXPI_CACHE_DIR") or ".", "python")


class _KeyLocks:
    """A reentrant lock per key (proxpi's ``get`` calls itself once)."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    def __getitem__(self, key: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(key, threading.RLock())


_stats_lock = threading.Lock()
_stats: Counter[str] = Counter()


def _record(kind: str, status: str) -> None:
    """Count a file response and set its ``X-Cache`` header."""
    with _stats_lock:
        _stats[f"{kind}_{status.lower()}"] += 1
    if flask.has_request_context():
        flask.g.x_cache = status


_file_locks = _KeyLocks()
_proxpi_get = _cache._FileCache.get
_in_get = threading.local()  # proxpi's get calls itself once: pass that through


def _locked_get(self: _cache._FileCache, url: str) -> str:
    if getattr(_in_get, "active", False):
        inner: str = _proxpi_get(self, url)
        return inner
    key = self._get_key(url)
    with _file_locks[key]:
        entry = self._files.get(key)
        if isinstance(entry, threading.Thread) and not entry.is_alive():
            # A download that failed with an HTTP error: proxpi keeps the
            # finished thread and redirects every later request upstream.
            self._files.pop(key, None)
            entry = None
        cached = isinstance(entry, _cache._CachedFile)
        _in_get.active = True
        try:
            path: str = _proxpi_get(self, url)
        finally:
            _in_get.active = False
    if "://" in path and not path.startswith("file:"):
        _record("file", "REDIRECT")
    else:
        _record("file", "HIT" if cached else "MISS")
    return path


_cache._FileCache.get = _locked_get  # type: ignore[method-assign]

_python_locks = _KeyLocks()
_session = requests.Session()


@app.route("/python/<path:path>")
def python_download(path: str) -> Any:
    """Serve a Python download from the cache, fetching it once."""
    if any(part in ("", ".", "..") for part in path.split("/")):
        flask.abort(400)
    dest = os.path.join(_PYTHON_DIR, path)
    url = f"{PYTHON_DOWNLOADS_URL}/{path}"
    with _python_locks[path]:
        cached = os.path.exists(dest)
        if not cached:
            try:
                _fetch(url, dest)
            except Exception:
                logger.warning("fetching %s failed; redirecting", url, exc_info=True)
                _record("python", "REDIRECT")
                return flask.redirect(url)
    _record("python", "HIT" if cached else "MISS")
    return flask.send_file(dest, mimetype="application/octet-stream")


def _fetch(url: str, dest: str) -> None:
    """Download *url* to *dest*: a temporary file next to it, checked against
    ``Content-Length`` and synced to disk, then renamed into place."""
    logger.info("fetching %s", url)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, part = tempfile.mkstemp(
        dir=os.path.dirname(dest), prefix=f"{os.path.basename(dest)}.", suffix=".part"
    )
    try:
        with (
            os.fdopen(fd, "wb") as f,
            _session.get(url, stream=True, timeout=(10, 120)) as response,
        ):
            response.raise_for_status()
            size = 0
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                size += len(chunk)
            expected = response.headers.get("Content-Length")
            encoded = response.headers.get("Content-Encoding")  # sizes then differ
            if expected is not None and not encoded and int(expected) != size:
                raise OSError(f"got {size} of {expected} bytes from {url}")
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, dest)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(part)
        raise


@app.after_request
def _x_cache(response: Any) -> Any:
    status = flask.g.get("x_cache")
    if status is not None:
        response.headers["X-Cache"] = status
    return response


@app.route("/agentbox")
def identify() -> Any:
    """The service's name (for health checks) and its counts of file responses."""
    with _stats_lock:
        stats = dict(_stats)
    return flask.jsonify(service="agentbox-package-cache", stats=stats)
