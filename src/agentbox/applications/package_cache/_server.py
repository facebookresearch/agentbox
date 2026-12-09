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
  the download fails, proxpi redirects the client to the upstream file);
* ``/python/<path>``: a pass-through cache for uv's Python downloads
  (``UV_PYTHON_INSTALL_MIRROR``), fetched once per file from
  ``AGENTBOX_PYTHON_DOWNLOADS_URL`` (python-build-standalone's releases); a
  failed fetch redirects the client upstream;
* ``/agentbox``: identifies the service, for health checks.

The lock patches proxpi's private ``_FileCache``; the ``package-cache`` extra
pins proxpi to the series it was written against.
"""

from __future__ import annotations

import logging
import os
import threading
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


_file_locks = _KeyLocks()
_proxpi_get = _cache._FileCache.get


def _locked_get(self: _cache._FileCache, url: str) -> str:
    with _file_locks[self._get_key(url)]:
        path: str = _proxpi_get(self, url)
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
        if not os.path.exists(dest):
            try:
                _fetch(url, dest)
            except Exception:
                logger.warning("fetching %s failed; redirecting", url, exc_info=True)
                return flask.redirect(url)
    return flask.send_file(dest, mimetype="application/octet-stream")


def _fetch(url: str, dest: str) -> None:
    logger.info("fetching %s", url)
    with _session.get(url, stream=True, timeout=(10, 120)) as response:
        response.raise_for_status()
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = f"{dest}.part"
        with open(part, "wb") as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    os.replace(part, dest)


@app.route("/agentbox")
def identify() -> Any:
    return flask.jsonify(service="agentbox-package-cache")
