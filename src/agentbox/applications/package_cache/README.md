# Package cache

A pip and uv package cache on each host, for the containers on it. Containers
on a host often download the same packages: an agent harness's dependencies
installed in every container, or the packages tasks and graders install. With the
cache, a host downloads each file once and serves its containers from disk;
each container still installs into its own environment. Status: experimental.

Install `agentbox[package-cache]` on the hosts (it brings proxpi and gunicorn).
With the container pool's `StockContainerHooks`, turn it on with
`package_cache=True` (`--provision-hooks-kwargs '{"sif_dir": ..., "package_cache": true}'`).
Directly:

```python
from agentbox.applications.package_cache import PackageCache

async with PackageCache(machine) as cache:  # one per host
    env = cache.container_env(env)  # pass to the container
```

## How it works

```
container ── pip / uv ──▶ http://<host>:3141 ── first request per file ──▶ PyPI,
            (env vars)    one cache per host                              python-build-standalone
                          (through the private network's proxy, if any)
```

- The service is [proxpi](https://github.com/EpicWink/proxpi), a PyPI caching
  proxy (the simple index, HTML and JSON), run with gunicorn as one process
  with many threads, plus a pass-through cache for uv's Python downloads; see
  [`_server.py`](_server.py).
- Requests for a file that is being downloaded wait for that download: a burst
  of containers downloads each file once. proxpi does that with a wait of 0.9 s
  by default and has a small race; the cache waits up to `download_timeout`
  (600 s) and adds a lock per file. A download that fails or takes longer
  redirects the client to the upstream file, and the next request for the file
  tries again (proxpi alone keeps redirecting it until it restarts). Python
  downloads go to a temporary file, checked against `Content-Length` and synced
  to disk before they are renamed into place.
- File responses carry `X-Cache: HIT`, `MISS` or `REDIRECT`; `/agentbox` reports
  the counts of each (and identifies the service for health checks).
- `container_env` sets `UV_DEFAULT_INDEX`, `PIP_INDEX_URL`, `PIP_TRUSTED_HOST`
  (pip refuses a plain-HTTP index otherwise) and `UV_PYTHON_INSTALL_MIRROR`; a
  container's own values win. uv honors them even with `--no-config`.
- Files live in `cache_dir` on node-local disk (default
  `/tmp/agentbox-package-cache`, up to `max_size_gb`, least frequently used
  evicted) and stay after the cache stops, so the next cache on the host starts
  warm. Index pages are cached for 30 minutes (`PROXPI_INDEX_TTL`).

## Limits and TODOs

- Plain HTTP, listening on all of the host's addresses: anything that reaches
  the host can use it (it only serves public packages). Containers can't change
  what it serves.
- Only pip and uv (PyPI and Python downloads); no apt, npm or Docker images.
  Packages from other indexes (e.g. `--index-url https://download.pytorch.org/...`)
  bypass it.
- One port per host (3141): two caches on a host need different ports.
- If the service dies, installs in the host's containers fail (no fallback to
  PyPI). TODO: restart it.
