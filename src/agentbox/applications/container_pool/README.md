# Container pool

A container pool leases AgentBox containers to any process over a REST API,
so programs that aren't Monarch programs (e.g. RL rollout workers) can run
sandboxes. One process, the pool's service, owns the hosts and every
container; clients lease containers with `ContainerPoolClient` (or plain
HTTP) and run commands in them. Install with
`pip install "agentbox[container-pool]"`. Status: experimental.

## Architecture

```
╔══════════ CLIENT SIDE: any process, any language (Python: client.py) ════════╗
║ your code                                                                    ║
║   ContainerPoolClient  one connection pool; acquire, release, status         ║
║   ContainerRef         one per container; arun, awrite_bytes, aread_bytes    ║
╚══════╤═══════════════════════════════════════════════════════════════════════╝
       │  HTTP + bearer token (URL and token: the service file, or env vars)
╔══════▼═══ SERVER SIDE: the pool's service (a Monarch root client) ═══════════╗
║ server.py     stands up the HTTP server and runs the pool, either:           ║
║                 • start_container_pool(machines), in a Monarch program       ║
║                 • serve(), behind the CLI (__main__.py): an                  ║
║                   AgentBoxManager's workers, a service file for              ║
║                   clients, exit on SIGTERM or when idle                      ║
║      │                                                                       ║
║      ▼                                                                       ║
║ _handlers.py  HTTP routes, auth, JSON errors (the REST API reference)        ║
║      │                                                                       ║
║      ▼                                                                       ║
║ _service.py   ContainerPool (no HTTP): placement, container starts           ║
║               and stops, commands, shutdown; calls your provision hooks      ║
║      │ one Machine per host                                                  ║
║      ▼                                                                       ║
║ Machine / Container  (agentbox.actors)                                       ║
╚══════╤═══════════════════════════════════════════════════════════════════════╝
       │  Monarch
       ▼
  worker hosts: task pool ── Apptainer instances (the containers)

_types.py: ContainerSpec, ContainerPoolStatus/HostStatus and the errors
(shared by both sides), and ContainerPoolConfig (server side).
```

Clients speak only HTTP; only the service uses Monarch. Importing the client
doesn't load the server side, but it imports the `agentbox` package, which
needs torchmonarch.

## Run a pool

A pool runs in one of two ways; clients use it the same way in both.

### Standalone: its own job

`python -m agentbox.applications.container_pool serve` runs the pool as a job
of its own, independent of the jobs that use it: its own allocation (the
service and the workers it leases, e.g. a Slurm array), its own lifetime, and
its own failures. The boundary to the user's job is only HTTP and the service
file: the user's job needs no Monarch actors or hosts of its own, it can
restart without touching the pool's containers, and several jobs or processes
can share one pool.

```bash
python -m agentbox.applications.container_pool serve \
    --manager slurm --num-workers 8 \
    --partition cpu --account myacct --time 04:00:00 --whole-node \
    --provision-hooks mypkg.provision:MyHooks \
    --provision-hooks-kwargs '{"sif_dir": "/data/sifs"}' \
    --max-containers-per-host 16 --service-file /shared/run1.service.json \
    --idle-timeout 3600
```

The service listens on `--host`/`--port` (default: all interfaces, a free
port), writes the service file `{"url", "token", "pid", "started"}` (mode
0600) once it listens, and adds workers as they join. It shuts down (stopping
every container, cancelling the workers, removing the service file) on
`SIGTERM`, after `--idle-timeout` seconds without requests, after
`--startup-timeout` seconds if no client ever came, or if no worker could be
added. A `SIGTERM` shutdown takes up to 40 s, more than Slurm's default kill
wait of 30 s: end jobs with `sbatch --signal=B:TERM@60`, and `exec` the
service in the batch script (`B:` signals only the batch shell, which would
die without passing it on).

### Inside a Monarch program

A Monarch program that already has procs on its hosts runs a pool from its
own event loop with `start_container_pool`. This is useful for placing the
sandboxes next to the program's other Monarch actors: on the same hosts
(using CPUs those actors leave idle, with no separate job to schedule), and
with the pool's lifetime tied to the program's.

```python
handle = await start_container_pool(machines, provision_hooks=..., config=...)
# Clients connect with handle.url and handle.token.
...
await handle.ashutdown()
```

Build one `Machine` per host with
`task_pool_capacity=config.effective_task_pool_capacity`, and add more with
`handle.aadd_machine`. The pool installs a Monarch client hook so failures of
AgentBox actors can't end the program; pass `install_fault_hook=False` if the
program already runs an `AgentBoxManager` (whose hooks already contain them,
and which this hook would hide its workers' failures from).

## Use it

```python
from agentbox.applications.container_pool import ContainerPoolClient, ContainerSpec

# $AGENTBOX_CONTAINER_POOL_URL and $AGENTBOX_CONTAINER_POOL_TOKEN, or the
# service file in $AGENTBOX_CONTAINER_POOL_FILE.
async with await ContainerPoolClient.afrom_env(wait=600) as pool:
    ref = await pool.aacquire_container(ContainerSpec(image="/data/task.sif"))
    try:
        result = await ref.arun(["pytest", "-q"], timeout=3600)
        await ref.awrite_bytes("/tmp/answer.txt", b"42")
    finally:
        await pool.arelease_container(ref)
```

- **The client owns its containers.** Release what you acquire; the pool
  never stops a container on its own, except at shutdown. A client that dies
  leaves its containers (and their running commands) until the service exits.
  `arelease_all()` releases everything a client acquired;
  `release_container()` (sync, best effort: it never raises) works from atexit
  handlers.
- **A client** owns one connection pool, opened on first use from one event
  loop and closed by `aclose()` or the end of `async with`. Close it once its
  calls are done: calls still in flight fail, except `arun`, which opens a new
  connection pool (needing another `aclose()`).
- **A `ContainerRef`** uses the client that acquired it. It pickles without
  the client (and holds no token); in another process, `client.attach(ref)`
  binds it to that process's client.
- **Commands** run in the service, not in the HTTP request: `arun` starts the
  command and waits for it in short polls, retrying through dropped
  connections for up to two minutes, so long commands don't depend on one
  connection. `arun` behaves like `subprocess.run` (a
  `subprocess.CompletedProcess`; `subprocess.TimeoutExpired` and
  `CalledProcessError`); cancelling it kills the command.
- **Placement:** a container goes to the least-loaded host with room; a host
  holds at most `max_containers_per_host`. When every host is full, acquires
  wait (oldest first) up to their `wait_timeout`.
- **Errors** (all `ContainerPoolError`): `ContainerStartError`,
  `AcquireTimeoutError`, `ContainerUnavailableError` (the container is
  released or unknown), `ContainerFileError` (`awrite_bytes`/`aread_bytes`),
  `PoolUnavailableError` (the service is unreachable, shutting down, or
  refused the token).

## REST API

Clients in other languages use the REST API directly: bearer-token auth, JSON
errors with a `kind`, client-chosen ids, and commands started with one request
and long-polled with others. The routes, their bodies and replies are
documented where they are defined, in [`_handlers.py`](_handlers.py);
[`client.py`](client.py) is its Python client.

## Provision hooks

How a `ContainerSpec` becomes a container on the hosts (image files,
Apptainer options, overlays, cgroup caps, networking) is customized with
`ProvisionHooks`, passed with `--provision-hooks module:attr` or
`provision_hooks=`; see its docstring in [`_service.py`](_service.py).
Without hooks, the pool starts the spec as is.

`StockSandboxHooks` ([`_stock_hooks.py`](_stock_hooks.py)) are ready-made hooks
for agent sandboxes: each container gets its image's prebuilt SIF for the
host's architecture, a writable overlay, and a private network
(`--provision-hooks agentbox.applications.container_pool:StockSandboxHooks
--provision-hooks-kwargs '{"sif_dir": "/shared/sif"}'`). They look for SIFs at

```
<sif_dir>/<arch>/<image key>.sif     # <arch>: the hosts' `uname -m`
<sif_dir>/<arch>/<image key>.json    # optional: {"workdir": "/app"}
```

where the image key is the Docker reference with every character outside
`A-Za-z0-9._-` replaced by `_` (`StockSandboxHooks.sif_path` computes the
path). The sidecar gives the working directory commands run in when the client
doesn't give one (e.g. the Docker image's `WORKDIR`). With
`"require_sif": false`, a missing SIF is pulled as `docker://<image>`. Subclass
them to change one piece.

## Limits and TODOs

- Plain HTTP on the cluster network. The token grants full access to the
  containers: share it like a password (the service file is mode 0600).
- A host whose AgentBox worker died is noticed at the next container start
  there: that start fails, and no new containers go to the host (status stops
  counting it). Its containers' calls fail, and the host isn't replaced. TODO:
  detect dead hosts sooner and replace them (with client-side retries).
- No limits on container age or idleness, and no detection of clients that
  died (TODO). In a rare race, a client's delete of a cancelled acquire (or
  command) reaches the service before the request itself, and the container
  stays until the service exits (the command, until its container is
  released).
- No per-host CPU or memory budgets and no spreading of a task's copies
  across hosts (TODO).
- Every call goes through the one service process. Each in-flight request
  holds a socket; `serve` raises the process's open-file limit (up to 65536).
- Command output beyond `ContainerPoolConfig.max_output_bytes` (64 MiB) is
  dropped, and the service holds a command's whole output while it runs;
  reads of files larger than that fail. TODO: stream command output.
