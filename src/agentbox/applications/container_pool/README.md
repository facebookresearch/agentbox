# Container pool

A container pool leases AgentBox containers to any process over a REST API,
so programs that aren't Monarch programs (e.g. RL rollout workers) can run
containers. One process, the pool's service, owns the hosts and every
container; clients lease containers with `ContainerPoolClient` (or plain
HTTP) and run commands in them. Install with
`pip install "fair-agentbox[container-pool]"` (from a checkout:
`pip install -e ".[container-pool]"`). Status: experimental.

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
║                   clients, a staged shutdown on SIGTERM or when idle         ║
║      │                                                                       ║
║      ▼                                                                       ║
║ _handlers.py  HTTP routes, auth, JSON errors (the REST API reference)        ║
║      │                                                                       ║
║      ▼                                                                       ║
║ _service.py   ContainerPool (no HTTP): placement, container starts           ║
║               and stops, commands, dead hosts, shutdown; calls your          ║
║               provision hooks                                                ║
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

Clients speak only HTTP; only the service uses Monarch. A Python client still
imports the `agentbox` package, which needs torchmonarch (TODO: a client-only
package).

## Run a pool

A pool runs in one of two ways; clients use it the same way in both.

### Standalone: its own job

`python -m agentbox.applications.container_pool serve` runs the pool as a job
of its own, with its own allocation, lifetime and failures. Jobs that use it
need only its service file (no Monarch hosts of their own), can restart
without restarting the pool (their containers stay leased until released),
and can share one pool.

```bash
python -m agentbox.applications.container_pool serve \
    --manager slurm --num-workers 8 \
    --partition cpu --account myacct --time 04:00:00 --whole-node \
    --provision-hooks mypkg.provision:MyHooks \
    --provision-hooks-kwargs '{"sif_dir": "/data/sifs"}' \
    --max-containers-per-host 16 --service-file /shared/run1.service.json \
    --idle-timeout 3600
```

Settings that `srun` or its plugins need before starting a worker (e.g. a
site's opt-in for cgroup delegation) go in `--extra-srun-env NAME=VALUE`
(repeatable).

The service writes the service file `{"url", "token", "pid", "started"}`
(mode 0600) once it listens, and adds workers as they join. It shuts down
(stopping every container, cancelling the workers, removing the service file)
on `SIGTERM`, after `--idle-timeout` seconds without requests or container
starts (while it has a worker), after `--startup-timeout` seconds if no client ever came, or if no
worker could be added (or every worker is gone). A `SIGTERM` shutdown takes
under 30 s, Slurm's default kill wait. To get the signal before a job's time
limit, use `sbatch --signal=B:TERM@60` and `exec` the service in the batch
script (`B:` signals only the batch shell, which would die without passing it
on).

### Inside a Monarch program

A Monarch program runs a pool on hosts it already has, from its own event
loop, with `start_container_pool`: the containers use CPUs the program's
actors leave idle, with no separate job, and the pool lives as long as the
program.

```python
handle = await start_container_pool(machines, provision_hooks=..., config=...)
# Clients connect with handle.url and handle.token.
...
await handle.ashutdown()
```

Build one `Machine` per host with
`task_pool_capacity=config.effective_task_pool_capacity`; add more with
`handle.aadd_machine`. If the program already runs an `AgentBoxManager`, pass
`install_fault_hook=False` (see `start_container_pool`).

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

- **The client owns its containers.** Release what you acquire
  (`arelease_all()` releases all of a client's; the sync `release_container()`
  never raises, for atexit handlers). The pool stops a container only when it
  is released or at shutdown: a client that dies leaves its containers (and
  their commands) until the service exits.
- **A client** uses one event loop and one connection pool; close it
  (`aclose()` or `async with`) once its calls are done. A `ContainerRef`
  pickles without its client or token; `client.attach(ref)` binds it to a
  client in another process.
- **`arun`** behaves like `subprocess.run`. The command runs in the service:
  `arun` polls for it, retrying through dropped connections for up to two
  minutes, and cancelling `arun` kills it.
- **Placement:** a container goes to the least-loaded host with room; a host
  holds at most `max_containers_per_host`. When every host is full, acquires
  wait (oldest first) up to their `wait_timeout`.
- **Errors** (all `ContainerPoolError`): `ContainerStartError`,
  `AcquireTimeoutError`, `ContainerUnavailableError` (the container is gone),
  `ContainerFileError` (`ContainerFileNotFoundError`, also a
  `FileNotFoundError`, for a missing file), `PoolUnavailableError` (the
  service is unreachable, shutting down, or refused the token).

Clients in other languages use the REST API, documented in
[`_handlers.py`](_handlers.py).

## Provision hooks

How a `ContainerSpec` becomes a container on the hosts (image files,
Apptainer options, overlays, cgroup caps, networking) is customized with
`ProvisionHooks`, passed with `--provision-hooks module:attr` or
`provision_hooks=`; see its docstring in [`_service.py`](_service.py).
Without hooks, the pool starts the spec as is.

`StockContainerHooks` ([`_stock_hooks.py`](_stock_hooks.py)) are ready-made hooks
for agent containers: each container gets its image's prebuilt SIF for the
host's architecture, a writable overlay, and a private network
(`--provision-hooks agentbox.applications.container_pool:StockContainerHooks
--provision-hooks-kwargs '{"sif_dir": "/shared/sif"}'`). `sif_dir` must be a
shared directory (e.g. on NFS) at the same path on the service and every host,
with a directory for each host's architecture. They look for SIFs at

```
<sif_dir>/<arch>/<image key>.sif     # <arch>: the hosts' `uname -m`
<sif_dir>/<arch>/<image key>.json    # optional: {"workdir": "/app"}
```

where the image key is the Docker reference with every character outside
`A-Za-z0-9._-` replaced by `_`, then `-` and the first 8 hex digits of the
reference's SHA-256, so references that read the same get different files
(`StockContainerHooks.sif_path` computes the path). The sidecar gives the
working directory commands run in when the client doesn't give one (e.g. the
Docker image's `WORKDIR`). A missing SIF fails the container's start; without
`sif_dir`, the hooks pull `docker://<image>` on the hosts instead. Subclass them
to change one piece.

## Limits and TODOs

- Plain HTTP on the cluster network. The token grants full access to the
  containers: share it like a password.
- A dead host (its AgentBox worker died) is noticed only when a container
  start or command there fails; it then gets no new containers and leaves
  the status, and its containers' calls fail with `ContainerUnavailableError`.
  TODO: detect dead hosts sooner and replace them.
- A container that fails to stop (after a retry) may still run: it keeps its
  slot until the service exits, and its cleanup hook doesn't run.
- TODO: stop containers by age or idleness, or when their client died. In a
  rare race, a client's delete of a cancelled acquire (or command) reaches the
  service before the request itself, and the container stays until the
  service exits (the command, until its container is released).
- No per-host CPU or memory budgets and no spreading of a task's copies
  across hosts (TODO).
- Every call goes through the one service process. Each in-flight request
  holds a socket; `serve` raises the process's open-file limit (up to 65536).
- Command output beyond `ContainerPoolConfig.max_output_bytes` (64 MiB) is
  dropped, but the host's worker holds a command's whole output until it
  exits, and the service receives all of it; reads of more than the limit
  fail. TODO: cap or stream command output on the worker.
