# Container service

A container service leases AgentBox containers to any process that has its
token, so a program can run sandboxes without being a Monarch program itself
(for example, rollout workers of an RL framework). One process runs the
service; it owns the workers and every container. Clients hold
`ContainerRef`s and send each call to the service. Status: experimental.

## Run a service

```bash
python -m agentbox.service serve --manager slurm --num-workers 8 \
    --partition cpu --account myacct --time 04:00:00 --whole-node \
    --hooks mypkg.hooks:MyHooks --hooks-kwargs '{"sif_dir": "/data/sifs"}' \
    --max-containers-per-host 16 --token-file /shared/run1.token --idle-timeout 1800
```

The runner leases the workers from an `AgentBoxManager`, writes the token file
(mode 0600) once the service is up, and shuts down (stopping every container,
cancelling the workers, removing the token file) on `SIGTERM`, when a client
calls `ashutdown()`, after `--idle-timeout` seconds without requests (commands
still running count as activity), after `--startup-timeout` seconds if no
client ever came, or if the service fails. With `--replace-dead-workers` it asks
the manager for a new worker when one dies.

A Monarch program that already has procs on the hosts can start a service next
to it (on a proc of its own host) with
`start_container_service(proc_meshes, hooks=..., config=...)`.

## Use it

```python
from agentbox.service import AgentBoxClient, ContainerSpec

client = await AgentBoxClient.afrom_env(wait=600)  # $AGENTBOX_SERVICE_TOKEN[_FILE]
ref = await client.aacquire_container(ContainerSpec(image="/data/task.sif", group_key="task-1"))
try:
    result = await ref.arun(["pytest", "-q"], timeout=600)
    await ref.awrite_bytes("/app/answer.txt", b"42")
finally:
    await client.arelease_container(ref)
```

- `ContainerRef` is plain data: pickle it to another process and keep using it
  there. `arun` behaves like `Container.arun`; cancelling it kills the command.
- Placement: a host gets at most `max_containers_per_host` containers (and,
  optionally, CPU and memory budgets from `ContainerSpec.cpus/memory_gb`);
  containers with the same `group_key` are spread across hosts; acquires wait
  for capacity up to their `timeout`.
- Errors (all `ContainerServiceError`s): `ContainerStartError`,
  `AcquireTimeoutError`, `ContainerUnavailableError` (released, expired, or its
  host or the service died), `ContainerNotFoundError`, `ServiceUnavailableError`;
  `awrite_bytes`/`aread_bytes` raise `FileCopyError`. Monarch errors don't reach
  clients.
- When a host dies, its containers are lost and new ones go elsewhere; when
  more than `max_dead_fraction` of the hosts are dead, acquires fail.

## Hooks

Subclass `ContainerHooks` to set up hosts and containers on the service side
(e.g. resolve prebuilt images per architecture, add overlays, cgroup caps, or
networking): `setup_host`, `prepare` (returns the `ContainerPlan`: image,
options, env, workdir, client-visible `info`, private `state`), `started`,
`cleanup` (always after a successful `prepare`), `teardown_host`. The service
uses one copy of the hooks per host and adds `instance_name` to `info`.

## Limits

- Clients need the service's torchmonarch and Python versions (the token
  carries them; a mismatch fails fast).
- The token grants full access to the containers: share it like a password.
- Every call goes through one service process. For very large deployments
  this may become the bottleneck.
