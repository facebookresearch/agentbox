# Verifiers runtime

A runtime for [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.5.0
that runs each rollout in an AgentBox container leased from a
[container pool](../container_pool/README.md): each rollout's agent and grader
run in their own container, and the environment, taskset, harness and grading
stay stock. Any trainer or evaluation that uses Verifiers can use it. Status:
experimental.

Install `verifiers==0.5.0` and `agentbox[container-pool]`, start a pool, and
swap the agent's runtime:

```python
from agentbox.applications.verifiers_runtime import AgentBoxRuntimeConfig

agent = environment.agent.model_copy(update={"runtime": AgentBoxRuntimeConfig()})
```

Verifiers fills in the task's image, working directory, CPUs and memory per
task, and loads the backend by its dotted path, the config's `import_path`
(`agentbox.applications.verifiers_runtime.AgentBoxBackend`; keep the default).
The pool's URL and token come from `$AGENTBOX_CONTAINER_POOL_URL` and
`$AGENTBOX_CONTAINER_POOL_TOKEN`, or from the service file named by
`$AGENTBOX_CONTAINER_POOL_FILE`, which the pool's service writes: on a
filesystem both see (e.g. NFS) when they run on different machines. They never
come from the runtime config, which Verifiers copies into traces. The runtimes
on one event loop share one client (`get_client`, `cached_client`,
`aclose_client`).

A bare Docker reference (`alexgshaw/fix-git:20251031`) is requested as
`docker://...`, so a pool without provision hooks pulls it; a pool's hooks can
map it to something else instead: the pool's `StockContainerHooks` use a prebuilt
SIF per host architecture.
Commands run in the task's working directory if Verifiers gives one, else in
the one the pool gives the container. Files are read and written through the
pool's file API: a read is whole or raises Verifiers' `SandboxError` (e.g. past
the service's output limit), never cut like command output.

Model traffic: Verifiers 0.5.0 starts a relay in each remote container and points
the harness at it; the relay forwards to the interception server. This runtime
starts it as a detached background process. The relay ignores `HTTP(S)_PROXY`,
so `AgentBoxBackend` swaps the relay program Verifiers uploads
(`verifiers.v1.interception.relay.RELAY_SOURCE`) for a copy whose upstream
connection honors `HTTP(S)_PROXY` and `NO_PROXY`: in a container with a private
network it tunnels to the server through the container's proxy (`CONNECT`); without
proxy variables it is the stock relay. The swap applies to every relay in the
process (other runtimes that set proxy variables too). With
`PrivateNetwork(upstream=...)`, the upstream proxy must allow `CONNECT` to the
interception server's port (Squid-like proxies allow only 443 by default), and
the interception host must not be a loopback address. An agent's
`pkill -f python` also kills the relay; the harness's error is kept for those
rollouts instead of Verifiers' "the relay exited". See [`_relay.py`](_relay.py).

Limits: no streaming `exec` (Terminus and Harbor grading don't need it;
background processes start detached); commands run as the container's user, so
Verifiers refuses tasks that set `agent_user`; no memory snapshots, so Verifiers
turns its rollout checkpoints off for this runtime (and logs that once); the
container's output is decoded leniently, as Verifiers' own backends do.
