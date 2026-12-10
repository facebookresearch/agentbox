# Verifiers runtime

A runtime for [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.5.0
whose boxes are AgentBox containers leased from a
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
task, and loads the backend by its dotted path
(`agentbox.applications.verifiers_runtime.AgentBoxBackend`). The pool's URL and
token come from `$AGENTBOX_CONTAINER_POOL_FILE` (or
`$AGENTBOX_CONTAINER_POOL_URL` and `$AGENTBOX_CONTAINER_POOL_TOKEN`), never from
the runtime config, which Verifiers copies into traces. One client per process
is shared by all its runtimes (`get_client`, `cached_client`, `aclose_client`).

A bare Docker reference (`alexgshaw/fix-git:20251031`) is requested as
`docker://...`, so a pool without provision hooks pulls it; a pool's hooks can
map it to something else instead: the pool's `StockSandboxHooks` use a prebuilt
SIF per host architecture.
Commands run in the task's working directory if Verifiers gives one, else in
the one the pool gives the box.

Model traffic: Verifiers 0.5.0 starts a relay in each remote box and points
the harness at it. The relay forwards with plain `http.client`, which ignores
`HTTP(S)_PROXY`, so it can't leave a box whose only way out is a proxy (the
stock hooks' default `network="proxy"`, or boxes whose pool reports no
network). On those boxes this runtime skips it (it replaces
`verifiers.v1.rollout.Relay` for runtimes whose backend is `AgentBoxBackend`;
others keep the relay), and the harness calls the interception server's URL
itself through the box's proxy, as with Verifiers 0.4.1. Lost: following an
interception server that moves to a new tunnel (the rollout fails instead);
see [`_relay.py`](_relay.py). Boxes whose network reaches the server directly
(`network="pasta"` or `"pasta+proxy"`, or no private network) keep the relay,
which the runtime starts as a detached background process.

Limits: no streaming `exec` (Terminus and Harbor grading don't need it;
background processes start detached); no memory snapshots, so Verifiers turns
its rollout checkpoints off for this runtime (and logs that once); the box's
output is decoded leniently, as Verifiers' own backends do.
