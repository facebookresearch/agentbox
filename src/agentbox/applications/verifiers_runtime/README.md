# Verifiers runtime

A runtime for [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.4.1
whose boxes are AgentBox containers leased from a
[container pool](../container_pool/README.md): each rollout's agent and grader
run in their own container, and the environment, taskset, harness and grading
stay stock. Any trainer or evaluation that uses Verifiers can use it. Status:
experimental.

Install `verifiers==0.4.1` and `agentbox[container-pool]`, start a pool, and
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
map it to something else instead: the pool's `StockContainerHooks` use a prebuilt
SIF per host architecture.
Commands run in the task's working directory if Verifiers gives one, else in
the one the pool gives the box.

Limits: no streaming `exec` (Terminus and Harbor grading don't need it); the
box's output is decoded leniently, as Verifiers' own backends do.
