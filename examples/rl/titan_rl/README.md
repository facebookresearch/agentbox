# AgentBox containers for TitanRL's TerminalBench recipe

This example runs every rollout of [TitanRL](https://github.com/pytorch/torchtitan)'s
TerminalBench recipe (`torchtitan_recipes/rl/verifiers_terminal_bench.py`) in an
AgentBox container. TitanRL runs agents through
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.5.0; this example plugs
in through Verifiers' `CustomRuntimeConfig`, so a recipe only swaps the agent's
runtime and the rollout worker class. TitanRL itself is unchanged. Shared pieces live in [`../common`](../README.md).

Rollout workers lease one container per rollout from an AgentBox container pool
([container pool README](../../../src/agentbox/applications/container_pool/README.md)) over its REST API. The service
runs as its own Slurm job next to the RL job (e.g. on CPU nodes; see
[`../README.md`](../README.md#setup-a-standalone-container-pool)): it leases AgentBox workers from a Slurm array and writes its
URL and token to a service file the RL job reads. The RL job keeps TitanRL's own
actor system.

## Architecture

```
RL job (TitanRL controller = Monarch root client)
 └─ AgentBoxVerifiersRolloutWorker x W
      ├─ model endpoint: Verifiers custom tunnel on <routable ip>:<base+rank>
      └─ Verifiers env (stock) -> agent.runtime = AgentBoxRuntimeConfig
           └─ AgentBoxBackend: one container per rollout, leased over HTTP

AgentBox container pool (its own job)
 └─ StockContainerHooks per host: prebuilt SIF, overlay, private network
```

| File | What it does |
| --- | --- |
| `worker.py` | Rollout worker: connects to the service, serves the model endpoint |
| `wiring.py` | Pure helpers for the above |
| `recipes.py` | TitanRL recipes |

## Prerequisites

- A Slurm cluster with Apptainer and working `--fakeroot` on the AgentBox hosts.
- TitanRL's RL environment (`scripts/install_rl_env.sh` in torchtitan, from its move
  to Verifiers 0.5.0 on) with `torchmonarch==0.8.1`, `verifiers==0.5.0`,
  `renderers==0.3.0`, `harbor==0.24.0` and this repo installed.
- Task images set up as described in [`../README.md`](../README.md#setup-task-images).
- AgentBox hosts of another CPU architecture (e.g. aarch64 GPU nodes and x86 CPU
  nodes) need a venv of that architecture for the service and its workers, and SIFs
  built for it. The RL job only speaks HTTP to the service.

## Run

Start the service, then the RL job; one service per run.

```bash
sbatch agentbox-pool.sbatch  # the batch script from ../README.md
AGENTBOX_CONTAINER_POOL_FILE=/shared/run1.service.json python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm
```

Rollout workers wait for the service. The service stops (and removes the file)
on `scancel`, or after `--idle-timeout` seconds without requests once the RL job ends.

The recipe is TitanRL's 9B TerminalBench recipe (16 GPUs) with AgentBox
containers; its docstring says how to size the pool for it.

### Cluster notes

- Submit from a clean shell, or unset inherited `http(s)_proxy`, `no_proxy` and
  `UCX_*` variables: interactive environments (e.g. coding-agent sessions) set values
  that compute nodes can't use, and `sbatch` exports them into the job.
- TitanRL's NIXL weight sync needs `export UCX_TLS=rc,cuda_copy,self,sm` there:
  `UCX_TLS=tcp` is rejected with GPUs present, and UCX's TCP transport fails to
  bind on the nodes' IPv6 interfaces.
- On dual-stack clusters, where hostnames resolve to IPv6 first, set
  `AGENTBOX_BIND_TO=::` when submitting so Monarch's workers listen on IPv6
  too; otherwise the controller can't reach them (`endpoint proc query timed
  out`).
- Settings the job's steps need at your site (e.g. a Slurm plugin's opt-in)
  go in `AGENTBOX_LAUNCHER_ENV=NAME=VALUE[,NAME=VALUE...]`: the recipes add them
  to the environment TitanRL's launcher exports to the job's hosts.
- Egress is a domain allowlist and only the submitting uid gets it; containers run
  as root via `--fakeroot` (mapped to the user).

## Isolation model

| Aspect | How |
| --- | --- |
| Filesystem, `/tmp`, `$HOME`, PIDs, IPC | AgentBox default `--containall` |
| Writable layer | per-container overlay directory on node-local disk, removed at release |
| Network | private network namespace; the container's `127.0.0.1:3128` reaches a per-host proxy, nothing else leaves the container |
| GPUs | none |

## Known limits

- Egress filtering is minimal: the proxy refuses only loopback and cloud metadata
  destinations (see the [private network README](../../../src/agentbox/applications/private_network/README.md)).
- No per-container memory or CPU limit in this version.
- Every container command goes through the one service process; very large runs may
  need the service's planned per-host sharding.
