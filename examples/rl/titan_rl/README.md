# AgentBox containers for TitanRL's TerminalBench recipe

This example runs every rollout of [TitanRL](https://github.com/pytorch/torchtitan)'s
TerminalBench recipe (`torchtitan_recipes/rl/verifiers_terminal_bench.py`) in an
AgentBox container. TitanRL runs agents through
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.5.0; this example plugs
in through Verifiers' `CustomRuntimeConfig`, so a recipe only swaps the agent's
runtime and the rollout worker class (and, colocated, the actor system). TitanRL
itself is unchanged. Shared pieces live in [`../common`](../README.md).

Rollout workers lease one container per rollout from an AgentBox container pool
([container pool README](../../../src/agentbox/applications/container_pool/README.md)) over its REST API. Deployments:

- **Mode A, standalone service.** A container pool runs as its own Slurm job next
  to the RL job (e.g. on CPU nodes; see
  [`../README.md`](../README.md#setup-a-standalone-container-pool)): it leases
  AgentBox workers from a Slurm array and writes its URL and token to a service
  file the RL job reads. The RL job keeps TitanRL's own actor system.
- **Mode B, colocated** (`ColocatedActorSystem`). The service runs inside the RL job
  over one AgentBox proc per generator host (spawned through Monarch), using the CPUs
  vLLM leaves idle. With `trainer_hosts=True` (the 9B recipe's setting) the trainer's
  hosts get containers too: more hosts, so fewer containers on each and more rollouts
  in flight, at the risk of a runaway container slowing or killing the trainer.

## Architecture

```
RL job (TitanRL controller = Monarch root client)
 ├─ [mode B] ColocatedActorSystem: AgentBox procs on generator hosts + container pool
 └─ AgentBoxVerifiersRolloutWorker x W
      ├─ model endpoint: Verifiers custom tunnel on <routable ip>:<base+rank>
      └─ Verifiers env (stock) -> agent.runtime = AgentBoxRuntimeConfig
           └─ AgentBoxBackend: one container per rollout, leased over HTTP

AgentBox container pool ([mode A] its own job | [mode B] in the RL job)
 └─ StockContainerHooks per host: prebuilt SIF, overlay, private network
```

| File | What it does |
| --- | --- |
| `worker.py` | Rollout worker: connects to the service, serves the model endpoint |
| `actor_system.py` | Mode B: AgentBox procs on generator hosts, the service, its fault hook, stop order |
| `wiring.py` | Pure helpers shared by the above |
| `recipes.py` | TitanRL recipes |

## Prerequisites

- A Slurm cluster with Apptainer and working `--fakeroot` on the AgentBox hosts.
- TitanRL's RL environment (`scripts/install_rl_env.sh` in torchtitan, from its move
  to Verifiers 0.5.0 on) with `torchmonarch==0.8.1`, `verifiers==0.5.0`,
  `renderers==0.3.0`, `harbor==0.24.0` and this repo installed.
- Task images set up as described in [`../README.md`](../README.md#setup-task-images).
- Mode A on hosts of another CPU architecture (e.g. aarch64 GPU nodes and x86 CPU
  nodes) needs a venv of that architecture for the service and its workers, and SIFs
  built for it. The RL job only speaks HTTP to the service.

## Run

Mode A (standalone service): start the service, then the RL job; one service per run.

```bash
sbatch agentbox-pool.sbatch  # the batch script from ../README.md
AGENTBOX_CONTAINER_POOL_FILE=/shared/run1.service.json python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm
```

Rollout workers wait for the service. The service stops (and removes the file)
on `scancel`, or after `--idle-timeout` seconds without requests once the RL job ends.

Mode B (colocated): one job.

```bash
AGENTBOX_SIF_DIR=$SIF_DIR python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm
```

Both recipes are TitanRL's 9B TerminalBench recipe with AgentBox containers; their
docstrings say how to size the pool for them. Mode A keeps the recipe's 16 GPUs; mode B
resizes it to 6 hosts (24 GPUs), as below.

### Sizing (mode B)

The colocated recipe's defaults are tuned for throughput and utilization on GB300 nodes (4 GPUs, 144 CPUs and ~855 GiB of memory per host for the job), from multi-day 9B runs on them (about 100 steps each); other hardware needs its own sizing:

| | Default | Measured in those runs |
|---|---|---|
| Hosts | 1 trainer (FSDP over 4 GPUs) + 5 generator (20 single-GPU generators) | trainer GPUs busy about half of each step; generators ~75% busy |
| Batch | 32 prompts x 16 samples, up to 3 steps off-policy | ~13 minutes per step, ~72 rollouts per minute |
| Containers | up to 208 per host, on all 6 hosts | busiest host ~230 GiB of 855 GiB memory, ~115 of 144 CPUs |
| Validation | every 20 steps | each takes 2-4 hours beside training |

- To fit fewer hosts, keep one trainer host and drop generator hosts, then lower the
  batch and `max_containers_per_host` together: the active groups (prompts x
  (off-policy steps + 1)) times the samples should stay around what the hosts' container
  slots can run. CPU per host is the next limit above ~200 containers.
- A bigger batch mostly buys rollouts per hour; per-rollout learning was about the same
  or slightly lower, at the recipe's fixed learning rate.
- In-training validation runs while the generators keep loading new weights, so its
  rollouts mix a few policy versions, and one try per task is noisy (about +/-0.09 on
  TerminalBench 2's tasks). For a clean number, evaluate a checkpoint separately:
  resume it with as many training steps as it has, `validate_after_training=True` and
  several samples per task.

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
| CPU, memory | capped per container at the task's CPUs and memory (with headroom), swap off; see [Per-container caps](#per-container-caps) |

## Per-container caps

Each container is capped at its task's declared CPUs and at 1.5x its declared memory plus 4 GB
(7 / 10 / 16 GB for 2 / 4 / 8 GB tasks), swap off: `StockContainerHooks(limits=True,
memory_factor=1.5, memory_headroom_gb=4)`. The headroom is for what runs next to the task:
the agent's harness and its installs. A container that exceeds its cap is OOM-killed alone
instead of starving its neighbours.

The hosts running containers must be able to enforce the caps: Apptainer's native limits (a
systemd user manager), or a cgroup v2 subtree delegated to the AgentBox worker. Some Slurm
sites delegate cgroups to a job step only when `srun` gets a site-specific setting:

- standalone: `"limits": true` in the service's `--provision-hooks-kwargs`, plus
  `--extra-srun-env NAME=VALUE` for such a setting;
- colocated: on by default (`AGENTBOX_CONTAINER_LIMITS=0` turns it off); pass such a setting to the
  job's steps with `AGENTBOX_LAUNCHER_ENV=NAME=VALUE`.

Without either, starting a container fails with the reason (Apptainer's limits or the delegation
missing); turn the caps off on such hosts.

## Known limits

- Egress filtering is minimal: the proxy refuses only loopback and cloud metadata
  destinations (see the [private network README](../../../src/agentbox/applications/private_network/README.md)).
- Per-container caps cover CPU and memory, not the number of processes: a container that
  forks without bound can still exhaust its host's process limit and take the host's other
  containers (and its AgentBox worker) down.
- Every container command goes through the one service process.
