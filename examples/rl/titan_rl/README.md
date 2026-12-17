# AgentBox containers for TitanRL's TerminalBench recipe

This example runs every rollout of [TitanRL](https://github.com/pytorch/torchtitan)'s
TerminalBench recipe (`torchtitan_recipes/rl/verifiers_terminal_bench.py`) in its own
AgentBox container. TitanRL runs agents through
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.5.0; the recipes swap in
AgentBox's [Verifiers runtime](../../../src/agentbox/applications/verifiers_runtime/README.md),
a rollout worker and, if colocated, an actor system. TitanRL itself is unchanged.
Rollouts lease containers from an AgentBox
[container pool](../../../src/agentbox/applications/container_pool/README.md), which runs
in one of two ways:

- **Standalone:** the pool is its own Slurm job (CPU nodes, even of another architecture)
  next to an RL job of 4 four-GPU nodes. It keeps containers off the GPU hosts, and the
  pool outlives an RL job restart.
- **Colocated:** one job of 6 four-GPU nodes; the pool runs on all of them, on the CPUs and
  memory the trainer and the generators leave. The 6-node layout is picked for throughput,
  balancing GPU, CPU and memory use on GB300 nodes ([Other hardware](#other-hardware)).

A standalone pool can share the RL job's nodes too, if the scheduler places it there (e.g.
as steps in the RL job's Slurm allocation, or with Kubernetes pod affinity). The colocated
setup shows the other way, Monarch's placement: the RL job starts the pool on the hosts it
already holds, with no scheduler setup.

The code starts at `recipes.py`, whose docstring lists the environment variables;
`worker.py` and `actor_system.py` (colocated) hold the rest.

## Prerequisites

- A Slurm cluster with Apptainer and working `--fakeroot` on the hosts that run containers
  (`apptainer exec --fakeroot docker://alpine id -u` prints `0`), and a filesystem shared
  by all hosts: the venv, checkouts, model, SIFs, outputs and `$HOME` (Harbor keeps
  datasets in `~/.cache/harbor`) must be at the same paths on every node.
- TitanRL's RL environment, model and datasets, set up as in TitanRL's
  `torchtitan/rl/examples/verifiers/terminal_bench/README.md` (tested with TitanRL at
  [`5c59764e1`](https://github.com/pytorch/torchtitan/commit/5c59764e1e41c9a8b61dc5fadfbce7ae4e8fb25d),
  `verifiers==0.5.0`, `harbor==0.24.0`, `torchmonarch==0.8.1`), plus this repo with its
  `container-pool` extra (`pip install -e ".[container-pool]"`). The model goes in
  `./assets/hf/Qwen3.5-9B`, relative to the directory you submit from; outputs land in
  `./outputs/rl/` there.
- The datasets: training on `local/tmax@v1` (TitanRL's `prepare_tmax.py`), validation on
  `local/terminal-bench-2-0`, a local export of TerminalBench 2.0, the version this
  example's task images were built and checked with (TitanRL's default validates on 2.1).
- A SIF for every training and validation task: see [Task images](#task-images).
- The container hosts must reach the rollout workers' hosts on TCP ports 30100 and up (one
  per rollout worker): containers call the model there.
- Both setups, as run below, cap each container's CPUs and memory, in cgroups AgentBox
  creates inside the job. That needs a cluster that lets jobs manage their own cgroup v2
  subtree (cgroup delegation): check with
  `examples/cgroup_demo.py --slurm --image <a SIF with python3>`, or turn the caps off
  (see [Isolation](#isolation)).

## Task images

Both setups, as run below, set `sif_dir` (the standalone pool's batch script and the
colocated command's `AGENTBOX_SIF_DIR`), so every training and validation task needs a
SIF, made as in [Task images](../README.md#task-images):

- **x86_64 hosts:** pull the published images.
- **aarch64 hosts:** the published TerminalBench and TMax images are x86_64-only, so build
  native ones from the task sources: TerminalBench tasks have an `environment/Dockerfile`;
  a TMax image is `ubuntu:22.04` plus the task's `setup.sh` from AI2's task data. Add
  `pytest` and every package the task's grader imports (AI2's x86_64 TMax images have
  them; many tasks' `setup.sh` doesn't install them), plus `tmux` and `asciinema` for
  Harbor's agent setup.
- **Working directory:** TerminalBench 2.0's tasks don't set `workdir`, so each needs its
  `<image key>.json`; TMax tasks exported by `prepare_tmax.py` set it.

A training set of a few dozen tasks was too small to show learning; `prepare_tmax.py
--limit 500` exports 500.

## Run

```bash
export PYTHONPATH=<repo>/examples  # so rl.titan_rl imports
export SBATCH_PARTITION=<partition> SBATCH_ACCOUNT=<account> SBATCH_TIMELIMIT=<time>  # the RL job
```

### Standalone

Save a batch script for the pool, e.g. as `agentbox-pool.sbatch`, and adapt the
partitions, account and sizes ([the pool README](../../../src/agentbox/applications/container_pool/README.md)
lists `serve`'s options):

```bash
#!/bin/bash
#SBATCH --job-name=agentbox-pool --partition=<partition> --account=<account>
#SBATCH --cpus-per-task=8 --mem=32G --time=2-00:00:00 --signal=B:TERM@60
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY UCX_TLS UCX_NET_DEVICES
# exec: the service gets the SIGTERM and stops its containers and workers.
# 24 workers x 64 slots: the ~1536 containers the 9B standalone recipe keeps live.
exec /shared/venv/bin/python -m agentbox.applications.container_pool serve \
    --manager slurm --num-workers 24 --partition <worker partition> \
    --account <account> --time 2-00:00:00 --whole-node \
    --python-exe /shared/venv/bin/python \
    --provision-hooks agentbox.applications.container_pool:StockContainerHooks \
    --provision-hooks-kwargs '{"sif_dir": "/shared/sif", "limits": true}' \
    --max-containers-per-host 64 --service-file /shared/run1.service.json \
    --idle-timeout 3600
```

- Give the workers a `--time` as long as the RL job's: they expire at their limit (4 hours
  by default), and the pool stops once they're all gone.
- The pool also stops after `--idle-timeout` seconds without requests: keep that above
  the RL job's longest phase without container calls. Run one pool per RL run; it's sized
  for one.
- A run's containers are released when its rollout workers close. If the RL job dies
  without closing (killed, a node lost), its containers keep their slots: restart the pool
  before resubmitting.

```bash
sbatch agentbox-pool.sbatch
AGENTBOX_CONTAINER_POOL_FILE=/shared/run1.service.json python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm
```

The rollout workers wait up to 30 minutes for the pool.

### Colocated

```bash
AGENTBOX_SIF_DIR=/shared/sif python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm
```

### Check it's working

- The standalone pool logs `container pool listening on ...`, then `worker <host> serves
  containers` per worker. If colocated, the RL job logs `AgentBox container pool on 6
  hosts, 1248 slots`.
- Each rollout worker logs `rollout worker <r>: AgentBox container pool with <h> hosts,
  <s> slots`.
- Training steps log `Train | Step: <n>` with `rollout_reward/_mean`, about every 13
  minutes if colocated; rollouts are in `outputs/rl/<run>/rollout_samples.jsonl`.

### Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'rl'` | `export PYTHONPATH=<repo>/examples` before submitting |
| `standalone recipes need AGENTBOX_CONTAINER_POOL_FILE` | Set it to the pool's `--service-file` path |
| The rollout workers give up waiting for the pool | The pool job is still pending, or its `--service-file` isn't on shared storage |
| `no prebuilt SIF for <image>` | Pull or build that task's SIF ([Task images](#task-images)) |
| `this host can't see <sif_dir>/<arch>` | `sif_dir` must be at the same path on every host, with a directory per architecture |
| Containers fail to start with a cgroup error | The hosts can't enforce the caps: see [Isolation](#isolation) |
| Every reward is 0 | Containers can't reach the rollout workers on ports 30100+, or images lack their graders' imports |
| Job steps misbehave with proxy or `UCX_*` settings | Submit from a clean shell: `sbatch` exports interactive sessions' variables into the job |
| TitanRL's NIXL weight sync fails | `export UCX_TLS=rc,cuda_copy,self,sm` (`UCX_TLS=tcp` is rejected with GPUs present) |
| `endpoint proc query timed out` on a dual-stack cluster | `AGENTBOX_BIND_TO=::`, so Monarch's workers listen on IPv6 too |

## Other hardware

The colocated recipe is sized for GB300 hosts (4 GPUs, 144 CPUs and ~855 GiB of memory
each). Elsewhere, edit it in `recipes.py`: keep one trainer host, drop generator hosts
(`num_generators`), and lower the batch and `max_containers_per_host` together. Rollouts
that wait for a container slot count against Verifiers' 30-minute setup timeout; above
~200 containers per host, CPU runs out first.

## Isolation

| Aspect | How |
| --- | --- |
| Filesystem, `/tmp`, `$HOME`, PIDs, IPC | AgentBox default `--containall` |
| User | root via `--fakeroot`, mapped to the job's user |
| Writable layer | per-container overlay directory on node-local disk, removed at release |
| Network | a [private network](../../../src/agentbox/applications/private_network/README.md): only clients that honor `HTTP(S)_PROXY` get out, through a per-host proxy; DNS, ssh and UDP don't work. Not an egress filter: the proxy reaches whatever its host can |
| GPUs | none |
| CPU, memory | with caps on: the task's declared CPUs and 1.5x its declared memory + 4 GiB (7 / 10 / 16 GiB for 2 / 4 / 8 GiB tasks; 2 GiB when a task declares none), swap off |

Colocated caps every container by default (`AGENTBOX_CONTAINER_LIMITS=0` turns it off); the
standalone batch script turns caps on with `"limits": true`. A container over its memory
cap is OOM-killed alone instead of starving its neighbours. The hosts must enforce the caps
(see [CPU and memory limits](../../../docs/containers.md#cpu-and-memory-limits)); if your
site delegates cgroups to a job step only when `srun` gets a setting, pass it with the
pool's `--extra-srun-env NAME=VALUE` (standalone) or `AGENTBOX_LAUNCHER_ENV=NAME=VALUE`
(colocated).

## Known limits

- The caps cover every process in a container, so at its memory cap the OOM killer can also
  pick the agent's harness or the container's own filesystem process, ending its rollout.
- Caps limit each container, not their sum: 208 containers at a 2 GiB task's 7 GiB cap can
  use more memory than a GB300 host has, before the trainer's share. The measured runs
  peaked at ~230 of ~855 GiB on the busiest host; the pool has no per-host memory budget.
- Caps cover CPU and memory, not the number of processes: a container that forks without
  bound can exhaust its host's process limit and take down the host's other containers and
  its AgentBox worker.
- Every container command goes through the pool's one service process; if colocated,
  that's the TitanRL controller's event loop.
