# AgentBox containers for RL frameworks

This directory shows AgentBox for agentic RL: every rollout runs in its own
AgentBox container. It has one directory per RL framework; the
framework-agnostic pieces are AgentBox applications.

| Piece | What it is |
| --- | --- |
| [`titan_rl/`](titan_rl/README.md) | TitanRL's TerminalBench recipe with every rollout in an AgentBox container |
| [Container pool](../../src/agentbox/applications/container_pool/README.md) | Owns the hosts and the containers; rollouts lease containers from it over its REST API. Its `StockContainerHooks` give each container its task's prebuilt SIF, a writable overlay and a private network |
| [Verifiers runtime](../../src/agentbox/applications/verifiers_runtime/README.md) | The Verifiers runtime the examples use: a container per rollout, leased from the pool |

More frameworks (Miles, prime-rl) are planned. Put `examples/` on `PYTHONPATH`
(e.g. `PYTHONPATH=<repo>/examples`) so `rl.*` imports.

## Setup: task images

The pool's `StockContainerHooks` start each task from a prebuilt SIF of its Docker
image, in a shared directory (`sif_dir`, e.g. `/shared/sif`) laid out as the
[container pool README](../../src/agentbox/applications/container_pool/README.md#provision-hooks)
describes: `/shared/sif/<arch>/<image key>.sif`, with an optional
`<image key>.json` sidecar holding the working directory. TerminalBench's
`task.toml` doesn't record the working directory, so write the sidecars; without
one, commands run in `/`.

- **amd64 hosts:** pull the published images, e.g. `apptainer pull
  /shared/sif/x86_64/<key>.sif docker://<image>`, and write each sidecar from
  the image's `WORKDIR` (`docker inspect` or `skopeo inspect` show it). Or start
  the hooks with `"require_sif": false` to pull `docker://<image>` on the hosts
  on demand, without a recorded working directory.
- **arm64 hosts:** the published task images are amd64-only. Build native images
  from the task sources on an arm64 node into `/shared/sif/aarch64/`, with the
  same names. TerminalBench tasks have an `environment/Dockerfile`; a TMax image
  is `ubuntu:22.04` plus the task's `setup.sh` from AI2's task data. For example,
  use `docker buildx build --platform linux/arm64` and `apptainer build
  <key>.sif docker-daemon://<tag>`, or an Apptainer definition written from the
  Dockerfile.

A TMax image also needs what its grader imports. A task's `tests/test.sh` writes
a pytest file and runs `python3 -m pytest` on it without installing anything,
and many graders import packages the task's `setup.sh` doesn't install (82 of
the first 500 TMax tasks: `requests`, `numpy`, `pandas`, `scipy`,
`scikit-learn`, ...); AI2's amd64 images have them. Install `pytest` and each
grader's imports in its image. A grader that can't import scores 0, like a
failed task, so a missing package silently zeroes a task's reward: check each
image by grading its untouched task, which should score 0 from failed
assertions, with no `ModuleNotFoundError` in the grader's output.

Build an image for every task in the training set. TitanRL's
`torchtitan/rl/examples/verifiers/terminal_bench/prepare_tmax.py` exports TMax
tasks as a Harbor dataset (its usage example exports 500 with `--limit 500`);
in our runs, a training set of a few dozen tasks was too small to show learning.

Harbor's agent setup expects `tmux` and `asciinema` in the image; add them to
images that lack them.

## Setup: a standalone container pool

In mode A the container pool runs as its own Slurm job next to the RL job (the
[container pool README](../../src/agentbox/applications/container_pool/README.md)
has the `serve` options). A batch script along these lines works; adapt the
partitions, account and sizes:

```bash
#!/bin/bash
#SBATCH --job-name=agentbox-pool --partition=<partition> --account=<account>
#SBATCH --cpus-per-task=8 --mem=32G --time=2-00:00:00 --signal=B:TERM@60
# Interactive shells export proxies and UCX settings that compute nodes can't
# use, and the workers inherit them.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
unset UCX_TLS UCX_NET_DEVICES
exec /shared/venv/bin/python -m agentbox.applications.container_pool serve \
    --manager slurm --num-workers 8 --partition <worker partition> \
    --account <account> --whole-node --python-exe /shared/venv/bin/python \
    --provision-hooks agentbox.applications.container_pool:StockContainerHooks \
    --provision-hooks-kwargs '{"sif_dir": "/shared/sif", "limits": true}' \
    --max-containers-per-host 64 --service-file /shared/run1.service.json \
    --idle-timeout 3600
```

- `exec` the service: `--signal=B:` signals only the batch shell, so the
  service has to replace it to get the `SIGTERM` and stop its containers and workers.
- The venv must match the workers' CPU architecture (`--python-exe`). The RL job
  only speaks HTTP to the pool, so its own environment is independent of it.
- Run one pool per RL run. It stops, removing the service file, on `scancel` or
  after `--idle-timeout` seconds without requests: keep that above the RL job's
  longest phase without container calls.
- `"limits": true` caps each container at its task's CPUs and memory (see the
  [TitanRL example](titan_rl/README.md#per-container-caps)). The workers must be able
  to enforce cgroup limits; if your site delegates cgroups to a job step only
  when a setting is passed to `srun`, add `--extra-srun-env NAME=VALUE`. Drop
  `"limits": true` on hosts that can't enforce them.

## Container service

RL frameworks run rollouts in many processes. Instead of every process owning
AgentBox machines, one AgentBox container pool owns the hosts and the containers, and
rollouts lease containers from it over its REST API:

```python
from agentbox.applications.container_pool import ContainerPoolClient, ContainerSpec

# Reads $AGENTBOX_CONTAINER_POOL_FILE.
async with await ContainerPoolClient.afrom_env(wait=600) as client:
    ref = await client.aacquire_container(
        ContainerSpec(image="alexgshaw/fix-git:20251031", cpus=1, memory_gb=2)
    )
    result = await ref.arun(["bash", "-lc", "git status"])
    await client.arelease_container(ref)
```

With `StockContainerHooks` the pool turns the task's Docker image name into a container:
the prebuilt SIF for the host's architecture (and its recorded working
directory), a writable overlay, and a private network. Run the pool as its own
job (see above), or inside a Monarch program with `start_container_pool`.
