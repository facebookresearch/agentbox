# AgentBox sandboxes for RL frameworks

This directory shows AgentBox as the sandbox for agentic RL: every rollout runs in
its own AgentBox container. It holds framework-agnostic helpers (`common/`) and one
directory per RL framework.

| Path | What it is |
| --- | --- |
| `common/build_images.py` | Builds task images (SIFs) from TerminalBench Dockerfiles and TMax `setup.sh`, per architecture |

More frameworks (Miles, prime-rl) are planned. The helpers here use only public
AgentBox APIs. Run from the repo root (or put it on `PYTHONPATH`) so `rl.*`
imports.

## Task images

Agent tasks ship as Docker images, but AgentBox runs SIFs, and TerminalBench's
published images are amd64-only. `build_images.py` builds SIFs from task sources on
a node of the target architecture:

- TerminalBench 2.0: each task's `environment/Dockerfile` is converted to an
  Apptainer definition (multi-stage builds, `COPY --from` a stage or an image,
  every RUN/COPY replayed in order).
- TMax: every image is `ubuntu:22.04` plus the task's `setup.sh` from AI2's
  `task-data.tar.gz`.
- Every image gets `tmux`/`asciinema` (Harbor's agent setup expects them) and apt
  configured to download as root (some clusters only give the submitting uid
  egress).

```bash
python -m rl.common.build_images --dataset tb2 \
    --tasks ~/.cache/harbor/local_terminal-bench-2-0 --out $SIF_DIR --check
python -m rl.common.build_images --dataset tmax \
    --tasks ~/.cache/harbor/local_tmax_v1 --tmax-task-data task-data.tar.gz \
    --out $SIF_DIR --only touched_tasks.txt --check
```

Images land at `$SIF_DIR/<arch>/<image key>.sif` (image key: the task's Docker
image with `/` and `:` replaced by `_`) with a `.json` sidecar holding the task's
working directory, which TerminalBench's `task.toml` doesn't record. `--check`
grades each image in an AgentBox container: TerminalBench runs the reference
solution and expects reward 1, TMax (no reference solutions) expects a clean 0 on
the untouched task.

On fair-cw (domain-allowlisted egress) 82 of 89 TerminalBench 2.0 images build; the
7 failures are blocked downloads (notofonts.github.io, distro.ibiblio.org,
archive.org), the EOL Debian bullseye-security archive and a deleted GitHub repo.
All 32 local TMax tasks build on both aarch64 and x86_64.
