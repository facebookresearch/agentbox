# AgentBox containers for RL frameworks

Agentic RL with AgentBox: every rollout runs in its own AgentBox container. This
directory has one example per RL framework; the parts that don't depend on the
framework are AgentBox applications.

| Piece | What it is |
| --- | --- |
| [`titan_rl/`](titan_rl/README.md) | TitanRL's TerminalBench recipe with every rollout in an AgentBox container. Start here |
| [Container pool](../../src/agentbox/applications/container_pool/README.md) | Owns the hosts and leases containers to rollouts over a REST API |
| [Verifiers runtime](../../src/agentbox/applications/verifiers_runtime/README.md) | A Verifiers runtime whose rollouts run in containers leased from the pool |

## Task images

The pool's `StockContainerHooks` start each task's container from its Docker image:
pulled as `docker://<image>` on the host when the container starts, or, with `sif_dir`
set, from a prebuilt SIF (an Apptainer image file) in a shared directory laid out as the
[container pool README](../../src/agentbox/applications/container_pool/README.md#provision-hooks)
describes; then every task needs its SIF. Prebuild the SIFs when:

- **No published image matches the hosts' architecture** (e.g. aarch64 hosts, x86_64-only
  images): build native images from the task sources (e.g. `docker buildx build
  --platform linux/arm64`, then `apptainer build <sif> docker-daemon://<tag>`).
- **A task doesn't set its working directory** (Harbor: `workdir` in `task.toml`): a
  pulled image runs its commands in `/`. A `<image key>.json` file next to the SIF,
  `{"workdir": "<WORKDIR>"}`, gives its image's `WORKDIR` (`docker inspect` or
  `skopeo inspect` show it).

`apptainer pull <sif> docker://<image>` makes the SIF of a published image;
`StockContainerHooks.sif_path(sif_dir, arch, image)` gives each image's SIF path (`arch`
as `uname -m` prints it).

An image you build must also have every package its task's grader imports: a grader that
can't import scores 0 like a failed task. Check each image by grading its untouched task:
it should score 0 from failed assertions, with no `ModuleNotFoundError` in the grader's
output.
