# Examples

The scripts under [`examples`](../examples) are executable documentation. Each
has a module docstring with usage and success criteria; run it with `--help`
for options.

| Example | Needs | Focus |
| --- | --- | --- |
| [`machine_demo.py`](../examples/machine_demo.py) | nothing | `run`/`arun`, `spawn` (pipes and PTY), `upload`/`download` on a local worker |
| [`tty_terminal.py`](../examples/tty_terminal.py) | nothing (Apptainer with `--image`) | Interactive or one-shot remote terminal over a PTY |
| [`container_demo.py`](../examples/container_demo.py) | Apptainer | Container commands, interactive shell, files, overlays, GPUs |
| [`cgroup_demo.py`](../examples/cgroup_demo.py) | Apptainer, Linux cgroup v2, prebuilt Python SIF | CPU and memory limits on a local or Slurm worker |

## Agent harnesses

[`examples/harnesses`](../examples/harnesses) runs complete agent CLIs inside a
container. Each script installs its CLI with the vendor's installer and, with
`--prompt`, runs one headless task. The Claude Code and Codex examples keep the
real provider key on the worker host in a LiteLLM proxy
([`host_llm_bridge.py`](../examples/harnesses/host_llm_bridge.py)); the
container only receives a per-run bridge credential. The Muse Code example
passes `META_API_KEY` to the `muse exec` process inside the container.

| Example | Needs | Harness |
| --- | --- | --- |
| [`claude_container.py`](../examples/harnesses/claude_container.py) | Apptainer, `ANTHROPIC_API_KEY` for `--prompt` | Anthropic's Claude Code |
| [`codex_container.py`](../examples/harnesses/codex_container.py) | Apptainer, `OPENAI_API_KEY` for `--prompt` | OpenAI's Codex CLI |
| [`muse_container.py`](../examples/harnesses/muse_container.py) | Apptainer, `META_API_KEY` for `--prompt` | Meta's [Muse Code](https://dev.meta.ai/) |

## RL containers

[`examples/rl/`](../examples/rl/README.md) holds AgentBox helpers for RL frameworks and one example per
framework. [`examples/rl/titan_rl`](../examples/rl/titan_rl) plugs AgentBox into
[TitanRL](https://github.com/pytorch/torchtitan)'s TerminalBench recipe as the
per-rollout sandbox, leasing boxes from an AgentBox container pool that runs either
as its own job or colocated on the generator hosts. See its [README](../examples/rl/titan_rl/README.md).

| Example | Needs | Focus |
| --- | --- | --- |
| [`examples/rl/titan_rl`](../examples/rl/titan_rl) | Slurm, Apptainer with fakeroot, TitanRL + Verifiers 0.5.0, GPUs | Per-rollout containers with a private network |

[`ci`](../ci) holds the container smoke tests that CI runs
against a cached SIF; pass `--local` to run them against
`docker://python:3.12-slim`.
