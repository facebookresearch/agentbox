# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TitanRL TerminalBench recipes that run every rollout in an AgentBox container.

Each recipe starts from TitanRL's own TerminalBench recipe
(``torchtitan_recipes.rl.verifiers_terminal_bench``) and swaps:

1. the agent's runtime: ``vf.DockerConfig()`` becomes
   :class:`agentbox.applications.verifiers_runtime.AgentBoxRuntimeConfig`, which leases a
   container per rollout from an AgentBox container pool;
2. the rollout worker: :class:`rl.titan_rl.worker.AgentBoxVerifiersRolloutWorker`,
   which connects to the service and serves the model endpoint on a routable
   port;
3. in colocated mode only, the actor system:
   :class:`rl.titan_rl.actor_system.ColocatedActorSystem` starts the service on
   the generator hosts. In standalone mode the service runs as its own job
   (see ``examples/rl/README.md``) and the actor system stays TitanRL's.

Usage (from the agentbox repo root, so ``rl.titan_rl`` imports)::

    PYTHONPATH=. python -m torchtitan.rl.actors.monarch.launcher.submit \\
        --module rl.titan_rl.recipes \\
        --config rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm

Environment variables (recipes are zero-argument functions):

* ``AGENTBOX_CONTAINER_POOL_FILE``: service file of the standalone service (its URL
  and token; standalone recipes); rollout workers wait for the service to
  come up.
* ``AGENTBOX_SIF_DIR``: root of the task SIFs (see ``examples/rl/README.md``)
  (colocated recipes; the standalone service gets it through
  ``--provision-hooks-kwargs``).
* ``AGENTBOX_TRAIN_DATASET`` / ``AGENTBOX_VALIDATION_DATASET``: Harbor dataset
  ids, defaulting to ``local/tmax@v1`` and ``local/terminal-bench-2-0``.
* ``AGENTBOX_BIND_TO``: address the Monarch workers listen on (TitanRL's
  ``SlurmLauncher`` ``bind_to``), e.g. ``::`` on dual-stack clusters, where a
  hostname resolves to IPv6 first.
* ``AGENTBOX_LAUNCHER_ENV``: ``NAME=VALUE[,NAME=VALUE...]`` added to the
  environment TitanRL's ``SlurmLauncher`` exports to the job's hosts: settings
  the job's steps need at your site (e.g. a Slurm plugin's opt-in, such as one
  for the cgroup delegation per-container caps need in colocated recipes).
* ``AGENTBOX_CONTAINER_LIMITS``: ``0`` turns per-container CPU and memory caps off in
  colocated recipes (e.g. on hosts that can't enforce cgroup limits); the
  standalone service sets them through ``--provision-hooks-kwargs``.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.rl.actors.monarch.launcher.base import MonarchControllerWithLauncher
    from torchtitan.rl.controller.controller import Controller

Mode = Literal["standalone", "colocated"]

DEFAULT_TRAIN_DATASET = "local/tmax@v1"
DEFAULT_VALIDATION_DATASET = "local/terminal-bench-2-0"

# Verifiers' setup timeout (TitanRL's recipe: 600 s). Setup includes leasing and
# starting the container and installing the harness's dependencies in it; when
# many containers download them at once, that can take minutes.
SETUP_TIMEOUT = 1800.0


def _with_agentbox(
    config: Controller.Config,
    *,
    mode: Mode,
    max_containers_per_host: int = 64,
    trainer_hosts: bool = False,
) -> Controller.Config:
    """Return *config* with AgentBox as runtime and rollout worker (and actor system)."""
    from agentbox.applications.verifiers_runtime import AgentBoxRuntimeConfig
    from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker
    from torchtitan.rl.actors.monarch.system import MonarchActorSystem

    worker = config.rollouter.worker
    environment = worker.environment
    timeout = environment.agent.timeout.model_copy(update={"setup": SETUP_TIMEOUT})
    agent = environment.agent.model_copy(
        update={"runtime": AgentBoxRuntimeConfig(), "timeout": timeout}
    )
    environment = environment.model_copy(update={"agent": agent})
    base_fields = {
        f.name: getattr(worker, f.name)
        for f in dataclasses.fields(worker)
        if f.init and f.name != "environment"
    }
    service_file = None
    if mode == "standalone":
        service_file = os.environ.get("AGENTBOX_CONTAINER_POOL_FILE")
        if not service_file:
            raise ValueError(
                "standalone recipes need AGENTBOX_CONTAINER_POOL_FILE (the service file "
                "written by python -m agentbox.applications.container_pool serve)"
            )
    config.rollouter.worker = AgentBoxVerifiersRolloutWorker.Config(
        **base_fields, environment=environment, service_file=service_file
    )
    if mode == "colocated":
        from rl.titan_rl.actor_system import ColocatedActorSystem

        base = config.actor_system
        base_fields = (
            {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
            if isinstance(base, MonarchActorSystem.Config)
            else {}
        )
        config.actor_system = ColocatedActorSystem.Config(
            **base_fields,
            sif_dir=os.environ.get("AGENTBOX_SIF_DIR", ""),
            max_containers_per_host=max_containers_per_host,
            trainer_hosts=trainer_hosts,
            container_limits=os.environ.get("AGENTBOX_CONTAINER_LIMITS", "1") != "0",
        )
    return config


def _launcher_env(text: str) -> dict[str, str]:
    """``AGENTBOX_LAUNCHER_ENV``: ``NAME=VALUE[,NAME=VALUE...]`` as a dict."""
    env: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise ValueError(
                f"AGENTBOX_LAUNCHER_ENV: expected NAME=VALUE, got {item!r}"
            )
        env[name] = value
    return env


def _slurm(
    config: Controller.Config, *, mode: Mode, gpus_per_node: int = 4
) -> MonarchControllerWithLauncher.Config:
    from torchtitan.rl.actors.monarch.launcher.base import MonarchControllerWithLauncher
    from torchtitan.rl.actors.monarch.launcher.slurm import SlurmLauncher

    env: dict[str, str] = {}
    for name in (
        "AGENTBOX_SIF_DIR",
        "AGENTBOX_CONTAINER_POOL_FILE",
        "AGENTBOX_TRAIN_DATASET",
        "AGENTBOX_VALIDATION_DATASET",
    ):
        if name in os.environ:
            env[name] = os.environ[name]
    env.update(_launcher_env(os.environ.get("AGENTBOX_LAUNCHER_ENV", "")))
    return MonarchControllerWithLauncher.Config.from_controller_config(
        config,
        launcher=SlurmLauncher.Config(
            gpus_per_node=gpus_per_node,
            env=env,
            bind_to=os.environ.get("AGENTBOX_BIND_TO") or None,
        ),
    )


def _qwen35_9b(mode: Mode) -> Controller.Config:
    """TitanRL's 9B TerminalBench recipe with AgentBox containers.

    Standalone: up to ~1536 live containers (12 prompts x 32 samples x 4 in
    flight); give the service that many slots (e.g. ``--num-workers 24
    --max-containers-per-host 64``).
    Colocated: tuned for throughput and utilization on GB300 nodes (4 GPUs, 144 CPUs
    and ~855 GiB of memory per host for the job), from multi-day runs on them. 6
    hosts: 1 trainer host (FSDP over its 4 GPUs, about half busy) and 5 generator
    hosts (20 single-GPU generators, ~75% busy), containers on all 6
    (``trainer_hosts``), up to 208 per host. 32 prompts x 16 samples with up to 3
    steps off-policy keep up to 128 groups (2048 rollouts) active; at most ~1250 are
    in flight at once, plus a validation every 20 steps. In those runs the busiest
    host peaked at ~230 GiB of memory and ~115 CPUs, and a step took ~13 minutes.
    Other hardware needs its own sizing (see the README's "Sizing (mode B)").
    Acquires that wait for a slot count against Verifiers' setup timeout.
    """
    from torchtitan_recipes.rl.verifiers_terminal_bench import (
        _terminal_bench_rollouter_config,
        rl_grpo_qwen35_9b_terminal_bench,
    )

    config = rl_grpo_qwen35_9b_terminal_bench()
    config.dump_folder = f"outputs/rl/qwen35_9b_terminal_bench_agentbox_{mode}"
    # TMax and TerminalBench 2.0 (TitanRL's default validates on TB 2.1).
    config.rollouter = _terminal_bench_rollouter_config(
        train_dataset=os.environ.get("AGENTBOX_TRAIN_DATASET", DEFAULT_TRAIN_DATASET),
        validation_dataset=os.environ.get(
            "AGENTBOX_VALIDATION_DATASET", DEFAULT_VALIDATION_DATASET
        ),
        max_context_length=131072,
        max_turns=120,
    )
    # A held-out curve, not just the first and last step.
    loop = config.async_loop
    config.async_loop = dataclasses.replace(
        loop, validation=dataclasses.replace(loop.validation, freq=10)
    )
    if mode == "colocated":
        # One trainer host is enough for the 9B model; the other 5 run generators,
        # one per GPU. In place: the model config was built with this parallelism.
        config.trainer.parallelism.data_parallel_shard_degree = 4
        config.num_generators = 20
        loop = config.async_loop
        config.async_loop = dataclasses.replace(
            loop,
            num_prompts_per_train_step=32,
            num_samples_per_prompt=16,
            target_offpolicy_steps=3,
            # A validation takes 2-4 hours beside training; every 10 steps they'd
            # run back to back.
            validation=dataclasses.replace(loop.validation, freq=20),
        )
        # At the end of a run, the rollout workers stop the containers of the ~1250
        # rollouts still in flight; TitanRL's 60 s default isn't enough for that
        # and leaves them to a failing teardown.
        config.rollouter = dataclasses.replace(
            config.rollouter, worker_close_timeout_s=600.0
        )
        return _with_agentbox(
            config, mode=mode, max_containers_per_host=208, trainer_hosts=True
        )
    return _with_agentbox(config, mode=mode)


def rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm() -> (
    MonarchControllerWithLauncher.Config
):
    """9B recipe on Slurm (16 GPUs) with a standalone AgentBox service."""
    return _slurm(_qwen35_9b("standalone"), mode="standalone")


def rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm() -> (
    MonarchControllerWithLauncher.Config
):
    """9B recipe on Slurm (16 GPUs) with AgentBox colocated on generator hosts."""
    return _slurm(_qwen35_9b("colocated"), mode="colocated")
