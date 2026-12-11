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
   port.

The service runs as its own job (see ``examples/rl/README.md``); the
actor system stays TitanRL's.

Usage (from the agentbox repo root, so ``rl.titan_rl`` imports)::

    PYTHONPATH=. python -m torchtitan.rl.actors.monarch.launcher.submit \\
        --module rl.titan_rl.recipes \\
        --config rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm

Environment variables (recipes are zero-argument functions):

* ``AGENTBOX_CONTAINER_POOL_FILE``: service file of the standalone service (its URL
  and token); rollout workers wait for the service to come up.
* ``AGENTBOX_TRAIN_DATASET`` / ``AGENTBOX_VALIDATION_DATASET``: Harbor dataset
  ids, defaulting to ``local/tmax@v1`` and ``local/terminal-bench-2-0``.
* ``AGENTBOX_BIND_TO``: address the Monarch workers listen on (TitanRL's
  ``SlurmLauncher`` ``bind_to``), e.g. ``::`` on dual-stack clusters, where a
  hostname resolves to IPv6 first.
* ``AGENTBOX_LAUNCHER_ENV``: ``NAME=VALUE[,NAME=VALUE...]`` added to the
  environment TitanRL's ``SlurmLauncher`` exports to the job's hosts: settings
  the job's steps need at your site (e.g. a Slurm plugin's opt-in).
"""

from __future__ import annotations

import dataclasses
import os
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.rl.actors.monarch.launcher.base import MonarchControllerWithLauncher
    from torchtitan.rl.controller.controller import Controller

Mode = Literal["standalone"]

DEFAULT_TRAIN_DATASET = "local/tmax@v1"
DEFAULT_VALIDATION_DATASET = "local/terminal-bench-2-0"

# Verifiers' setup timeout (TitanRL's recipe: 600 s). Setup includes leasing and
# starting the container and installing the harness's dependencies in it; when
# many containers download them at once, that can take minutes.
SETUP_TIMEOUT = 1800.0


def _with_agentbox(config: Controller.Config, *, mode: Mode) -> Controller.Config:
    """Return *config* with AgentBox as runtime and rollout worker."""
    from agentbox.applications.verifiers_runtime import AgentBoxRuntimeConfig
    from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker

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

    Up to ~1536 live containers (12 prompts x 32 samples x 4 in flight): size the
    standalone service's workers for that.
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
    return _with_agentbox(config, mode=mode)


def rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm() -> (
    MonarchControllerWithLauncher.Config
):
    """9B recipe on Slurm (16 GPUs) with a standalone AgentBox service."""
    return _slurm(_qwen35_9b("standalone"), mode="standalone")
