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

"""Build every TitanRL AgentBox recipe (needs torchtitan, its recipes, verifiers)."""

from __future__ import annotations

import pytest

pytest.importorskip("verifiers")
pytest.importorskip("torchtitan.rl")
pytest.importorskip("torchtitan_recipes.rl.verifiers_terminal_bench")

from rl.titan_rl import recipes  # noqa: E402
from torchtitan_recipes.rl.verifiers_terminal_bench import (  # noqa: E402
    rl_grpo_qwen35_9b_terminal_bench,
)

RECIPES = [
    "rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm",
    "rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm",
]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTBOX_SIF_DIR", "/sif")
    monkeypatch.setenv("AGENTBOX_CONTAINER_POOL_FILE", "/tmp/run.service.json")


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_uses_agentbox(name: str) -> None:
    from agentbox.applications.verifiers_runtime import AgentBoxRuntimeConfig
    from rl.titan_rl.actor_system import ColocatedActorSystem
    from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker
    from torchtitan.rl.actors.monarch.system import MonarchActorSystem

    config = getattr(recipes, name)()
    worker = config.rollouter.worker
    assert isinstance(worker, AgentBoxVerifiersRolloutWorker.Config)
    assert isinstance(worker.environment.agent.runtime, AgentBoxRuntimeConfig)
    assert worker.environment.agent.timeout.setup == recipes.SETUP_TIMEOUT
    if "standalone" in name:
        assert worker.service_file == "/tmp/run.service.json"
        assert type(config.actor_system) is MonarchActorSystem.Config
    else:
        assert worker.service_file is None
        assert type(config.actor_system) is ColocatedActorSystem.Config
        assert config.actor_system.sif_dir == "/sif"
        assert config.actor_system.max_containers_per_host == 208
        assert config.actor_system.trainer_hosts
        # 1 trainer host (4 GPUs) and 5 generator hosts (20 single-GPU generators).
        assert config.trainer.parallelism.data_parallel_shard_degree == 4
        assert config.num_generators == 20
        assert config.rollouter.worker_close_timeout_s == 600
        loop = config.async_loop
        in_flight = loop.num_prompts_per_train_step * loop.num_samples_per_prompt
        assert in_flight * (loop.target_offpolicy_steps + 1) == 2048
    env = config.launcher.env
    assert env["AGENTBOX_SIF_DIR"] == "/sif"
    assert env["AGENTBOX_CONTAINER_POOL_FILE"] == "/tmp/run.service.json"
    assert config.launcher.bind_to is None
    # Validation as TitanRL's recipe has it.
    titan = rl_grpo_qwen35_9b_terminal_bench()
    assert config.async_loop.validation == titan.async_loop.validation


def test_bind_to_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTBOX_BIND_TO", "::")
    config = recipes.rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm()
    assert config.launcher.bind_to == "::"


def test_launcher_env_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTBOX_LAUNCHER_ENV", "SITE_OPT_IN=1, B=x=y")
    for name in RECIPES:
        env = getattr(recipes, name)().launcher.env
        assert env["SITE_OPT_IN"] == "1" and env["B"] == "x=y"
    monkeypatch.setenv("AGENTBOX_LAUNCHER_ENV", "NOVALUE")
    with pytest.raises(ValueError, match="AGENTBOX_LAUNCHER_ENV"):
        recipes.rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm()


def test_container_limits_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm"
    assert getattr(recipes, name)().actor_system.container_limits  # on by default
    monkeypatch.setenv("AGENTBOX_CONTAINER_LIMITS", "0")
    assert not getattr(recipes, name)().actor_system.container_limits


def test_standalone_needs_a_service_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTBOX_CONTAINER_POOL_FILE")
    with pytest.raises(ValueError, match="AGENTBOX_CONTAINER_POOL_FILE"):
        recipes.rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm()
