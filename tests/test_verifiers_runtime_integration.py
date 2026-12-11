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


"""The Verifiers runtime end to end: a Harbor task graded through a container pool.

A synthetic TerminalBench-style task (``python:3.12-slim``) runs its reference
solution through :class:`~agentbox.applications.verifiers_runtime.AgentBoxBackend`
on a container pool in this process with ``StockContainerHooks``, and Verifiers'
Harbor grading must score it 1.0. Needs Verifiers 0.5.0, Harbor, and Apptainer
with ``--fakeroot`` (skipped without them).
"""

from __future__ import annotations

import asyncio
import shutil
import textwrap
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("verifiers.v1")
pytest.importorskip("harbor")
if shutil.which("apptainer") is None:
    pytest.skip("needs Apptainer", allow_module_level=True)

from agentbox.actors.machine import Machine  # noqa: E402
from agentbox.applications import verifiers_runtime  # noqa: E402
from agentbox.applications.container_pool import (  # noqa: E402
    POOL_FILE_ENV,
    POOL_TOKEN_ENV,
    POOL_URL_ENV,
    start_container_pool,
    StockContainerHooks,
)

pytestmark = pytest.mark.integration

BLOB = bytes([0, 255, 254, 10])

TEST_SH = r"""#!/bin/bash
mkdir -p /logs/verifier
printf 'grader output that is not UTF-8: \377\376\n'
if [ "$(cat /app/out/answer.txt)" = 42 ] && cmp -s /solution/data/blob.bin <(printf '\000\377\376\n'); then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""


def make_task(root: Path) -> Path:
    """A Harbor task whose reference solution writes /app/out/answer.txt."""
    task = root / "synthetic-task"
    (task / "solution" / "data").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        textwrap.dedent(
            """\
            version = "1.0"

            [verifier]
            timeout_sec = 120.0

            [agent]
            timeout_sec = 120.0

            [environment]
            docker_image = "python:3.12-slim"
            cpus = 1
            memory = "1G"
            """
        )
    )
    (task / "instruction.md").write_text("Write 42 to /app/out/answer.txt.\n")
    (task / "solution" / "solve.sh").write_text(
        "mkdir -p /app/out && echo 42 > /app/out/answer.txt\n"
    )
    (task / "solution" / "data" / "blob.bin").write_bytes(BLOB)
    (task / "tests" / "test.sh").write_text(TEST_SH)
    return task


class TraceStub:
    """The parts of a Verifiers trace that ``HarborTask.solved`` touches."""

    def __init__(self) -> None:
        self.info: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}

    def record_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics.update(metrics)


async def test_reference_solution_is_graded_through_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from monarch.actor import this_host
    from verifiers.v1.runtimes import provision_backend
    from verifiers.v1.tasksets.harbor.taskset import (
        HarborConfig,
        HarborTask,
        parse_task,
    )
    from verifiers.v1.utils.compile import resolve_runtime_config

    task_dir = make_task(tmp_path)
    harbor = HarborConfig()
    task = HarborTask(parse_task(task_dir, 0, harbor), harbor.task)

    procs = this_host().spawn_procs(name="agentbox_test_verifiers")
    machine = await Machine.acreate(procs)
    hooks = StockContainerHooks(  # no sif_dir: pulls the task's image
        private_network=False,
        overlay_root=str(tmp_path / "overlays"),
    )
    handle = await start_container_pool(
        [machine], provision_hooks=hooks, host="127.0.0.1"
    )
    monkeypatch.delenv(POOL_FILE_ENV, raising=False)
    monkeypatch.setenv(POOL_URL_ENV, handle.url)
    monkeypatch.setenv(POOL_TOKEN_ENV, handle.token)
    await verifiers_runtime.aclose_client()
    try:
        config = resolve_runtime_config(verifiers_runtime.AgentBoxRuntimeConfig(), task)
        assert config.image == "python:3.12-slim" and config.cpu == 1
        async with provision_backend(config, name="synthetic") as backend:
            runtime = backend.bind()
            solution = task_dir / "solution"
            for path in sorted(solution.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(solution)
                    await runtime.write(f"/solution/{rel}", path.read_bytes())
            solve = await runtime.run(["bash", "/solution/solve.sh"], {})
            assert solve.exit_code == 0, solve
            reward = await task.solved(runtime, TraceStub())  # type: ignore[arg-type]
        if isinstance(reward, dict):
            reward = reward["reward"]
        assert reward == 1.0
        # Teardown released the container (the service stops it in the background).
        for _ in range(120):
            if handle.status().in_use == 0:
                break
            await asyncio.sleep(0.5)
        assert handle.status().in_use == 0
    finally:
        await verifiers_runtime.aclose_client()
        await handle.ashutdown()
        await machine.arelease()
        await procs.stop()
