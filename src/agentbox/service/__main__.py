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


"""``python -m agentbox.service serve``: run a standalone container service.

Example (Slurm workers, token written for clients)::

    python -m agentbox.service serve --manager slurm --num-workers 8 \\
        --partition cpu --account myacct --time 04:00:00 --whole-node \\
        --hooks mypkg.hooks:MyHooks --hooks-kwargs '{"sif_dir": "/data/sifs"}' \\
        --token-file /shared/run1.token --idle-timeout 1800
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import sys
from collections.abc import Callable, Sequence
from typing import Any

from agentbox.service._types import ServiceConfig
from agentbox.service.hooks import ContainerHooks


def load_hooks(
    spec: str | None, kwargs: dict[str, Any] | None = None
) -> ContainerHooks | None:
    """Load ``module:attr``: a :class:`ContainerHooks` instance, or a class/factory."""
    if not spec:
        return None
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"--hooks must look like module:attr, got {spec!r}")
    if not isinstance(kwargs or {}, dict):
        raise TypeError(f"--hooks-kwargs must be a JSON object, got {kwargs!r}")
    target = getattr(importlib.import_module(module_name), attr)
    if isinstance(target, ContainerHooks):
        if kwargs:
            raise TypeError(f"{spec} is a hooks instance; it takes no --hooks-kwargs")
        return target
    hooks = target(**(kwargs or {}))
    if not isinstance(hooks, ContainerHooks):
        raise TypeError(
            f"{spec} did not produce a ContainerHooks, got {type(hooks).__name__}"
        )
    return hooks


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agentbox.service")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run a container service")
    serve.add_argument("--manager", choices=("local", "slurm"), default="local")
    serve.add_argument("--num-workers", type=int, default=1)
    serve.add_argument("--token-file", required=True)
    serve.add_argument("--hooks", help="module:attr of a ContainerHooks (or factory)")
    serve.add_argument("--hooks-kwargs", default="{}", help="JSON keyword arguments")
    defaults = ServiceConfig()
    serve.add_argument(
        "--max-containers-per-host", type=int, default=defaults.max_containers_per_host
    )
    serve.add_argument("--max-cpus-per-host", type=float)
    serve.add_argument("--max-memory-gb-per-host", type=float)
    serve.add_argument("--task-pool-capacity", type=int)
    serve.add_argument(
        "--max-dead-fraction", type=float, default=defaults.max_dead_fraction
    )
    serve.add_argument("--default-max-age", type=float)
    serve.add_argument("--idle-timeout", type=float)
    serve.add_argument("--startup-timeout", type=float)
    serve.add_argument("--replace-dead-workers", action="store_true")
    slurm = serve.add_argument_group("Slurm workers (--manager slurm)")
    slurm.add_argument("--partition")
    slurm.add_argument("--account")
    slurm.add_argument("--qos")
    slurm.add_argument("--time", default="04:00:00", help="worker time limit")
    slurm.add_argument("--cpus-per-task", type=int, default=4)
    slurm.add_argument("--gpus-per-node", type=int, default=0)
    slurm.add_argument("--mem")
    slurm.add_argument("--whole-node", action="store_true")
    slurm.add_argument("--exclusive", action="store_true")
    slurm.add_argument("--job-name", default="agentbox-worker")
    slurm.add_argument("--worker-logs", help="directory for worker logs")
    slurm.add_argument("--extra-slurm-arg", action="append", default=[])
    slurm.add_argument("--extra-srun-arg", action="append", default=[])
    slurm.add_argument("--python-exe", help="Python of the workers")
    return parser


def _manager_factory(args: argparse.Namespace) -> Callable[[Any], Any]:
    from agentbox.actors.manager import AgentBoxManager

    if args.manager == "local":
        from agentbox.service.client import _ensure_transport

        # Clients on other hosts must reach the service: TCP before Monarch starts.
        _ensure_transport()

        def local(on_failure: Any) -> Any:
            return AgentBoxManager.create_local(
                num_workers=args.num_workers, on_machine_failure=on_failure
            )

        return local

    from agentbox.actors.resource_managers.slurm_array import SlurmAllocation

    allocation = SlurmAllocation(
        cpus_per_task=args.cpus_per_task,
        gpus_per_node=args.gpus_per_node,
        partition=args.partition,
        time_limit=args.time,
        qos=args.qos,
        account=args.account,
        exclusive=args.exclusive,
        mem=args.mem,
        extra_slurm_args=tuple(args.extra_slurm_arg),
        extra_srun_args=tuple(args.extra_srun_arg),
        job_name=args.job_name,
        worker_logs_base_path=args.worker_logs,
        whole_node=args.whole_node,
    )

    def slurm(on_failure: Any) -> Any:
        return AgentBoxManager.create_slurm(
            allocation=allocation,
            num_workers=args.num_workers,
            python_exe=args.python_exe,
            on_machine_failure=on_failure,
        )

    return slurm


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from agentbox.service.runner import serve

    hooks = load_hooks(args.hooks, json.loads(args.hooks_kwargs))
    config = ServiceConfig(
        max_containers_per_host=args.max_containers_per_host,
        max_cpus_per_host=args.max_cpus_per_host,
        max_memory_gb_per_host=args.max_memory_gb_per_host,
        task_pool_capacity=args.task_pool_capacity,
        max_dead_fraction=args.max_dead_fraction,
        default_max_age=args.default_max_age,
    )
    return asyncio.run(
        serve(
            _manager_factory(args),
            num_workers=args.num_workers,
            token_file=args.token_file,
            hooks=hooks,
            config=config,
            idle_timeout=args.idle_timeout,
            startup_timeout=args.startup_timeout,
            replace_dead_workers=args.replace_dead_workers,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
