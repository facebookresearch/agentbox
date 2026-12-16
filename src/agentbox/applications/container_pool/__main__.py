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


"""python -m agentbox.applications.container_pool serve: run a pool's service.

Example (Slurm workers; clients read the service file):

    python -m agentbox.applications.container_pool serve \\
        --manager slurm --num-workers 8 \\
        --partition cpu --account myacct --time 04:00:00 --whole-node \\
        --provision-hooks mypkg.provision:MyHooks \\
        --provision-hooks-kwargs '{"sif_dir": "/data/sifs"}' \\
        --service-file /shared/run1.service.json --idle-timeout 3600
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

from agentbox.applications.container_pool._service import ProvisionHooks
from agentbox.applications.container_pool._types import ContainerPoolConfig


def load_provision_hooks(
    spec: str | None, kwargs: dict[str, Any] | None = None
) -> ProvisionHooks | None:
    """Load ``module:attr``: a :class:`ProvisionHooks`, or a class/factory of one."""
    if not spec:
        return None
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"--provision-hooks must look like module:attr, got {spec!r}")
    target = getattr(importlib.import_module(module_name), attr)
    if isinstance(target, ProvisionHooks):
        if kwargs:
            raise TypeError(f"{spec} is a ProvisionHooks instance; it takes no kwargs")
        return target
    hooks = target(**(kwargs or {}))
    if not isinstance(hooks, ProvisionHooks):
        raise TypeError(
            f"{spec} did not produce a ProvisionHooks, got {type(hooks).__name__}"
        )
    return hooks


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agentbox.applications.container_pool",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser(
        "serve",
        help="run a container pool",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    serve.add_argument(
        "--manager",
        choices=("local", "slurm"),
        default="local",
        help="where the workers run (default: local)",
    )
    serve.add_argument(
        "--num-workers", type=int, default=1, help="workers to lease (default: 1)"
    )
    serve.add_argument(
        "--service-file",
        required=True,
        help='where to write {"url", "token"} for clients',
    )
    serve.add_argument(
        "--host", default="0.0.0.0", help="address to bind (default: all interfaces)"
    )
    serve.add_argument(
        "--port", type=int, default=0, help="port to bind (0: any free one)"
    )
    serve.add_argument(
        "--provision-hooks",
        help="module:attr of a ProvisionHooks subclass, instance or factory",
    )
    serve.add_argument(
        "--provision-hooks-kwargs",
        default="{}",
        help="JSON keyword arguments for --provision-hooks",
    )
    defaults = ContainerPoolConfig()
    serve.add_argument(
        "--max-containers-per-host",
        type=int,
        default=defaults.max_containers_per_host,
        help=f"containers per worker (default: {defaults.max_containers_per_host})",
    )
    serve.add_argument(
        "--task-pool-capacity",
        type=int,
        help="concurrent commands per worker (default: 2 x max-containers-per-host + 8)",
    )
    serve.add_argument(
        "--idle-timeout",
        type=float,
        help="exit after this long without requests, while it has a worker "
        "(s; default: never)",
    )
    serve.add_argument(
        "--startup-timeout",
        type=float,
        help="exit if no client comes in this long (s; default: never)",
    )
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
    slurm.add_argument(
        "--extra-srun-env",
        action="append",
        default=[],
        type=_env_setting,
        metavar="NAME=VALUE",
        help="environment for the workers' srun (repeatable): settings srun or its "
        "plugins need before starting a worker, e.g. a site's opt-in for a "
        "plugin feature such as cgroup delegation",
    )
    slurm.add_argument("--python-exe", help="Python of the workers")
    return parser


def _env_setting(text: str) -> tuple[str, str]:
    """``NAME=VALUE`` for ``--extra-srun-env`` (the value may contain ``=``)."""
    name, sep, value = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name, value


def _manager_factory(args: argparse.Namespace) -> Callable[[], Any]:
    from agentbox.actors.manager import AgentBoxManager

    if args.manager == "local":
        return lambda: AgentBoxManager.create_local(num_workers=args.num_workers)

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
        extra_srun_env=dict(args.extra_srun_env),
        job_name=args.job_name,
        worker_logs_base_path=args.worker_logs,
        whole_node=args.whole_node,
    )
    return lambda: AgentBoxManager.create_slurm(
        allocation=allocation, num_workers=args.num_workers, python_exe=args.python_exe
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from agentbox.applications.container_pool.server import serve

    provision_hooks = load_provision_hooks(
        args.provision_hooks, json.loads(args.provision_hooks_kwargs)
    )
    config = ContainerPoolConfig(
        max_containers_per_host=args.max_containers_per_host,
        task_pool_capacity=args.task_pool_capacity,
    )
    return asyncio.run(
        serve(
            _manager_factory(args),
            num_workers=args.num_workers,
            service_file=args.service_file,
            provision_hooks=provision_hooks,
            config=config,
            host=args.host,
            port=args.port,
            idle_timeout=args.idle_timeout,
            startup_timeout=args.startup_timeout,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
