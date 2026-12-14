#!/usr/bin/env python3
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

"""Set a half-CPU quota and a 512 MiB memory limit on a container.

Run on a Linux worker with Apptainer and cgroup v2 exposed at /sys/fs/cgroup.
The worker needs native Apptainer resource limits or a delegated cgroup subtree.
Use a prebuilt SIF: image conversion can run out of memory under the demo's limits.

Local worker
    apptainer build python-3.12.sif examples/images/python.def
    python examples/cgroup_demo.py --image python-3.12.sif

Slurm worker with a prebuilt SIF on shared storage
    python examples/cgroup_demo.py --slurm --image /shared/python-3.12.sif

For Slurm, enable cgroup delegation for the worker step with your site's
options via --srun-arg or --srun-env.

Expected output (the path may vary)
    /sys/fs/cgroup/...: cpu.max=50000 100000, memory.max=536870912
"""

import argparse
import shlex

from agentbox import AgentBoxManager, ApptainerOptions, Container, SlurmAllocation


READ_LIMITS = """\
from pathlib import Path

root = Path("/sys/fs/cgroup")
for line in Path("/proc/self/cgroup").read_text().splitlines():
    if line.startswith("0::"):
        group = root / line[3:].lstrip("/")
        break
else:
    raise SystemExit("This example requires cgroup v2")

# The container's limits can live on an ancestor of this process's cgroup.
for path in (group, *group.parents):
    cpu = path / "cpu.max"
    memory = path / "memory.max"
    if not path.is_relative_to(root) or not (cpu.is_file() and memory.is_file()):
        continue
    quota, period = cpu.read_text().split()
    limit = memory.read_text().strip()
    if quota != "max" and 2 * int(quota) == int(period) and limit == str(512 << 20):
        print(f"{path}: cpu.max={quota} {period}, memory.max={limit}")
        break
else:
    raise SystemExit("Could not find the half-CPU and 512 MiB cgroup limits")
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--image",
        required=True,
        help="prebuilt SIF path on the worker for an image with python3",
    )
    parser.add_argument("--slurm", action="store_true", help="Run on a Slurm worker")
    parser.add_argument("--partition", help="Slurm partition (requires --slurm)")
    parser.add_argument(
        "--srun-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="Pass an argument to srun, e.g. --srun-arg=--export=ALL (repeatable)",
    )
    parser.add_argument(
        "--srun-env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Set an environment variable for srun (repeatable)",
    )
    args = parser.parse_args()
    if "://" in args.image:
        parser.error("--image must be a prebuilt SIF path on the worker")
    if not args.slurm and (
        args.partition is not None or args.srun_arg or args.srun_env
    ):
        parser.error("--partition, --srun-arg, and --srun-env require --slurm")

    if args.slurm:
        srun_env: dict[str, str] = {}
        for assignment in args.srun_env:
            name, sep, value = assignment.partition("=")
            if not sep:
                parser.error("--srun-env expects NAME=VALUE")
            srun_env[name] = value
        try:
            allocation = SlurmAllocation(
                partition=args.partition,
                cpus_per_task=1,
                mem="2G",
                time_limit="00:05:00",
                # SlurmAllocation inserts these as shell fragments.
                extra_srun_args=tuple(shlex.quote(arg) for arg in args.srun_arg),
                extra_srun_env=srun_env,
            )
        except ValueError as exc:
            parser.error(str(exc))
        manager = AgentBoxManager.create_slurm(allocation=allocation)
    else:
        manager = AgentBoxManager.create_local(num_workers=1)

    options = ApptainerOptions(cpus=0.5, memory="512M")
    with (
        manager,
        manager.acquire_machine(timeout=300) as machine,
        Container(machine, image=args.image, options=options, start_timeout=120) as box,
    ):
        result = box.run(["python3", "-c", READ_LIMITS], timeout=30)
    if result.returncode:
        raise SystemExit(
            f"Could not verify container limits (exit {result.returncode})\n"
            f"{result.stderr.strip()}"
        )
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
