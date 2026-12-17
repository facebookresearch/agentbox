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

"""Profile an AgentBox workload and view it in Perfetto.

Runs several jobs at once under :class:`agentbox.telemetry.profile`, each on
its own local worker: one thread per job, or with ``--async`` one asyncio task
per job on a single event loop. Each job uploads files, runs commands,
downloads and verifies the files, and optionally starts a container. Then it:

1. prints a table of span counts and durations by name;
2. writes a Chrome trace to open in Perfetto, with a track group per process
   (client, resource manager, each worker) and a track per thread or
   concurrent task.

The trace mixes AgentBox's own spans (acquiring machines, commands, file transfers,
containers) with the demo's, made with :func:`~agentbox.telemetry.span` and
:func:`~agentbox.telemetry.traced`.

Usage:
    python examples/telemetry_demo.py
    python examples/telemetry_demo.py --jobs 4 --trace /tmp/agentbox_trace.json

    # The same jobs as concurrent asyncio tasks on one thread:
    python examples/telemetry_demo.py --async

    # Also start a container in every job:
    python examples/telemetry_demo.py --image docker://alpine:3.20

    # Also export command and resource metrics to an OTLP collector:
    python examples/telemetry_demo.py --otel-endpoint http://localhost:4318

Open https://ui.perfetto.dev, choose "Open trace file", and pick the trace.
The UI parses it in the browser; nothing is uploaded. ``chrome://tracing``
reads the same file.

Prerequisites:
    - ``pip install -e .``
    - Apptainer, only with ``--image``

Success: the script prints the table, writes the trace, and prints
``Telemetry demo passed.``
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentbox import AgentBoxManager, Container, Machine
from agentbox.telemetry import configure_otel, OtelConfig, profile, span, traced


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--jobs", type=int, default=3, help="Jobs to run at once (default: 3)"
    )
    parser.add_argument(
        "--async",
        dest="use_async",
        action="store_true",
        help="Run the jobs as asyncio tasks on one thread instead of threads",
    )
    parser.add_argument("--image", help="Also start a container from this image")
    parser.add_argument(
        "--trace",
        default="agentbox_trace.json",
        help="Chrome trace to write (default: agentbox_trace.json)",
    )
    parser.add_argument(
        "--otel-endpoint", help="Export metrics to this OTLP/HTTP collector"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    return args


@traced("demo.prepare_inputs", lambda root, index: {"job": index})
def prepare_inputs(root: str, index: int) -> None:
    """Write a few files; later jobs write more, so they finish later."""
    for i in range(4):
        with open(os.path.join(root, f"part-{i}.txt"), "w") as f:
            f.write("x\n" * 10_000 * (index + 1))


def verify_download(source: str, downloaded: str) -> None:
    expected = {path.name: path.read_bytes() for path in Path(source).iterdir()}
    actual = {path.name: path.read_bytes() for path in Path(downloaded).iterdir()}
    assert actual == expected, "downloaded inputs differ from the original files"


def job(machine: Machine, index: int, image: str | None) -> None:
    remote = f"/tmp/agentbox-telemetry-demo-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory() as inputs, tempfile.TemporaryDirectory() as out:
        prepare_inputs(inputs, index)
        try:
            machine.upload(inputs, remote)
            for step in range(index + 2):
                with span("demo.step", step=step):
                    machine.run(["sleep", "0.1"])
                    with span("demo.count_input_lines"):
                        machine.run(f"cat {remote}/*.txt | wc -l")
            downloaded = os.path.join(out, "downloaded")
            machine.download(remote, downloaded)
            verify_download(inputs, downloaded)
        finally:
            machine.run(["rm", "-rf", remote])
    if image is not None:
        with Container(machine, image=image) as box:
            box.run(["true"])


async def ajob(machine: Machine, index: int, image: str | None) -> None:
    """Async-native counterpart of :func:`job`."""
    remote = f"/tmp/agentbox-telemetry-demo-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory() as inputs, tempfile.TemporaryDirectory() as out:
        prepare_inputs(inputs, index)
        try:
            await machine.aupload(inputs, remote)
            for step in range(index + 2):
                with span("demo.step", step=step):
                    await machine.arun(["sleep", "0.1"])
                    with span("demo.count_input_lines"):
                        await machine.arun(f"cat {remote}/*.txt | wc -l")
            downloaded = os.path.join(out, "downloaded")
            await machine.adownload(remote, downloaded)
            await asyncio.to_thread(verify_download, inputs, downloaded)
        finally:
            await machine.arun(["rm", "-rf", remote])
    if image is not None:
        async with Container(machine, image=image) as box:
            await box.arun(["true"])


def run_threads(manager: AgentBoxManager, jobs: int, image: str | None) -> None:
    def leased_job(index: int) -> None:
        with span("demo.job", job=index), manager.acquire_machine() as machine:
            job(machine, index, image)

    with ThreadPoolExecutor(jobs, thread_name_prefix="job") as pool:
        for future in [pool.submit(leased_job, i) for i in range(jobs)]:
            future.result()


async def run_tasks(manager: AgentBoxManager, jobs: int, image: str | None) -> None:
    async def leased_job(index: int) -> None:
        with span("demo.job", job=index):
            async with manager.aacquire_machine() as machine:
                await ajob(machine, index, image)

    # Named tasks get readable track names in the trace.
    tasks = [asyncio.create_task(leased_job(i), name=f"job_{i}") for i in range(jobs)]
    await asyncio.gather(*tasks)


def main() -> None:
    args = get_args()
    if args.otel_endpoint:
        # Before the manager starts, so its processes inherit the settings.
        configure_otel(OtelConfig(endpoint=args.otel_endpoint))

    # Create the manager inside the profile: only processes started after
    # telemetry is on report to it.
    with profile() as prof:
        with AgentBoxManager.create_local(num_workers=args.jobs) as manager:
            with span("demo.session", jobs=args.jobs):
                if args.use_async:
                    asyncio.run(run_tasks(manager, args.jobs, args.image))
                else:
                    run_threads(manager, args.jobs, args.image)

    print(prof.key_averages().table(sort_by="total"))
    prof.export_chrome_trace(
        args.trace,
        metadata={"jobs": args.jobs, "mode": "async" if args.use_async else "threads"},
    )

    names = {s.name for s in prof.spans}
    expected = {
        "demo.session",
        "demo.job",
        "demo.step",
        "demo.count_input_lines",
        "agentbox.acquire_machine",
        "agentbox.machine.init",
        "agentbox.machine.upload",
        "agentbox.machine.download",
        "agentbox.machine.run",
        "agentbox.release_machine",
    }
    if args.image:
        expected |= {"agentbox.container.start", "agentbox.container.run"}
    missing = expected - names
    assert not missing, f"spans never arrived: {sorted(missing)}"
    jobs = [s for s in prof.spans if s.name == "demo.job"]
    assert len({(s.thread, s.task) for s in jobs}) == args.jobs, "jobs share a track"

    print(f"\nWrote {len(prof.spans)} spans to {args.trace}.")
    print("Open https://ui.perfetto.dev and choose 'Open trace file' to view it.")
    print("Telemetry demo passed.")


if __name__ == "__main__":
    main()
