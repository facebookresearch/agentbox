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


"""AgentBox container pool CI smoketest.

Runs ``python -m agentbox.applications.container_pool serve`` with two local
workers and drives it from this process through :class:`ContainerPoolClient`,
against the CI-built SIF:
  1. Containers spread across both workers; commands, files, concurrency.
  2. A command longer than a poll window.
  3. SIGTERM (as Slurm sends) with containers still leased: the runner stops
     them itself (its cleanup hook runs for each), exits cleanly within
     Slurm's KillWait, removes its service file, and leaves no workers or
     containers behind.
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable

from _common import resolve_image, run_smoketest
from agentbox import ApptainerOptions, Container
from agentbox.applications.container_pool import (
    ContainerPlan,
    ContainerPoolClient,
    ContainerSpec,
    POOL_FILE_ENV,
    ProvisionHooks,
)


_CLEANED_DIR_ENV = "SMOKE_CLEANED_DIR"


class SmokeHooks(ProvisionHooks):
    """The service's hooks (``--provision-hooks ci_container_pool_smoketest:SmokeHooks``)."""

    async def prepare(self, machine: object, spec: ContainerSpec) -> ContainerPlan:
        return ContainerPlan(
            image=spec.image,
            options=ApptainerOptions(writable_tmpfs=True, no_home=True),
            env=dict(spec.env),
            workdir=spec.workdir,
        )

    async def started(
        self, machine: object, container: Container, plan: ContainerPlan
    ) -> None:
        plan.state["name"] = container.instance_name  # for cleanup

    async def cleanup(self, machine: object, plan: ContainerPlan) -> None:
        # Shows the service stopped the container (not Machine.arelease's backstop).
        path = os.path.join(os.environ[_CLEANED_DIR_ENV], plan.state["name"])
        open(path, "w").close()


def _workers(runner_pid: int) -> list[int]:
    """Local workers started by this runner (descendants of its process)."""
    out = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True
    ).stdout
    parents: dict[int, int] = {}
    workers = []
    for line in out.splitlines():
        pid, ppid, args = line.split(None, 2)
        parents[int(pid)] = int(ppid)
        if "agentbox.local_worker_entry" in args:
            workers.append(int(pid))

    def descends(pid: int) -> bool:
        while pid > 1:
            if pid == runner_pid:
                return True
            pid = parents.get(pid, 1)
        return False

    return [pid for pid in workers if descends(pid)]


def _alive(pids: list[int]) -> list[int]:
    """The *pids* still running a local worker (not reused by another process)."""
    alive = []
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as file:
                if b"agentbox.local_worker_entry" in file.read():
                    alive.append(pid)
        except OSError:
            pass
    return alive


def _instances(prefix: str) -> list[str]:
    listed = subprocess.run(
        ["apptainer", "instance", "list", "--json"], capture_output=True, text=True
    )
    assert listed.returncode == 0, listed.stderr
    instances = json.loads(listed.stdout or "{}").get("instances", [])
    return [i["instance"] for i in instances if i["instance"].startswith(prefix)]


def _eventually(check: Callable[[], bool], timeout: float = 60) -> bool:
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(1)
    return True


async def _client_checks(image: str) -> list[str]:
    client = await ContainerPoolClient.afrom_env(wait=300)
    for _ in range(150):
        status = await client.astatus()
        if len(status.hosts) == 2:
            break
        await asyncio.sleep(2)
    else:
        raise RuntimeError(f"workers never joined: {status}")
    print(f"  [PASS] service up with 2 workers ({status.total} slots)")

    spec = ContainerSpec(image=image)
    a, b = await asyncio.gather(
        client.aacquire_container(spec), client.aacquire_container(spec)
    )
    status = await client.astatus()
    assert sorted(h.containers for h in status.hosts.values()) == [1, 1], status
    out = await a.arun(["python3", "-c", "print(2 + 2)"], check=True)
    assert out.stdout.strip() == "4", out
    await a.awrite_bytes("/opt/smoke/data.bin", b"\x00agentbox")
    assert await a.aread_bytes("/opt/smoke/data.bin") == b"\x00agentbox"
    started = time.monotonic()
    await asyncio.gather(*(b.arun(["sleep", "1"]) for _ in range(6)))
    assert time.monotonic() - started < 4, "commands did not run concurrently"
    big = os.urandom(8 * 1024 * 1024)
    await a.awrite_bytes("/opt/smoke/big.bin", big)
    assert await a.aread_bytes("/opt/smoke/big.bin") == big
    print("  [PASS] commands, files, concurrency")

    # Longer than a poll window: the command lives in the service.
    long = await b.arun("sleep 35; echo done", check=True)
    assert long.stdout.strip() == "done", long
    print("  [PASS] a 35 s command across polls")

    await client.aclose()  # the containers stay: SIGTERM must stop them
    return [a.info["instance_name"], b.info["instance_name"]]


def main(local: bool = False) -> None:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]  # progress on CI
    image = resolve_image(local=local)
    print(f"Starting AgentBox container pool smoketest (image={image})...")
    with tempfile.TemporaryDirectory() as tmp:
        service_file = os.path.join(tmp, "service.json")
        cleaned = os.path.join(tmp, "cleaned")
        os.mkdir(cleaned)
        ci_dir = os.path.dirname(os.path.abspath(__file__))
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, [ci_dir, os.environ.get("PYTHONPATH")])
            ),
            _CLEANED_DIR_ENV: cleaned,
        }
        runner = subprocess.Popen(
            [
                sys.executable, "-m", "agentbox.applications.container_pool", "serve",
                "--manager", "local", "--num-workers", "2",
                "--max-containers-per-host", "4",
                "--provision-hooks", "ci_container_pool_smoketest:SmokeHooks",
                "--service-file", service_file, "--idle-timeout", "600",
            ],
            env=env,
        )  # fmt: skip
        try:
            os.environ[POOL_FILE_ENV] = service_file
            instances = asyncio.run(_client_checks(image))
            prefix = "-".join(instances[0].split("-")[:2]) + "-"
            # Workers run in their own sessions: once the runner exits, they are
            # no longer its descendants, so record them now.
            workers = _workers(runner.pid)
            assert len(workers) == 2, f"expected 2 local workers, found {workers}"
            started = time.monotonic()
            runner.send_signal(signal.SIGTERM)
            code = runner.wait(timeout=120)
            took = time.monotonic() - started
            assert took < 40, (
                f"SIGTERM shutdown took {took:.0f} s (Slurm's KillWait is 40 s)"
            )
        finally:
            if runner.poll() is None:
                # Let the runner clean up (workers, containers) before giving up.
                runner.terminate()
                try:
                    runner.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    runner.kill()
        assert code == 0, f"runner exited with {code}"
        assert not os.path.exists(service_file), "service file left behind"
        assert sorted(os.listdir(cleaned)) == sorted(instances), (
            f"the runner cleaned up {os.listdir(cleaned)}, not {instances}"
        )
    assert _eventually(lambda: not _alive(workers)), f"workers left: {_alive(workers)}"
    assert _eventually(lambda: not _instances(prefix)), (
        f"containers left behind: {_instances(prefix)}"
    )
    print(
        f"  [PASS] SIGTERM shutdown in {took:.0f} s: containers stopped and cleaned up,"
        " no workers or service file left"
    )
    print("All AgentBox container pool smoketest checks passed.")


if __name__ == "__main__":
    run_smoketest("AgentBox container pool smoketest", main)
