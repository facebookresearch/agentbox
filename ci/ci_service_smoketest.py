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


"""AgentBox container service CI smoketest.

Runs ``python -m agentbox.service serve`` with two local workers and drives it
from this process through :class:`AgentBoxClient`, against the CI-built SIF:
  1. Containers spread across both workers; commands, files, concurrency.
  2. A ref pickled and used again.
  3. One worker killed: exactly one container is lost, the other keeps
     working, and new containers go to the live worker.
  4. ``ashutdown()``: the runner exits cleanly, removes its token file, and
     leaves no workers or containers behind.
"""

import asyncio
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable

from _common import resolve_image, run_smoketest
from agentbox import ApptainerOptions
from agentbox.service import (
    AgentBoxClient,
    ContainerSpec,
    ContainerUnavailableError,
    TOKEN_FILE_ENV,
)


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


def _instances(prefix: str) -> list[str]:
    out = subprocess.run(
        ["apptainer", "instance", "list", "--json"], capture_output=True, text=True
    ).stdout
    instances = json.loads(out or "{}").get("instances", [])
    return [i["instance"] for i in instances if i["instance"].startswith(prefix)]


def _eventually(check: Callable[[], bool], timeout: float = 60) -> bool:
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(1)
    return True


async def _client_checks(image: str, runner_pid: int) -> str:
    client = await AgentBoxClient.afrom_env(wait=300)
    for _ in range(150):
        status = await client.astatus()
        if sum(host.live for host in status.hosts.values()) == 2:
            break
        await asyncio.sleep(2)
    else:
        raise RuntimeError(f"workers never joined: {status}")
    print(f"  [PASS] service up with 2 workers ({status.total} slots)")

    spec = ContainerSpec(
        image=image,
        options=ApptainerOptions(writable_tmpfs=True, no_home=True),
        group_key="smoke",
    )
    a, b = await asyncio.gather(
        client.aacquire_container(spec), client.aacquire_container(spec)
    )
    out = await a.arun(["python3", "-c", "print(2 + 2)"], check=True)
    assert out.stdout.strip() == "4", out
    await a.awrite_bytes("/opt/smoke/data.bin", b"\x00agentbox")
    assert await a.aread_bytes("/opt/smoke/data.bin") == b"\x00agentbox"
    started = time.monotonic()
    await asyncio.gather(*(b.arun(["sleep", "1"]) for _ in range(6)))
    assert time.monotonic() - started < 4, "commands did not run concurrently"
    copy = pickle.loads(pickle.dumps(b))
    assert (await copy.arun("echo pickled")).stdout.strip() == "pickled"
    print("  [PASS] commands, files, concurrency, pickled ref")

    os.kill(_workers(runner_pid)[0], signal.SIGKILL)
    deadline = time.monotonic() + 120
    lost: list[str] = []
    while not lost and time.monotonic() < deadline:
        for ref in (a, b):
            try:
                await asyncio.wait_for(ref.arun("true"), 30)
            except (ContainerUnavailableError, TimeoutError):
                lost.append(ref.container_id)
        await asyncio.sleep(2)
    assert len(lost) == 1, f"expected exactly one lost container, got {lost}"
    survivor = b if lost[0] == a.container_id else a
    assert (await survivor.arun("echo alive")).stdout.strip() == "alive"
    fresh = await client.aacquire_container(spec, timeout=60)
    assert (await fresh.arun("echo fresh")).stdout.strip() == "fresh"
    print("  [PASS] worker death: one container lost, the rest keep working")

    prefix = "-".join(survivor.info["instance_name"].split("-")[:2]) + "-"
    await client.ashutdown()
    return prefix


def main(local: bool = False) -> None:
    image = resolve_image(local=local)
    print(f"Starting AgentBox container service smoketest (image={image})...")
    with tempfile.TemporaryDirectory() as tmp:
        token_file = os.path.join(tmp, "service.token")
        runner = subprocess.Popen(
            [
                sys.executable, "-m", "agentbox.service", "serve",
                "--manager", "local", "--num-workers", "2",
                "--max-containers-per-host", "4",
                "--token-file", token_file, "--idle-timeout", "600",
            ]
        )  # fmt: skip
        try:
            os.environ[TOKEN_FILE_ENV] = token_file
            prefix = asyncio.run(_client_checks(image, runner.pid))
            code = runner.wait(timeout=300)
        finally:
            if runner.poll() is None:
                # Let the runner clean up (workers, containers) before giving up.
                runner.terminate()
                try:
                    runner.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    runner.kill()
        assert code == 0, f"runner exited with {code}"
        assert not os.path.exists(token_file), "token file left behind"
        pid = runner.pid
    assert _eventually(lambda: not _workers(pid)), f"workers left: {_workers(pid)}"
    assert _eventually(lambda: not _instances(prefix)), (
        f"containers left behind: {_instances(prefix)}"
    )
    print("  [PASS] shutdown: no workers, containers, or token file left")
    print("All AgentBox container service smoketest checks passed.")


if __name__ == "__main__":
    run_smoketest("AgentBox container service smoketest", main)
