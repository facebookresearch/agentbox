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

"""Private lifecycle hooks for applying Apptainer container resource limits."""

from __future__ import annotations

import errno
import os
import re
import select
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


# CPUs, memory, and Apptainer-style memory+swap total.
CgroupLimits = tuple[float | int | None, str | None, str | None]
_PROC_CGROUP = Path("/proc/self/cgroup")
_PROC_MOUNTINFO = Path("/proc/self/mountinfo")
_SYSTEMD_RUNTIME = Path("/run/systemd/system")
_CPU_PERIOD_US = 100_000
_REMOVE_TIMEOUT_S = 10.0
_KILL_GRACE_S = 5.0
_ENTER_CGROUP = 'printf "%s\\n" "$$" > "$1/cgroup.procs" || exit; shift; exec "$@"'
# Apptainer flags rendered from AgentBox's own limit options.
MANAGED_LIMIT_FLAGS = ("--cpus", "--memory", "--memory-swap")
_MOUNT_ESCAPE = {"040": " ", "011": "\t", "012": "\n", "134": "\\"}


@dataclass(frozen=True)
class _CgroupMount:
    root: Path
    directory: Path
    writable: bool


def _unescape_mount_path(raw: str) -> Path:
    # mountinfo escapes spaces, tabs, newlines, and literal backslashes.
    return Path(re.sub(r"\\(040|011|012|134)", lambda m: _MOUNT_ESCAPE[m[1]], raw))


def _cgroup2_mounts() -> list[_CgroupMount]:
    mounts = []
    for line in _PROC_MOUNTINFO.read_text().splitlines():
        before, sep, after = line.partition(" - ")
        fields = before.split()
        if not sep or not after.startswith("cgroup2 ") or len(fields) < 6:
            continue
        root, directory = map(_unescape_mount_path, fields[3:5])
        if not all(p.is_absolute() and ".." not in p.parts for p in (root, directory)):
            continue
        mounts.append(_CgroupMount(root, directory, "rw" in fields[5].split(",")))
    return mounts


class _NativeLimitsUnavailable(RuntimeError):
    """Native limits cannot be used with the worker's current configuration."""


def preflight_native_limits(env: Mapping[str, str]) -> None:
    """Check the host prerequisites Apptainer requires for rootless limits."""
    if sys.platform != "linux" or os.geteuid() == 0:
        # Native privileged installs may use cgroupfs and/or cgroup v1.
        return

    problem: str | None = None
    runtime = env.get("XDG_RUNTIME_DIR")
    bus = env.get("DBUS_SESSION_BUS_ADDRESS", "")
    if not _cgroup2_mounts():
        problem = "cgroup v2 is not mounted"
    elif not _SYSTEMD_RUNTIME.is_dir():
        problem = "systemd is not running as init"
    elif not runtime or not os.path.isdir(runtime) or not os.access(runtime, os.W_OK):
        problem = "XDG_RUNTIME_DIR is missing or not writable"
    elif not bus.startswith("unix:"):
        problem = "no Unix D-Bus session address is available"
    elif bus.startswith("unix:path=") and not any(c in bus for c in ",;%"):
        if not Path(bus.removeprefix("unix:path=")).is_socket():
            problem = "the D-Bus session socket does not exist"
    if problem:
        raise _NativeLimitsUnavailable(
            f"Rootless Apptainer resource limits unavailable: {problem}"
        )


def delegated_memory_bytes(size: str) -> int:
    """Parse a positive, binary memory size for cgroup v2's memory.max."""
    match = re.fullmatch(
        r"([0-9]+(?:\.[0-9]+)?)([KMGTPE]?)(?:i?B)?", size.strip(), re.I
    )
    if match is not None:
        amount, unit = match.groups()
        value = int(Decimal(amount) * (1024 ** " KMGTPE".index(unit.upper() or " ")))
        if 0 < value < 2**63:
            return value
    raise ValueError('delegated memory must be a positive size, e.g. "512M"')


def _swap_unset(memory_swap: str | None) -> bool:
    return memory_swap is None or memory_swap.strip() == "0"


def delegated_swap_limit(memory: str, memory_swap: str | None) -> str:
    """Convert Apptainer's memory+swap total to cgroup v2's memory.swap.max.

    Like Apptainer, an unset or zero total allows swap up to ``memory``:
    https://apptainer.org/docs/user/main/cgroups.html#memory-limits
    """
    if _swap_unset(memory_swap):
        return str(delegated_memory_bytes(memory))
    assert memory_swap is not None
    if memory_swap.strip() == "-1":
        return "max"
    swap = delegated_memory_bytes(memory_swap) - delegated_memory_bytes(memory)
    if swap < 0:
        raise ValueError(
            "memory_swap must be at least memory, or -1 for unlimited swap"
        )
    return str(swap)


def _delegated_parent(required: set[str]) -> Path:
    """Find an existing delegation above this process in the visible hierarchy."""
    if sys.platform != "linux":
        raise RuntimeError("Delegated resource limits require Linux cgroup v2")
    member = next(
        (
            Path(line[3:])
            for line in _PROC_CGROUP.read_text().splitlines()
            if line.startswith("0::/")
        ),
        None,
    )
    mounts = _cgroup2_mounts()
    if member is None or ".." in member.parts or not mounts:
        raise RuntimeError("Cannot resolve the worker's cgroup v2 hierarchy")

    # Prefer a mount that exposes the worker's ancestors, not just a bind
    # mount of its leaf. Never search outside the mounted hierarchy.
    missing_controllers: str | None = None
    for mount in sorted(mounts, key=lambda m: len(m.root.parts)):
        if not mount.writable or not member.is_relative_to(mount.root):
            continue
        current = mount.directory / member.relative_to(mount.root)
        if not (current / "cgroup.procs").is_file():
            continue
        # The worker's own cgroup holds its processes, so the kernel won't
        # enable controllers for children there. Start at its parent.
        for path in current.parents:
            if not path.is_relative_to(mount.directory):
                break
            if path == mount.directory and mount.root == Path("/"):
                break  # Never create containers at the hierarchy root.
            if path.stat().st_uid != os.geteuid():
                continue
            if not os.access(path, os.W_OK | os.X_OK):
                continue
            if not os.access(path / "cgroup.procs", os.W_OK):
                continue
            enabled = set((path / "cgroup.subtree_control").read_text().split())
            if missing := required - enabled:
                # A higher delegated ancestor may still enable the controllers.
                controllers = "/".join(sorted(missing))
                missing_controllers = missing_controllers or (
                    f"Delegated cgroup has no enabled {controllers} controller"
                )
                continue
            return path
    raise RuntimeError(
        missing_controllers
        or "No writable cgroup v2 subtree was delegated to this worker"
    )


def _set_control(path: Path, name: str, value: str) -> None:
    # Some cgroup controls are write-only. Open the existing file without O_CREAT.
    with os.fdopen(os.open(path / name, os.O_WRONLY), "w") as stream:
        stream.write(value)


def _has_swap_accounting(group: Path) -> bool:
    return (group / "memory.swap.max").is_file()


def create_delegated_cgroup(
    cpus: float | int | None, memory: str | None, memory_swap: str | None = None
) -> str:
    """Create a limited child without modifying the delegating parent's settings."""
    controls: list[tuple[str, str, str]] = []
    if cpus is not None:
        quota = int(Decimal(str(cpus)) * _CPU_PERIOD_US)
        controls.append(("cpu", "cpu.max", f"{quota} {_CPU_PERIOD_US}"))
    if memory is not None:
        controls.append(("memory", "memory.max", str(delegated_memory_bytes(memory))))
        swap = delegated_swap_limit(memory, memory_swap)
        controls.append(("memory", "memory.swap.max", swap))
    parent = _delegated_parent({controller for controller, _, _ in controls})
    group = parent / f"agentbox-{uuid.uuid4().hex}"
    group.mkdir()
    try:
        for _, file, value in controls:
            # Kernels without swap accounting lack memory.swap.max. Only an
            # explicit swap limit must fail closed there.
            if file == "memory.swap.max" and _swap_unset(memory_swap):
                if not _has_swap_accounting(group):
                    continue
            _set_control(group, file, value)
    except BaseException as exc:
        try:
            group.rmdir()
        except OSError as cleanup_error:
            exc.add_note(f"Could not remove the new cgroup: {cleanup_error}")
        raise
    return str(group)


def within_cgroup(cgroup: str | None, argv: list[str]) -> list[str]:
    """Enroll the launcher before exec so its workload inherits the limits."""
    if cgroup is None:
        return argv
    return ["/bin/sh", "-c", _ENTER_CGROUP, "agentbox-cgroup", cgroup, *argv]


def _wait_for_cgroup_change(path: Path, deadline: float) -> None:
    try:
        with (path / "cgroup.events").open() as events:
            # Read the watched descriptor before polling so a change between the
            # read and poll still wakes us up.
            if "populated 1" in events.read().splitlines():
                poller = select.poll()
                poller.register(events, select.POLLPRI)
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    poller.poll(remaining * 1000)
                return
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENODEV, errno.EACCES, errno.EPERM):
            raise

    # Retry if events are unavailable or an empty descendant keeps rmdir busy.
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(min(0.05, remaining))


def remove_delegated_cgroup(cgroup: str, timeout: float = _REMOVE_TIMEOUT_S) -> None:
    """Remove a container-owned cgroup once it empties; never touch the parent.

    Exiting processes keep a cgroup busy briefly after Apptainer reports the
    instance stopped. Kill any left after the timeout: the cgroup and its
    processes belong only to this container.
    """
    path = Path(cgroup)
    deadline = time.monotonic() + timeout
    killed = False
    while True:
        try:
            path.rmdir()
            return
        except FileNotFoundError:
            return  # An earlier attempt already removed it.
        except OSError as exc:
            if exc.errno != errno.EBUSY:
                raise
            if time.monotonic() >= deadline:
                if killed or not (path / "cgroup.kill").is_file():
                    raise
                _set_control(path, "cgroup.kill", "1")
                killed = True
                deadline = time.monotonic() + _KILL_GRACE_S
        _wait_for_cgroup_change(path, deadline)


class _CgroupHook:
    """Common lifecycle for strategies that apply container limits on a worker."""

    def __init__(
        self, cpus: float | int | None, memory: str | None, memory_swap: str | None
    ) -> None:
        """Store the limits without touching the worker's cgroup filesystem."""
        self._cpus = cpus
        self._memory = memory
        self._memory_swap = memory_swap
        self.path: str | None = None

    def native_args(self) -> list[str]:
        """Return flags only for hooks that let Apptainer manage the limit."""
        return []

    def prepare(self, env: Mapping[str, str]) -> None:
        """Prepare resource limits on the worker before launching Apptainer."""

    def wrap(self, argv: list[str]) -> list[str]:
        """Wrap each launcher when the backend manages the cgroup itself."""
        return argv

    def cleanup(self) -> None:
        """Clean up worker-side state after a stopped or failed instance."""


class _NativeCgroupHook(_CgroupHook):
    """Apptainer manages its own limits and process placement."""

    def native_args(self) -> list[str]:
        """Pass CPU, memory, and swap caps to Apptainer at instance startup."""
        args: list[str] = []
        if self._cpus is not None:
            args.extend(("--cpus", str(self._cpus)))
        if self._memory is not None:
            args.extend(("--memory", self._memory))
        if self._memory_swap is not None:
            args.extend(("--memory-swap", self._memory_swap))
        return args

    def prepare(self, env: Mapping[str, str]) -> None:
        """Check rootless prerequisites only when native limits are requested."""
        if self._cpus is not None or self._memory is not None:
            preflight_native_limits(env)


class _DelegatedCgroupHook(_CgroupHook):
    """Manage a child of a Linux cgroup v2 delegation already granted to the worker."""

    def validate(self, extra_args: Sequence[str]) -> None:
        """Require a cap and prevent Apptainer from also managing the cgroup."""
        if self._cpus is None and self._memory is None:
            raise ValueError("delegated cgroups require a CPU or memory limit")
        if self._memory is not None:
            delegated_memory_bytes(self._memory)
            delegated_swap_limit(self._memory, self._memory_swap)
        native_flags = {
            "--apply-cgroups",
            "--blkio-weight",
            "--blkio-weight-device",
            "--cpu-shares",
            "--cpuset-cpus",
            "--cpuset-mems",
            *MANAGED_LIMIT_FLAGS,
            "--memory-reservation",
            "--oom-kill-disable",
            "--pids-limit",
        }
        if any(arg.split("=", 1)[0] in native_flags for arg in extra_args):
            raise ValueError(
                "native limit flags cannot be mixed with delegated cgroups"
            )

    def prepare(self, env: Mapping[str, str]) -> None:
        """Create and limit the child cgroup on the worker, without systemd."""
        self.path = create_delegated_cgroup(self._cpus, self._memory, self._memory_swap)

    def wrap(self, argv: list[str]) -> list[str]:
        """Move launchers before exec; never run them without the prepared cgroup."""
        if self.path is None:
            raise RuntimeError("Start the container before running within its cgroup")
        return within_cgroup(self.path, argv)

    def cleanup(self) -> None:
        """Remove the worker-side child, retaining its path if removal fails."""
        if self.path is not None:
            remove_delegated_cgroup(self.path)
            self.path = None


def native_limit_args(
    cpus: float | int | None, memory: str | None, memory_swap: str | None = None
) -> list[str]:
    """Render native flags without probing the local host."""
    return _NativeCgroupHook(cpus, memory, memory_swap).native_args()


def _prepare_cgroup_hook(
    limits: CgroupLimits | None, env: Mapping[str, str], start_args: Sequence[str]
) -> _CgroupHook:
    """Prefer native limits; only fall back on a detected missing prerequisite."""
    cpus, memory, memory_swap = limits if limits is not None else (None, None, None)
    native = _NativeCgroupHook(cpus, memory, memory_swap)
    try:
        native.prepare(env)
    except _NativeLimitsUnavailable as native_error:
        delegated = _DelegatedCgroupHook(cpus, memory, memory_swap)
        try:
            delegated.validate(start_args)
            delegated.prepare(env)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"{native_error}; delegated limits unavailable: {exc}"
            ) from exc
        return delegated
    return native
