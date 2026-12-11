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


# CPUs, memory bytes, and Apptainer-style memory+swap total bytes.
CgroupLimits = tuple[float | int | None, int | None, int | None]
_MAX_MEMORY_BYTES = 2**63 - 1
_PROC_CGROUP = Path("/proc/self/cgroup")
_PROC_MOUNTINFO = Path("/proc/self/mountinfo")
_CGROUP_MOUNT = Path("/sys/fs/cgroup")
_SYSTEMD_RUNTIME = Path("/run/systemd/system")
_SLURM_JOB_ID_ENV = "SLURM_JOB_ID"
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
    """Check basic host prerequisites for rootless native cgroups."""
    if sys.platform != "linux" or os.geteuid() == 0:
        # Privileged installs may use either manager. Apptainer knows which
        # manager its effective configuration selects.
        return

    problem: str | None = None
    runtime = env.get("XDG_RUNTIME_DIR")
    bus = env.get("DBUS_SESSION_BUS_ADDRESS", "")
    if not any(mount.directory == _CGROUP_MOUNT for mount in _cgroup2_mounts()):
        problem = f"cgroup v2 in unified mode is required at {_CGROUP_MOUNT}"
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


def _parse_memory_bytes(size: str, name: str) -> int:
    """Parse a positive binary size as whole bytes for both backends."""
    match = (
        re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGTPE]?)(?:i?B)?", size.strip(), re.I)
        if isinstance(size, str)
        else None
    )
    if match is not None:
        amount, unit = match.groups()
        numerator, denominator = Decimal(amount).as_integer_ratio()
        unit_multiplier = 1 << (10 * " KMGTPE".index(unit.upper() or " "))
        value = numerator * unit_multiplier // denominator
        if 0 < value <= _MAX_MEMORY_BYTES:
            return value
    raise ValueError(
        f'{name} must be a positive size in bytes or binary units, e.g. "512M"'
    )


def parse_memory_limits(memory: str, memory_swap: str | None) -> tuple[int, int | None]:
    memory_bytes = _parse_memory_bytes(memory, "memory")
    swap = memory_swap.strip() if isinstance(memory_swap, str) else memory_swap
    if swap is None or swap == "0":
        if 2 * memory_bytes > _MAX_MEMORY_BYTES:
            raise ValueError("memory plus its default swap allowance is too large")
        return memory_bytes, None
    if swap == "-1":
        return memory_bytes, -1
    swap_bytes = _parse_memory_bytes(swap, "memory_swap")
    if swap_bytes < memory_bytes:
        raise ValueError(
            "memory_swap must be at least memory, or -1 for unlimited swap"
        )
    return memory_bytes, swap_bytes


def _delegated_parent(job_id: str, required: set[str]) -> Path:
    """Find a writable ancestor no higher than the worker's Slurm job cgroup."""
    if sys.platform != "linux":
        raise RuntimeError("Slurm resource limits require Linux cgroup v2")
    if not re.fullmatch(r"[0-9]+", job_id):
        raise RuntimeError("Cannot discover Slurm cgroup: invalid SLURM_JOB_ID")
    member = next(
        (
            Path(line[3:])
            for line in _PROC_CGROUP.read_text().splitlines()
            if line.startswith("0::/")
        ),
        None,
    )
    job = f"job_{job_id}"
    if member is None or ".." in member.parts or member.parts.count(job) != 1:
        raise RuntimeError("Cannot verify the worker's Slurm job in its cgroup v2 path")
    job_root = Path(*member.parts[: member.parts.index(job) + 1])

    for mount in sorted(_cgroup2_mounts(), key=lambda m: len(m.root.parts)):
        if not mount.writable or not member.is_relative_to(mount.root):
            continue
        current = mount.directory / member.relative_to(mount.root)
        if not (current / "cgroup.procs").is_file():
            continue
        # A mount may expose only a subtree of the job. Stay within both.
        boundary = mount.directory
        if job_root.is_relative_to(mount.root):
            boundary /= job_root.relative_to(mount.root)
        for parent in current.parents:
            if not parent.is_relative_to(boundary):
                break
            if (
                parent.stat().st_uid == os.geteuid()
                and os.access(parent, os.W_OK | os.X_OK)
                and os.access(parent / "cgroup.procs", os.W_OK)
                and required.issubset(
                    (parent / "cgroup.subtree_control").read_text().split()
                )
            ):
                return parent
    controllers = ", ".join(sorted(required))
    raise RuntimeError(
        f"No writable cgroup v2 delegation in the Slurm job with {controllers} "
        "enabled. Enable cgroup delegation for the worker step."
    )


def _set_control(path: Path, name: str, value: str) -> None:
    # Some cgroup controls are write-only. Open the existing file without O_CREAT.
    with os.fdopen(os.open(path / name, os.O_WRONLY), "w") as stream:
        stream.write(value)


def _has_swap_accounting(group: Path) -> bool:
    return (group / "memory.swap.max").is_file()


def create_delegated_cgroup(
    cpus: float | int | None,
    memory: int | None,
    memory_swap: int | None = None,
    *,
    job_id: str,
) -> str:
    """Create a limited child without modifying the delegating parent's settings."""
    controls: list[tuple[str, str, str]] = []
    if cpus is not None:
        quota = int(Decimal(str(cpus)) * _CPU_PERIOD_US)
        controls.append(("cpu", "cpu.max", f"{quota} {_CPU_PERIOD_US}"))
    if memory is not None:
        controls.append(("memory", "memory.max", str(memory)))
        total = memory_swap if memory_swap is not None else 2 * memory
        swap = "max" if total == -1 else str(total - memory)
        controls.append(("memory", "memory.swap.max", swap))
    parent = _delegated_parent(job_id, {controller for controller, _, _ in controls})
    group = parent / f"agentbox-{uuid.uuid4().hex}"
    group.mkdir()
    try:
        for _, file, value in controls:
            # Kernels without swap accounting lack memory.swap.max. Only an
            # explicit swap limit must fail closed there.
            if file == "memory.swap.max" and memory_swap is None:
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


def _remove_cgroup_subtree(path: Path) -> None:
    for child, _, _ in path.walk(top_down=False):
        if child == path:
            continue
        try:
            child.rmdir()
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno != errno.EBUSY:
                raise
    path.rmdir()


def remove_delegated_cgroup(cgroup: str, timeout: float = _REMOVE_TIMEOUT_S) -> None:
    """Remove a container's cgroup and descendants after Apptainer stops."""
    path = Path(cgroup)
    deadline = time.monotonic() + timeout
    tried_kill = False
    while True:
        try:
            _remove_cgroup_subtree(path)
            return
        except FileNotFoundError:
            return  # An earlier attempt already removed it.
        except OSError as exc:
            if exc.errno != errno.EBUSY:
                raise
            if not tried_kill:
                tried_kill = True
                try:
                    _set_control(path, "cgroup.kill", "1")
                except OSError as kill_error:
                    if kill_error.errno not in (
                        errno.ENOENT,
                        errno.ENODEV,
                        errno.EACCES,
                        errno.EPERM,
                        errno.EOPNOTSUPP,
                    ):
                        raise
                else:
                    deadline = time.monotonic() + _KILL_GRACE_S
            if time.monotonic() >= deadline:
                raise
        _wait_for_cgroup_change(path, deadline)


class _CgroupHook:
    """Common lifecycle for strategies that apply container limits on a worker."""

    def __init__(
        self, cpus: float | int | None, memory: int | None, memory_swap: int | None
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
            total = (
                self._memory_swap if self._memory_swap is not None else 2 * self._memory
            )
            args.extend(("--memory", str(self._memory), "--memory-swap", str(total)))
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
        self.path = create_delegated_cgroup(
            self._cpus, self._memory, self._memory_swap, job_id=env[_SLURM_JOB_ID_ENV]
        )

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


def native_limit_args(limits: CgroupLimits) -> list[str]:
    """Render native flags without probing the local host."""
    return _NativeCgroupHook(*limits).native_args()


def _prepare_cgroup_hook(
    limits: CgroupLimits, env: Mapping[str, str], start_args: Sequence[str]
) -> _CgroupHook:
    """Keep Slurm limits inside the job; use native Apptainer limits elsewhere."""
    if _SLURM_JOB_ID_ENV in env:
        if os.geteuid() == 0:
            raise RuntimeError("Slurm cgroup discovery requires a rootless worker")
        delegated = _DelegatedCgroupHook(*limits)
        delegated.validate(start_args)
        delegated.prepare(env)
        return delegated

    native = _NativeCgroupHook(*limits)
    native.prepare(env)
    return native
