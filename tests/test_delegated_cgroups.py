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

import errno
import os
import select
import subprocess
from pathlib import Path
from unittest.mock import call, MagicMock

import pytest
from _endpoints import endpoint_method
from agentbox import ApptainerOptions, cgroups, Container
from agentbox.actors import container as container_module
from agentbox.actors.container import _ContainerActor


@pytest.fixture
def hierarchy(tmp_path, monkeypatch):
    mount = tmp_path / "custom cgroup mount"
    parent = mount / "delegated"
    current = parent / "workload"
    current.mkdir(parents=True)
    (current / "cgroup.procs").touch()
    (parent / "cgroup.procs").touch()
    (parent / "cgroup.subtree_control").write_text("cpu memory")
    membership = tmp_path / "cgroup"
    membership.write_text("0::/service/delegated/workload\n")
    mountinfo = tmp_path / "mountinfo"
    encoded = str(mount).replace(" ", r"\040")
    mountinfo.write_text(f"29 24 0:26 /service {encoded} rw - cgroup2 cgroup rw\n")
    monkeypatch.setattr(cgroups, "_PROC_CGROUP", membership)
    monkeypatch.setattr(cgroups, "_PROC_MOUNTINFO", mountinfo)
    monkeypatch.setattr(cgroups.sys, "platform", "linux")
    access = os.access
    monkeypatch.setattr(
        os, "access", lambda p, mode: p != current / "cgroup.procs" and access(p, mode)
    )
    return parent


def test_delegated_limits_create_and_remove_only_a_child(hierarchy, monkeypatch):
    writes = []
    monkeypatch.setattr(cgroups, "_set_control", lambda *args: writes.append(args))
    child = Path(cgroups.create_delegated_cgroup(0.5, 512 << 20))
    assert child.parent == hierarchy
    assert child.is_dir()
    assert writes == [
        (child, "cpu.max", "50000 100000"),
        (child, "memory.max", "536870912"),
    ]
    assert (hierarchy / "cgroup.subtree_control").read_text() == "cpu memory"
    cgroups.remove_delegated_cgroup(str(child))
    assert not child.exists()
    assert (hierarchy / "workload").is_dir()


def test_delegated_limits_require_controllers_and_never_enable_them(hierarchy):
    (hierarchy / "cgroup.subtree_control").write_text("memory")
    with pytest.raises(RuntimeError, match="no enabled cpu controller"):
        cgroups.create_delegated_cgroup(0.5, 512 << 20)
    assert (hierarchy / "cgroup.subtree_control").read_text() == "memory"
    assert not list(hierarchy.glob("agentbox-*"))


def test_delegated_limits_clean_up_if_setting_a_limit_fails(hierarchy, monkeypatch):
    def denied(*_args):
        raise PermissionError("cannot write cpu.max")

    monkeypatch.setattr(cgroups, "_set_control", denied)
    with pytest.raises(PermissionError, match="cannot write cpu.max"):
        cgroups.create_delegated_cgroup(0.5, None)
    assert not list(hierarchy.glob("agentbox-*"))


def test_set_control_opens_existing_file_write_only(tmp_path, monkeypatch):
    kill = tmp_path / "cgroup.kill"
    kill.touch()
    open_file = MagicMock(wraps=os.open)
    monkeypatch.setattr(cgroups.os, "open", open_file)

    cgroups._set_control(tmp_path, kill.name, "1")

    open_file.assert_called_once_with(kill, os.O_WRONLY)
    assert kill.read_text() == "1"


def test_cgroup_launcher_fails_closed_when_enrollment_fails(tmp_path):
    cgroup = tmp_path / "does-not-exist"
    result = subprocess.run(
        cgroups.within_cgroup(str(cgroup), ["/bin/sh", "-c", "echo started"]),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not result.stdout


def test_native_preflight_rejects_missing_systemd(hierarchy, tmp_path, monkeypatch):
    monkeypatch.setattr(cgroups, "_SYSTEMD_RUNTIME", tmp_path / "missing-systemd")
    monkeypatch.setattr(cgroups.sys, "platform", "linux")
    monkeypatch.setattr(os, "geteuid", lambda: 1234)
    with pytest.raises(RuntimeError, match="systemd is not running as init"):
        cgroups.preflight_native_limits({})


def test_delegation_skips_a_read_only_mount(hierarchy):
    mountinfo = cgroups._PROC_MOUNTINFO
    mountinfo.write_text(mountinfo.read_text().replace(" rw - ", " ro - "))
    with pytest.raises(RuntimeError, match="No writable cgroup v2 subtree"):
        cgroups.create_delegated_cgroup(0.5, None)
    assert not list(hierarchy.glob("agentbox-*"))


def test_delegation_does_not_use_the_hierarchy_root(hierarchy):
    mount = hierarchy.parent
    (mount / "cgroup.procs").touch()
    (mount / "cgroup.subtree_control").write_text("cpu memory")
    mountinfo = cgroups._PROC_MOUNTINFO
    mountinfo.write_text(mountinfo.read_text().replace(" /service ", " / "))
    cgroups._PROC_CGROUP.write_text("0::/\n")
    with pytest.raises(RuntimeError, match="No writable cgroup v2 subtree"):
        cgroups.create_delegated_cgroup(0.5, None)


def test_native_strategy_is_preferred_when_supported(hierarchy, tmp_path, monkeypatch):
    monkeypatch.setattr(cgroups, "_SYSTEMD_RUNTIME", tmp_path)
    monkeypatch.setattr(os, "geteuid", lambda: 1234)
    env = {
        "XDG_RUNTIME_DIR": str(tmp_path),
        "DBUS_SESSION_BUS_ADDRESS": "unix:abstract=example",
    }
    hook = cgroups._prepare_cgroup_hook((0.5, 512 << 20, None), env, [])
    assert hook.native_args() == [
        "--cpus",
        "0.5",
        "--memory",
        str(512 << 20),
        "--memory-swap",
        str(1 << 30),
    ]
    assert hook.wrap(["apptainer"]) == ["apptainer"]


def test_actor_checks_native_limits_before_running_apptainer(monkeypatch):
    def unavailable(_env):
        raise RuntimeError("native limits unavailable")

    run = MagicMock()
    monkeypatch.setattr(cgroups, "preflight_native_limits", unavailable)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="native limits unavailable"):
        endpoint_method(_ContainerActor, "start_instance")(
            _ContainerActor(), "image.sif", "inst", [], {}, [], limits=(0.5, None, None)
        )
    run.assert_not_called()


def _missing_systemd(_env):
    raise cgroups._NativeLimitsUnavailable("systemd is not running as init")


@pytest.mark.parametrize(
    "start_args, expected",
    [([], "no delegation"), (["--cpu-shares=2"], "cannot be mixed")],
)
def test_unavailable_strategy_never_starts_an_unlimited_instance(
    monkeypatch, start_args, expected
):
    def not_delegated(*_limits):
        raise RuntimeError("no delegation")

    run = MagicMock()
    monkeypatch.setattr(cgroups, "preflight_native_limits", _missing_systemd)
    monkeypatch.setattr(cgroups, "create_delegated_cgroup", not_delegated)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(
        RuntimeError, match=f"systemd.*delegated limits unavailable:.*{expected}"
    ):
        endpoint_method(_ContainerActor, "start_instance")(
            _ContainerActor(),
            "image.sif",
            "inst",
            start_args,
            {},
            [],
            limits=(0.5, None, None),
        )
    run.assert_not_called()


def test_native_launch_failure_does_not_retry_with_delegation(monkeypatch):
    delegated = MagicMock()
    monkeypatch.setattr(cgroups, "preflight_native_limits", lambda _env: None)
    monkeypatch.setattr(cgroups, "create_delegated_cgroup", delegated)
    run = MagicMock(
        side_effect=subprocess.CalledProcessError(1, "apptainer", stderr="boot failed")
    )
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="boot failed"):
        endpoint_method(_ContainerActor, "start_instance")(
            _ContainerActor(),
            "image.sif",
            "inst",
            [],
            {},
            [],
            limits=(0.5, 512 << 20, None),
        )
    assert run.call_args.args[0] == [
        "apptainer",
        "instance",
        "start",
        "--cleanenv",
        "--cpus",
        "0.5",
        "--memory",
        str(512 << 20),
        "--memory-swap",
        str(1 << 30),
        "image.sif",
        "inst",
    ]
    delegated.assert_not_called()


@pytest.mark.parametrize("boot_fails", [False, True])
def test_actor_cgroup_hook_wraps_start_and_cleans_up(tmp_path, monkeypatch, boot_fails):
    group = tmp_path / "instance-cgroup"
    group.mkdir()
    monkeypatch.setattr(cgroups, "preflight_native_limits", _missing_systemd)
    monkeypatch.setattr(cgroups, "create_delegated_cgroup", lambda *_args: str(group))
    commands = []

    def run(argv, **_kwargs):
        commands.append(argv)
        if boot_fails:
            raise subprocess.CalledProcessError(1, argv, stderr="boot failed")
        return subprocess.CompletedProcess(argv, 0, '{"instances": []}', "")

    monkeypatch.setattr(subprocess, "run", run)
    actor = _ContainerActor()
    start = endpoint_method(_ContainerActor, "start_instance")
    args = (actor, "image.sif", "inst", [], {}, [])
    if boot_fails:
        with pytest.raises(RuntimeError, match="boot failed"):
            start(*args, limits=(0.5, 512 << 20, None))
    else:
        assert start(*args, limits=(0.5, 512 << 20, None)) == cgroups.within_cgroup(
            str(group), []
        )
        assert group.is_dir()
        endpoint_method(_ContainerActor, "stop_instance")(actor, "inst")
        assert commands[1:3] == [
            ["apptainer", "instance", "stop", "inst"],
            ["apptainer", "instance", "list", "--json"],
        ]
    assert commands[0][4:8] == [str(group), "apptainer", "instance", "start"]
    assert not group.exists()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_worker_returned_cgroup_is_reused_for_exec(asynchronous):
    options = ApptainerOptions(cpus=0.5, memory="128M")
    box = Container(MagicMock(), "image.sif", options=options)
    with pytest.raises(RuntimeError, match="Start the container"):
        box._host_argv(["true"], None, None)
    actor = MagicMock()
    box._actor_mesh = actor
    group = "/sys/fs/cgroup/delegated/agentbox-test"
    prefix = cgroups.within_cgroup(group, [])
    if asynchronous:
        from unittest.mock import AsyncMock

        actor.create_staging_dir.choose = AsyncMock(return_value="/tmp/staging")
        actor.start_instance.choose = AsyncMock(return_value=prefix)
        await box.astart()
    else:
        actor.create_staging_dir.choose.return_value.get.return_value = "/tmp/staging"
        actor.start_instance.choose.return_value.get.return_value = prefix
        box.start()
    assert actor.start_instance.choose.call_args.args[-1] == (0.5, 128 << 20, None)
    argv, _ = box._host_argv(["true"], None, None)
    assert argv[4:7] == [group, "apptainer", "exec"]
    assert argv[-1] == "true"


def test_delegation_skips_the_workers_own_cgroup(hierarchy, monkeypatch):
    # systemd user delegation: the worker's leaf is writable but holds processes.
    monkeypatch.setattr(os, "access", lambda p, mode: True)
    (hierarchy / "workload" / "cgroup.subtree_control").write_text("")
    monkeypatch.setattr(cgroups, "_set_control", lambda *args: None)
    child = Path(cgroups.create_delegated_cgroup(0.5, None))
    assert child.parent == hierarchy


def test_delegation_continues_past_ancestors_without_controllers(
    hierarchy, monkeypatch
):
    (hierarchy / "cgroup.subtree_control").write_text("memory")
    mount = hierarchy.parent
    (mount / "cgroup.procs").touch()
    (mount / "cgroup.subtree_control").write_text("cpu memory")
    monkeypatch.setattr(cgroups, "_set_control", lambda *args: None)
    child = Path(cgroups.create_delegated_cgroup(0.5, None))
    assert child.parent == mount
    assert not list(hierarchy.glob("agentbox-*"))


def test_delegated_swap_matches_apptainer_memory_swap(hierarchy, monkeypatch):
    writes = []
    monkeypatch.setattr(cgroups, "_set_control", lambda *args: writes.append(args[1:]))
    monkeypatch.setattr(cgroups, "_has_swap_accounting", lambda _group: True)
    for memory_swap in (None, "0", "768M", "512M", "-1"):
        memory, swap = cgroups.parse_memory_limits("512M", memory_swap)
        cgroups.create_delegated_cgroup(None, memory, swap)
    assert [w for w in writes if w[0] == "memory.swap.max"] == [
        ("memory.swap.max", str(512 * 1024**2)),  # Unset: swap up to memory.
        ("memory.swap.max", str(512 * 1024**2)),
        ("memory.swap.max", str(256 * 1024**2)),
        ("memory.swap.max", "0"),
        ("memory.swap.max", "max"),
    ]


def _busy_rmdir(monkeypatch, busy_until):
    rmdir = Path.rmdir

    def fake(self):
        if not busy_until(self):
            raise OSError(errno.EBUSY, "Device or resource busy")
        rmdir(self)

    monkeypatch.setattr(Path, "rmdir", fake)
    sleep = MagicMock()
    monkeypatch.setattr(cgroups.time, "sleep", sleep)
    return sleep


def test_removal_backs_off_when_events_file_is_missing(tmp_path, monkeypatch):
    group = tmp_path / "group"
    group.mkdir()
    can_remove = iter([False, False, False, True])
    sleep = _busy_rmdir(monkeypatch, lambda _path: next(can_remove))
    monkeypatch.setattr(cgroups, "time", MagicMock(monotonic=lambda: 0.0, sleep=sleep))

    cgroups.remove_delegated_cgroup(str(group))

    assert not group.exists()
    assert sleep.call_args_list == [call(0.05)] * 3


def test_removal_polls_until_cgroup_is_empty(tmp_path, monkeypatch):
    group = tmp_path / "group"
    group.mkdir()
    events = group / "cgroup.events"
    events.write_text("populated 1\nfrozen 0\n")

    def empty(_path):
        if "populated 0" not in events.read_text():
            return False
        events.unlink()  # The kernel removes control files on rmdir.
        return True

    sleep = _busy_rmdir(monkeypatch, empty)
    sleep.side_effect = AssertionError("populated cgroups should wait for events")
    poller = MagicMock()

    def notify(_timeout):
        populated = 1 if poller.poll.call_count == 1 else 0
        events.write_text(f"populated {populated}\nfrozen 1\n")

    poller.poll.side_effect = notify
    monkeypatch.setattr(cgroups.select, "poll", lambda: poller)

    cgroups.remove_delegated_cgroup(str(group))

    assert not group.exists()
    assert poller.poll.call_count == 2
    watched, mask = poller.register.call_args.args
    assert watched.name == str(events)
    assert mask == select.POLLPRI
    sleep.assert_not_called()


def test_removal_retries_when_rmdir_is_busy_but_cgroup_is_empty(tmp_path, monkeypatch):
    group = tmp_path / "group"
    group.mkdir()
    events = group / "cgroup.events"
    events.write_text("populated 0\n")

    def empty(_path):
        if not sleep.called:
            return False
        events.unlink()
        return True

    sleep = _busy_rmdir(monkeypatch, empty)
    monkeypatch.setattr(cgroups, "time", MagicMock(monotonic=lambda: 0.0, sleep=sleep))
    poll = MagicMock(side_effect=AssertionError("an empty cgroup cannot empty again"))
    monkeypatch.setattr(cgroups.select, "poll", poll)

    cgroups.remove_delegated_cgroup(str(group), timeout=0.01)

    assert not group.exists()
    sleep.assert_called_once_with(0.01)
    poll.assert_not_called()


@pytest.mark.parametrize(
    "empties_after_kill", [True, False], ids=["empties-after-kill", "still-busy"]
)
def test_removal_kills_processes_left_after_the_timeout(
    tmp_path, monkeypatch, empties_after_kill
):
    group = tmp_path / "group"
    group.mkdir()
    kill = group / "cgroup.kill"
    kill.write_text("0")
    events = group / "cgroup.events"
    events.write_text("populated 1\n")
    now = 0.0

    def empty(_path):
        if "populated 0" not in events.read_text():
            return False
        kill.unlink()
        events.unlink()
        return True

    def wait(timeout_ms):
        nonlocal now
        if poller.poll.call_count == 1:
            assert timeout_ms == 1000
            assert kill.read_text() == "0"
            now += timeout_ms / 1000
        else:
            assert poller.poll.call_count == 2
            assert timeout_ms == cgroups._KILL_GRACE_S * 1000
            assert kill.read_text() == "1"
            if empties_after_kill:
                events.write_text("populated 0\n")
            else:
                now += timeout_ms / 1000

    sleep = _busy_rmdir(monkeypatch, empty)
    sleep.side_effect = AssertionError("populated cgroups should wait for events")
    monkeypatch.setattr(cgroups, "time", MagicMock(monotonic=lambda: now, sleep=sleep))
    poller = MagicMock()
    poller.poll.side_effect = wait
    monkeypatch.setattr(cgroups.select, "poll", lambda: poller)
    set_control = MagicMock(wraps=cgroups._set_control)
    monkeypatch.setattr(cgroups, "_set_control", set_control)

    if empties_after_kill:
        cgroups.remove_delegated_cgroup(str(group), timeout=1)
        assert not group.exists()
    else:
        with pytest.raises(OSError) as error:
            cgroups.remove_delegated_cgroup(str(group), timeout=1)
        assert error.value.errno == errno.EBUSY
        assert group.is_dir()

    set_control.assert_called_once_with(group, "cgroup.kill", "1")
    assert poller.poll.call_count == 2
    sleep.assert_not_called()


def test_removal_reports_a_cgroup_that_stays_busy(tmp_path, monkeypatch):
    group = tmp_path / "group"
    group.mkdir()
    _busy_rmdir(monkeypatch, lambda _p: False)
    with pytest.raises(OSError, match="busy"):
        cgroups.remove_delegated_cgroup(str(group), timeout=0)
    assert group.exists()


def test_command_build_failure_removes_the_cgroup(tmp_path, monkeypatch):
    group = tmp_path / "instance-cgroup"
    group.mkdir()
    monkeypatch.setattr(cgroups, "preflight_native_limits", _missing_systemd)
    monkeypatch.setattr(cgroups, "create_delegated_cgroup", lambda *_args: str(group))

    def broken(*_args, **_kwargs):
        raise ValueError("bad start command")

    monkeypatch.setattr(container_module, "_build_start_cmd", broken)
    actor = _ContainerActor()
    with pytest.raises(ValueError, match="bad start command"):
        endpoint_method(_ContainerActor, "start_instance")(
            actor, "image.sif", "inst", [], {}, [], limits=(0.5, None, None)
        )
    assert not group.exists()
    assert actor._cgroup_hook.path is None


def test_start_retries_a_cgroup_left_by_a_failed_boot(tmp_path, monkeypatch):
    stale, fresh = tmp_path / "stale", tmp_path / "fresh"
    stale.mkdir()
    fresh.mkdir()
    monkeypatch.setattr(cgroups, "preflight_native_limits", _missing_systemd)
    monkeypatch.setattr(cgroups, "create_delegated_cgroup", lambda *_args: str(fresh))
    monkeypatch.setattr(
        subprocess, "run", lambda argv, **_kw: subprocess.CompletedProcess(argv, 0)
    )
    actor = _ContainerActor()
    actor._cgroup_hook = cgroups._DelegatedCgroupHook(0.5, None, None)
    actor._cgroup_hook.path = str(stale)
    start = endpoint_method(_ContainerActor, "start_instance")
    assert start(
        actor, "image.sif", "inst", [], {}, [], limits=(0.5, None, None)
    ) == cgroups.within_cgroup(str(fresh), [])
    assert not stale.exists()

    # A running instance keeps its cgroup, and a rejected start changes nothing.
    actor._launcher_env = {"KEEP": "1"}
    with pytest.raises(RuntimeError, match="Stop the instance"):
        start(actor, "image.sif", "inst", [], {}, [], limits=(0.5, None, None))
    assert fresh.exists()
    assert actor._launcher_env == {"KEEP": "1"}


def test_only_an_explicit_swap_limit_requires_swap_accounting(hierarchy, monkeypatch):
    # The fixture's cgroups have no memory.swap.max, like swapaccount=0 kernels.
    set_control = cgroups._set_control
    monkeypatch.setattr(
        cgroups,
        "_set_control",
        lambda path, name, value: name == "memory.swap.max"
        and set_control(path, name, value),
    )
    child = cgroups.create_delegated_cgroup(None, 512 << 20)
    cgroups.remove_delegated_cgroup(child)
    with pytest.raises(FileNotFoundError, match="memory.swap.max"):
        cgroups.create_delegated_cgroup(None, 512 << 20, 1 << 30)
    assert not list(hierarchy.glob("agentbox-*"))
