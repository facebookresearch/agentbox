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

"""Build TerminalBench and TMax task images from source, natively per architecture.

The published task images are amd64-only, so arm64 hosts (e.g. GB300 nodes) cannot
run them. Both datasets ship enough source to rebuild them anywhere:

- TerminalBench 2.0: each task has ``environment/Dockerfile``. It is converted to an
  Apptainer definition: Docker stages become Apptainer stages, ``COPY --from`` becomes
  ``%files from``, and every RUN/COPY is replayed in order inside ``%post``.
- TMax: every image is ``ubuntu:22.04`` plus the task's ``setup.sh`` from AI2's
  ``task-data.tar.gz``.

Every image also gets two fixes AgentBox boxes need: apt downloads as root (on
clusters whose egress only admits the submitting user's uid, apt's ``_apt`` user has
no network) and ``tmux``/``asciinema`` (Harbor's agent setup expects them).

Output, under ``--out``::

    <arch>/<dataset>/<task>.sif      the image
    <arch>/<dataset>/<task>.json     sidecar: workdir, source image, build time
    <arch>/<dataset>/manifest.json   per-task build and check status
    <arch>/<image key>.sif / .json   symlinks keyed by the task's Docker image, which
                                     is how the runtime looks images up

``--check`` grades each built image the way Harbor does, in an AgentBox container
with a private network: TerminalBench runs ``solution/solve.sh`` then
``tests/test.sh`` and expects reward 1; TMax has no reference solutions, so it runs
``tests/test.sh`` on the untouched task and expects a clean reward 0.

Usage:
    python -m rl.common.build_images --dataset tb2 \\
        --tasks ~/.cache/harbor/local_terminal-bench-2-0 --out /shared/sif --check
    python -m rl.common.build_images --dataset tmax \\
        --tasks ~/.cache/harbor/local_tmax_v1 --tmax-task-data tmax/task-data.tar.gz \\
        --out /shared/sif --only task_000000_c19dda5b,task_000001_1a03ebc5

Prerequisites: ``apptainer`` with working ``--fakeroot`` on a host of the target
architecture; put ``APPTAINER_CACHEDIR``/``TMPDIR`` on local disk.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import dataclasses
import json
import logging
import os
import platform
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DATASETS = ("tb2", "tmax")
TMAX_BASE = "ubuntu:22.04"
TMAX_WORKDIR = "/home/user"

# Clusters whose egress admits only the submitting user's uid cut off apt's _apt
# sandbox user (a subuid inside --fakeroot); download as root instead.
APT_FIX = (
    "mkdir -p /etc/apt/apt.conf.d && "
    "echo 'APT::Sandbox::User \"root\";' > /etc/apt/apt.conf.d/99-sandbox-root"
)
# Harbor's agent setup expects these; several reference solutions use tmux too.
HARNESS_DEPS = (
    "if command -v apt-get >/dev/null; then apt-get update -qq && "
    "apt-get install -y -qq --no-install-recommends tmux asciinema >/dev/null "
    "|| true; fi"
)
WORKDIR_LABEL = "tb.workdir"


class Unsupported(Exception):
    """The Dockerfile uses something the converter cannot express."""


# --------------------------------------------------------------------------
# Dockerfile -> Apptainer definition
# --------------------------------------------------------------------------


def logical_lines(text: str) -> list[str]:
    """Join backslash continuations and drop comments and blank lines.

    Docker removes the backslash-newline and concatenates the lines as they are,
    so ``apt-get install \\`` + ``    git`` becomes one command.
    """
    out: list[str] = []
    cur = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.lstrip()
        if stripped.startswith("#") or (not cur and not stripped):
            continue
        if line.endswith("\\"):
            cur += line[:-1]
            continue
        cur += line
        out.append(cur.strip())
        cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_env(args: str) -> list[tuple[str, str]]:
    """Parse ``ENV`` arguments: ``K=V K2=V2`` or the legacy ``K value``."""
    toks = shlex.split(args)
    if len(toks) >= 2 and "=" not in toks[0]:
        return [(toks[0], " ".join(toks[1:]))]
    pairs = []
    for tok in toks:
        key, _, value = tok.partition("=")
        pairs.append((key, value))
    return pairs


def copy_cmd(root: str, srcs: list[str], dst: str) -> list[str]:
    """Shell commands replaying ``COPY srcs dst`` from *root* inside ``%post``.

    Follows Docker semantics: a directory source copies its contents; a file goes
    into *dst* when *dst* is a directory (or ends with ``/``, or there are several
    sources), else becomes *dst*.
    """
    dir_dst = "true" if len(srcs) > 1 or dst.endswith("/") else "false"
    d = shlex.quote(dst)
    out = []
    for src in srcs:
        src = src.strip("/") if root != "/.ctx" else (src.rstrip("/") or ".")
        pattern = src if any(c in src for c in "*?[") else shlex.quote(src)
        out.append(
            f"cd {root} && for f in {pattern}; do "
            f'if [ -d "$f" ]; then mkdir -p {d} && cp -a "$f"/. {d}/; '
            f'elif {dir_dst} || [ -d {d} ]; then mkdir -p {d} && cp -a "$f" {d}/; '
            f'else mkdir -p "$(dirname {d})" && cp -a "$f" {d}; fi; done'
        )
    return out


@dataclasses.dataclass
class _Stage:
    name: str
    base: str
    workdir: str = "/"
    env: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    post: list[str] = dataclasses.field(default_factory=list)
    uses_ctx: bool = False
    files_from: dict[str, list[str]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Definition:
    """An Apptainer definition plus the image's final working directory."""

    text: str
    workdir: str


def dockerfile_to_def(dockerfile: str, context_dir: str) -> Definition:
    """Convert a Dockerfile to an Apptainer definition.

    Args:
        dockerfile: The Dockerfile text.
        context_dir: The build context, copied into the image at ``/.ctx`` and
            removed at the end of ``%post``.

    Raises:
        Unsupported: For instructions or forms the converter does not handle
            (``USER``, ``SHELL``, exec-form or flagged ``RUN``, ...).
    """
    stages: list[_Stage] = []
    image_stages: dict[str, _Stage] = {}
    for line in logical_lines(dockerfile):
        instr, _, args = line.partition(" ")
        instr, args = instr.upper(), args.strip()
        if instr == "FROM":
            toks = args.split()
            named = len(toks) >= 3 and toks[1].lower() == "as"
            stages.append(_Stage(toks[2] if named else f"s{len(stages)}", toks[0]))
            continue
        if not stages:
            if instr == "ARG":
                continue
            raise Unsupported(f"{instr} before FROM")
        st = stages[-1]
        if instr == "WORKDIR":
            st.workdir = (
                args if args.startswith("/") else f"{st.workdir.rstrip('/')}/{args}"
            )
            st.post.append(f"mkdir -p {shlex.quote(st.workdir)}")
        elif instr == "ENV":
            pairs = parse_env(args)
            st.env.extend(pairs)
            st.post.extend(f"export {k}={shlex.quote(v)}" for k, v in pairs)
        elif instr == "ARG":
            key, _, value = args.partition("=")
            st.post.append(f"export {key}={shlex.quote(value)}")
        elif instr == "RUN":
            if args.startswith("["):
                raise Unsupported("exec-form RUN")
            if args.startswith("--"):
                raise Unsupported(f"RUN flags: {args.split()[0]}")
            st.post.append(
                f"cd {shlex.quote(st.workdir)} && /bin/sh -c {shlex.quote(args)}"
            )
        elif instr in ("COPY", "ADD"):
            toks = shlex.split(args)
            frm = next(
                (t.split("=", 1)[1] for t in toks if t.startswith("--from=")), None
            )
            toks = [t for t in toks if not t.startswith("--")]
            if len(toks) < 2:
                raise Unsupported(f"{instr} needs a source and a destination")
            *srcs, dst = toks
            if instr == "ADD" and any("://" in s for s in srcs):
                raise Unsupported("ADD from a URL")
            if not dst.startswith("/"):
                dst = f"{st.workdir.rstrip('/')}/{dst}"
            if frm is None:
                st.uses_ctx = True
                st.post.extend(copy_cmd("/.ctx", srcs, dst))
                continue
            src_stage = next((x.name for x in stages[:-1] if x.name == frm), None)
            if src_stage is None:
                if frm not in image_stages:
                    image_stages[frm] = _Stage(f"img{len(image_stages)}", frm)
                src_stage = image_stages[frm].name
            st.files_from.setdefault(src_stage, []).extend(srcs)
            st.post.extend(copy_cmd(f"/.from/{src_stage}", srcs, dst))
        elif instr in ("CMD", "ENTRYPOINT", "EXPOSE", "LABEL", "VOLUME"):
            pass
        else:
            raise Unsupported(f"instruction {instr}")
    if not stages:
        raise Unsupported("no FROM")

    final = stages[-1]
    # Only the final stage and what it (transitively) copies from get built.
    by_name = {x.name: x for x in stages}
    needed, todo = {final.name}, [final]
    while todo:
        for dep in todo.pop().files_from:
            if dep not in needed:
                needed.add(dep)
                if dep in by_name:
                    todo.append(by_name[dep])

    parts = [
        f"Bootstrap: docker\nFrom: {x.base}\nStage: {x.name}\n"
        for x in image_stages.values()
        if x.name in needed
    ]
    for x in stages:
        if x.name not in needed:
            continue
        is_final = x is final
        body = [
            "set -e",
            "export HOME=/root DEBIAN_FRONTEND=noninteractive",
            APT_FIX,
            *x.post,
            *([HARNESS_DEPS] if is_final else []),
            "rm -rf /.ctx /.from",
        ]
        text = f"Bootstrap: docker\nFrom: {x.base}\nStage: {x.name}\n\n"
        if x.uses_ctx:
            text += f"%files\n    {context_dir} /.ctx\n\n"
        for dep, paths in x.files_from.items():
            text += f"%files from {dep}\n"
            text += "".join(
                f"    /{p.strip('/')} /.from/{dep}/{p.strip('/')}\n" for p in paths
            )
            text += "\n"
        if is_final:
            envs = "\n".join(f"    export {k}={shlex.quote(v)}" for k, v in x.env)
            text += f"%environment\n{envs}\n\n"
        text += "%post\n" + "\n".join(f"    {p}" for p in body) + "\n"
        if is_final:
            text += f"\n%labels\n    {WORKDIR_LABEL} {x.workdir}\n"
        parts.append(text)
    return Definition("\n".join(parts), final.workdir)


def tmax_def(setup_sh: str, base: str = TMAX_BASE) -> Definition:
    """Apptainer definition for a TMax task: *base* plus its ``setup.sh``."""
    text = (
        f"Bootstrap: docker\nFrom: {base}\n\n"
        f"%files\n    {setup_sh} /opt/tmax-setup.sh\n\n"
        "%post\n"
        "    export HOME=/root DEBIAN_FRONTEND=noninteractive\n"
        f"    {APT_FIX}\n"
        "    cd /root && bash /opt/tmax-setup.sh\n"
        "    rm -f /opt/tmax-setup.sh\n"
        f"    {HARNESS_DEPS}\n"
        f"\n%labels\n    {WORKDIR_LABEL} {TMAX_WORKDIR}\n"
    )
    return Definition(text, TMAX_WORKDIR)


# --------------------------------------------------------------------------
# Tasks, paths and lookup
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Task:
    """One Harbor task directory."""

    name: str
    path: Path
    image: str
    """The task's Docker image (``[environment].docker_image``)."""
    workdir: str | None


def load_tasks(tasks_dir: Path, only: Iterable[str] | None = None) -> list[Task]:
    """Harbor task directories under *tasks_dir* (those with a ``task.toml``)."""
    wanted = set(only) if only else None
    tasks = []
    for path in sorted(p for p in tasks_dir.iterdir() if (p / "task.toml").is_file()):
        if wanted is not None and path.name not in wanted:
            continue
        env = tomllib.loads((path / "task.toml").read_text()).get("environment", {})
        tasks.append(
            Task(path.name, path, env.get("docker_image", ""), env.get("workdir"))
        )
    if wanted is not None:
        missing = wanted - {t.name for t in tasks}
        if missing:
            raise SystemExit(f"tasks not found in {tasks_dir}: {sorted(missing)}")
    return tasks


def host_arch() -> str:
    """This host's architecture as Linux reports it (``aarch64``, ``x86_64``)."""
    return platform.machine()


def image_key(image: str) -> str:
    """File name stem for a Docker image reference.

    Runtimes find a task's image at ``<sif_dir>/<arch>/<image_key(image)>.sif``,
    so any runtime that reads these images must use the same mapping.
    """
    return image.replace("/", "_").replace(":", "_")


def sif_path(out: Path, dataset: str, task: str, arch: str | None = None) -> Path:
    """Where the image for *task* is written."""
    return out / (arch or host_arch()) / dataset / f"{task}.sif"


def lookup_sif(
    sif_dir: str | Path, image: str, arch: str | None = None
) -> tuple[Path, dict[str, Any]] | None:
    """Find the prebuilt image for Docker image *image*: ``(sif, sidecar)`` or None.

    The runtime knows a task only by its Docker image, so builds publish a symlink
    ``<sif_dir>/<arch>/<image key>.sif`` (and ``.json``) next to the dataset tree.
    """
    sif = Path(sif_dir) / (arch or host_arch()) / f"{image_key(image)}.sif"
    if not sif.exists():
        return None
    meta_path = sif.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return sif, meta


def _replace_symlink(link: Path, target: Path) -> None:
    tmp = link.with_name(f".{link.name}.{os.getpid()}")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(os.path.relpath(target, link.parent))
    os.replace(tmp, link)


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def update_manifest(manifest: Path, updates: dict[str, dict[str, Any]]) -> None:
    """Merge per-task *updates* into *manifest*."""
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    for task, fields in updates.items():
        data.setdefault(task, {}).update(fields)
    _write_json(manifest, data)


def extract_tmax_setups(tarball: Path, tasks: Iterable[str], dest: Path) -> set[str]:
    """Extract ``<task>/setup.sh`` for *tasks* from AI2's TMax task-data tarball.

    Returns the tasks found; each lands at ``dest/<task>/setup.sh``.
    """
    wanted = set(tasks)
    found: set[str] = set()
    with tarfile.open(tarball) as tar:
        for member in tar:
            parts = Path(member.name).parts
            if len(parts) < 2 or parts[-1] != "setup.sh" or not member.isfile():
                continue
            task = parts[-2]
            if task not in wanted:
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            (dest / task).mkdir(parents=True, exist_ok=True)
            (dest / task / "setup.sh").write_bytes(src.read())
            found.add(task)
            if found == wanted:
                break
    return found


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


def definition_for(task: Task, dataset: str, tmax_setups: Path | None) -> Definition:
    if dataset == "tb2":
        env_dir = task.path / "environment"
        dockerfile = env_dir / "Dockerfile"
        if not dockerfile.is_file():
            raise Unsupported(f"no {dockerfile}")
        return dockerfile_to_def(dockerfile.read_text(), str(env_dir))
    setup = (tmax_setups / task.name / "setup.sh") if tmax_setups else None
    if setup is None or not setup.is_file():
        raise Unsupported("no setup.sh in the TMax task data")
    return tmax_def(str(setup))


def build_one(
    task: Task,
    dataset: str,
    out: Path,
    tmax_setups: Path | None,
    *,
    rebuild: bool = False,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    """Build one task's image; return its manifest entry."""
    sif = sif_path(out, dataset, task.name)
    sif.parent.mkdir(parents=True, exist_ok=True)
    if sif.exists() and not rebuild:
        return {"build": "cached"}
    try:
        definition = definition_for(task, dataset, tmax_setups)
    except Unsupported as e:
        return {"build": "unsupported", "error": str(e)}
    def_path = sif.with_suffix(".def")
    def_path.write_text(definition.text)
    log_path = sif.with_suffix(".build.log")
    partial = sif.with_name(f".{sif.name}.partial")
    started = time.monotonic()
    with open(log_path, "w") as log:
        try:
            proc = subprocess.run(
                ["apptainer", "build", "--force", "--fakeroot", str(partial)]
                + [str(def_path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
    seconds = round(time.monotonic() - started, 1)
    if not ok:
        partial.unlink(missing_ok=True)
        return {"build": "failed", "build_seconds": seconds, "log": str(log_path)}
    os.replace(partial, sif)
    workdir = task.workdir or definition.workdir
    _write_json(
        sif.with_suffix(".json"),
        {
            "task": task.name,
            "dataset": dataset,
            "arch": host_arch(),
            "image": task.image,
            "workdir": workdir,
            "build_seconds": seconds,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )
    if task.image:
        key_dir = out / host_arch()
        _replace_symlink(key_dir / f"{image_key(task.image)}.sif", sif)
        _replace_symlink(
            key_dir / f"{image_key(task.image)}.json", sif.with_suffix(".json")
        )
    return {"build": "ok", "build_seconds": seconds, "workdir": workdir}


def build_all(
    tasks: list[Task],
    dataset: str,
    out: Path,
    tmax_setups: Path | None,
    *,
    parallel: int,
    rebuild: bool,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    manifest = out / host_arch() / dataset / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = {
            pool.submit(build_one, t, dataset, out, tmax_setups, rebuild=rebuild): t
            for t in tasks
        }
        for fut in concurrent.futures.as_completed(futures):
            task = futures[fut]
            results[task.name] = fut.result()
            update_manifest(manifest, {task.name: results[task.name]})
            logger.info("build %s: %s", task.name, results[task.name])
    return results


# --------------------------------------------------------------------------
# Check: grade each image the way Harbor does, inside an AgentBox container
# --------------------------------------------------------------------------


def _reward(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict) and "reward" in value:
        return float(value["reward"])
    return None


async def check_one(
    machine: Any,
    network: Any,
    task: Task,
    dataset: str,
    out: Path,
    *,
    overlay_root: str,
    timeout: float,
) -> dict[str, Any]:
    """Run one task's grading in a fresh container; return its check entry."""
    from agentbox import ApptainerOptions, Container

    sif = sif_path(out, dataset, task.name)
    meta = json.loads(sif.with_suffix(".json").read_text())
    workdir = meta.get("workdir") or "/"
    overlay = f"{overlay_root}/{dataset}-{task.name}-{os.getpid()}"
    await machine.arun(["rm", "-rf", overlay])
    await machine.arun(["mkdir", "-p", overlay], check=True)
    options = ApptainerOptions(fakeroot=True, overlay=[overlay])
    env: dict[str, str] = {}
    if network is not None:
        options = network.container_options(options)
        env = network.container_env(env)
    box = Container(machine, str(sif), options=options, env=env)
    started = time.monotonic()
    entry: dict[str, Any] = {}
    try:
        await box.astart()
        if network is not None:
            await network.aattach(box)
        await box.aupload(str(task.path / "tests"), "/tests")
        run_env = {"TAR_OPTIONS": "--no-same-owner"}
        await box.arun(["mkdir", "-p", "/logs/verifier"], check=True)
        if dataset == "tb2":
            await box.aupload(str(task.path / "solution"), "/solution")
            solve = await box.arun(
                ["bash", "/solution/solve.sh"],
                cwd=workdir,
                env=run_env,
                timeout=timeout,
            )
            entry["solve_rc"] = solve.returncode
        test = await box.arun(
            ["bash", "/tests/test.sh"], cwd=workdir, env=run_env, timeout=timeout
        )
        entry["test_rc"] = test.returncode
        text = await box.arun(
            [
                "sh",
                "-c",
                "cat /logs/verifier/reward.txt 2>/dev/null || "
                "cat /logs/verifier/reward.json 2>/dev/null",
            ]
        )
        reward = _reward(text.stdout)
        entry["reward"] = reward
        expected = 1.0 if dataset == "tb2" else 0.0
        entry["check"] = "pass" if reward == expected else "fail"
        if reward != expected:
            entry["test_tail"] = (test.stdout + test.stderr)[-2000:]
    except Exception as e:  # report and keep checking the other tasks
        entry.update(check="error", error=f"{type(e).__name__}: {e}"[-2000:])
    finally:
        try:
            if network is not None:
                await network.adetach(box)
        except Exception:
            logger.warning("detach failed for %s", task.name, exc_info=True)
        try:
            await box.astop()
        except Exception:
            logger.warning("stop failed for %s", task.name, exc_info=True)
        await machine.arun(["rm", "-rf", overlay])
    entry["check_seconds"] = round(time.monotonic() - started, 1)
    return entry


async def check_all(
    tasks: list[Task],
    dataset: str,
    out: Path,
    *,
    parallel: int,
    private_network: bool,
    overlay_root: str,
    timeout: float,
) -> dict[str, dict[str, Any]]:
    from agentbox import AgentBoxManager
    from agentbox.applications.private_network import PrivateNetwork

    manifest = out / host_arch() / dataset / "manifest.json"
    built = [t for t in tasks if sif_path(out, dataset, t.name).exists()]
    results: dict[str, dict[str, Any]] = {}
    sem = asyncio.Semaphore(parallel)
    async with AgentBoxManager.create_local(num_workers=1) as manager:
        async with manager.aacquire_machine() as machine:
            network = PrivateNetwork(machine) if private_network else None
            if network is not None:
                await network.__aenter__()
            try:

                async def one(task: Task) -> None:
                    async with sem:
                        entry = await check_one(
                            machine,
                            network,
                            task,
                            dataset,
                            out,
                            overlay_root=overlay_root,
                            timeout=timeout,
                        )
                    results[task.name] = entry
                    update_manifest(manifest, {task.name: entry})
                    logger.info("check %s: %s", task.name, entry.get("check"))

                await asyncio.gather(*(one(t) for t in built))
            finally:
                if network is not None:
                    await network.__aexit__(None, None, None)
    return results


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_only(value: str | None) -> list[str] | None:
    if not value:
        return None
    if os.path.isfile(value):
        return Path(value).read_text().split()
    return [v for v in value.replace(",", " ").split() if v]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="Harbor task dir")
    parser.add_argument(
        "--tmax-task-data", type=Path, help="AI2's TMax task-data.tar.gz (tmax only)"
    )
    parser.add_argument("--out", type=Path, required=True, help="SIF output root")
    parser.add_argument(
        "--only", help="comma/space-separated task names, or a file listing them"
    )
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--no-build", action="store_true", help="only --check")
    parser.add_argument("--check", action="store_true", help="grade built images")
    parser.add_argument(
        "--no-private-network",
        action="store_true",
        help="check on the shared host network (tasks may clash on ports)",
    )
    parser.add_argument(
        "--overlay-root",
        default=os.path.join(tempfile.gettempdir(), "agentbox-check-overlays"),
        help="node-local directory for per-box writable overlays",
    )
    parser.add_argument("--check-timeout", type=float, default=3600.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.dataset == "tmax" and not args.no_build and not args.tmax_task_data:
        parser.error("--tmax-task-data is required to build TMax images")
    if shutil.which("apptainer") is None:
        parser.error("apptainer is not on PATH")
    tasks = load_tasks(args.tasks.expanduser(), _parse_only(args.only))
    out = args.out.expanduser()

    summary: dict[str, Any] = {"arch": host_arch(), "dataset": args.dataset}
    with tempfile.TemporaryDirectory() as tmp:
        if not args.no_build:
            setups = None
            if args.dataset == "tmax":
                setups = Path(tmp)
                found = extract_tmax_setups(
                    args.tmax_task_data.expanduser(), (t.name for t in tasks), setups
                )
                logger.info("extracted %d/%d TMax setup.sh", len(found), len(tasks))
            built = build_all(
                tasks,
                args.dataset,
                out,
                setups,
                parallel=args.parallel,
                rebuild=args.rebuild,
            )
            counts: dict[str, int] = {}
            for entry in built.values():
                counts[entry["build"]] = counts.get(entry["build"], 0) + 1
            summary["build"] = counts
    if args.check:
        checked = asyncio.run(
            check_all(
                tasks,
                args.dataset,
                out,
                parallel=args.parallel,
                private_network=not args.no_private_network,
                overlay_root=args.overlay_root,
                timeout=args.check_timeout,
            )
        )
        counts = {}
        for entry in checked.values():
            counts[entry["check"]] = counts.get(entry["check"], 0) + 1
        summary["check"] = counts
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
