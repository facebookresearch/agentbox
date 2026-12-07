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

"""Tests for the TitanRL example's task image builder (no Apptainer needed)."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest
from rl.common import build_images as bi

TB2_CACHE = Path.home() / ".cache/harbor/local_terminal-bench-2-0"


def _post(text: str, stage: str | None = None) -> list[str]:
    """The ``%post`` lines of *stage* (default: the last stage)."""
    blocks = text.split("Bootstrap: docker\n")[1:]
    if stage is not None:
        blocks = [b for b in blocks if f"Stage: {stage}\n" in b]
    block = blocks[-1]
    post = block.split("%post\n", 1)[1].split("\n\n", 1)[0]
    return [line.strip() for line in post.splitlines()]


def test_continuations_join_and_comments_drop() -> None:
    lines = bi.logical_lines(
        "# header\nFROM ubuntu:24.04\n\nRUN apt-get install -y \\\n"
        "    # inline comment\n    git \\\n    curl\n"
    )
    assert lines == ["FROM ubuntu:24.04", "RUN apt-get install -y     git     curl"]


def test_env_forms() -> None:
    assert bi.parse_env("A=1 B='two words'") == [("A", "1"), ("B", "two words")]
    assert bi.parse_env("LEGACY some value") == [("LEGACY", "some value")]


def test_single_stage_workdir_env_copy_run(tmp_path: Path) -> None:
    d = bi.dockerfile_to_def(
        "FROM python:3.13-slim\nWORKDIR /app\nENV X=1\nCOPY setup.sh ./\n"
        'COPY data /app/data\nRUN bash setup.sh\nWORKDIR sub\nCMD ["bash"]\n',
        str(tmp_path),
    )
    assert d.workdir == "/app/sub"
    assert "From: python:3.13-slim" in d.text
    assert f"%files\n    {tmp_path} /.ctx" in d.text
    assert "export X=1" in d.text.split("%environment\n", 1)[1]
    assert f"{bi.WORKDIR_LABEL} /app/sub" in d.text
    post = _post(d.text)
    assert post[:3] == [
        "set -e",
        "export HOME=/root DEBIAN_FRONTEND=noninteractive",
        bi.APT_FIX,
    ]
    # Order is preserved: workdir, env, both copies, then the RUN in /app.
    run = post.index("cd /app && /bin/sh -c 'bash setup.sh'")
    assert any(p.startswith("cd /.ctx && for f in setup.sh") for p in post[:run])
    assert any("/app/data" in p for p in post[:run])
    assert post[-2:] == [bi.HARNESS_DEPS, "rm -rf /.ctx /.from"]


def test_multi_stage_and_copy_from_image(tmp_path: Path) -> None:
    d = bi.dockerfile_to_def(
        "FROM ubuntu:24.04 as build\n"
        "COPY --from=ghcr.io/astral-sh/uv:0.8.14 /uv /uvx /bin/\n"
        "RUN uv --version > /built.txt\n"
        "FROM ubuntu:24.04 AS target\n"
        "COPY --from=build /built.txt /app/built.txt\n"
        "WORKDIR /app\n",
        str(tmp_path),
    )
    text = d.text
    assert "From: ghcr.io/astral-sh/uv:0.8.14\nStage: img0" in text
    assert "%files from img0\n    /uv /.from/img0/uv\n    /uvx /.from/img0/uvx" in text
    assert "%files from build\n    /built.txt /.from/build/built.txt" in text
    # Only the final stage gets the harness deps and the workdir label.
    assert bi.HARNESS_DEPS not in _post(text, "build")
    assert bi.HARNESS_DEPS in _post(text, "target")
    assert text.count(bi.WORKDIR_LABEL) == 1
    assert d.workdir == "/app"


def test_unused_stage_is_not_built(tmp_path: Path) -> None:
    d = bi.dockerfile_to_def(
        "FROM alpine AS unused\nRUN true\nFROM ubuntu:24.04\nRUN true\n", str(tmp_path)
    )
    assert "Stage: unused" not in d.text


@pytest.mark.parametrize(
    "dockerfile",
    [
        "RUN true\n",
        "FROM ubuntu\nUSER nobody\n",
        'FROM ubuntu\nRUN ["echo", "hi"]\n',
        "FROM ubuntu\nRUN --mount=type=cache,target=/x true\n",
        "FROM ubuntu\nADD https://example.com/x /x\n",
    ],
)
def test_unsupported(dockerfile: str, tmp_path: Path) -> None:
    with pytest.raises(bi.Unsupported):
        bi.dockerfile_to_def(dockerfile, str(tmp_path))


def test_copy_semantics_in_a_shell(tmp_path: Path) -> None:
    """Run the generated COPY commands against a fake context and root."""
    ctx = tmp_path / "ctx"
    (ctx / "dir").mkdir(parents=True)
    (ctx / "dir" / "a.txt").write_text("a")
    (ctx / "f.txt").write_text("f")
    root = tmp_path / "root"
    (root / "existing").mkdir(parents=True)
    cmds = [
        *bi.copy_cmd(str(ctx), ["dir"], f"{root}/copied"),
        *bi.copy_cmd(str(ctx), ["f.txt"], f"{root}/renamed.txt"),
        *bi.copy_cmd(str(ctx), ["f.txt"], f"{root}/existing"),
        *bi.copy_cmd(str(ctx), ["f.txt"], f"{root}/newdir/"),
    ]
    # copy_cmd only special-cases the literal /.ctx root for stripping.
    subprocess.run(["sh", "-ec", "\n".join(cmds)], check=True)
    assert (root / "copied" / "a.txt").read_text() == "a"
    assert (root / "renamed.txt").read_text() == "f"
    assert (root / "existing" / "f.txt").read_text() == "f"
    assert (root / "newdir" / "f.txt").read_text() == "f"


def test_tmax_def() -> None:
    d = bi.tmax_def("/data/task_1/setup.sh")
    assert "From: ubuntu:22.04" in d.text
    assert "%files\n    /data/task_1/setup.sh /opt/tmax-setup.sh" in d.text
    assert bi.APT_FIX in d.text and bi.HARNESS_DEPS in d.text
    assert d.workdir == bi.TMAX_WORKDIR


def test_extract_tmax_setups(tmp_path: Path) -> None:
    tarball = tmp_path / "task-data.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        for name, data in [
            ("./task_a/setup.sh", b"echo a"),
            ("./task_a/tests/test.sh", b"x"),
            ("./task_b/setup.sh", b"echo b"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    found = bi.extract_tmax_setups(tarball, ["task_a", "task_c"], tmp_path / "out")
    assert found == {"task_a"}
    assert (tmp_path / "out" / "task_a" / "setup.sh").read_text() == "echo a"
    assert not (tmp_path / "out" / "task_b").exists()


def test_load_tasks_and_lookup(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "tasks"
    for name, image in [("t1", "org/t1:1"), ("t2", "org/t2:1")]:
        (tasks_dir / name).mkdir(parents=True)
        (tasks_dir / name / "task.toml").write_text(
            f'[environment]\ndocker_image = "{image}"\n'
        )
    (tasks_dir / "README.md").write_text("not a task")
    tasks = bi.load_tasks(tasks_dir)
    assert [t.name for t in tasks] == ["t1", "t2"]
    assert bi.load_tasks(tasks_dir, ["t2"])[0].image == "org/t2:1"
    with pytest.raises(SystemExit):
        bi.load_tasks(tasks_dir, ["nope"])

    out = tmp_path / "sif"
    sif = bi.sif_path(out, "tb2", "t1", arch="aarch64")
    sif.parent.mkdir(parents=True)
    sif.write_text("sif")
    sif.with_suffix(".json").write_text(json.dumps({"workdir": "/app"}))
    key_dir = out / "aarch64"
    bi._replace_symlink(key_dir / f"{bi.image_key('org/t1:1')}.sif", sif)
    bi._replace_symlink(
        key_dir / f"{bi.image_key('org/t1:1')}.json", sif.with_suffix(".json")
    )
    found = bi.lookup_sif(out, "org/t1:1", arch="aarch64")
    assert found is not None and found[0].resolve() == sif.resolve()
    assert found[1] == {"workdir": "/app"}
    assert bi.lookup_sif(out, "org/t2:1", arch="aarch64") is None


def test_manifest_merges(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    bi.update_manifest(manifest, {"t1": {"build": "ok"}})
    bi.update_manifest(manifest, {"t1": {"check": "pass"}, "t2": {"build": "failed"}})
    assert json.loads(manifest.read_text()) == {
        "t1": {"build": "ok", "check": "pass"},
        "t2": {"build": "failed"},
    }


def test_reward_parsing() -> None:
    assert bi._reward("1\n") == 1.0
    assert bi._reward('{"reward": 0.0}') == 0.0
    assert bi._reward("") is None
    assert bi._reward("garbage") is None


@pytest.mark.skipif(
    not TB2_CACHE.is_dir(), reason="TerminalBench 2.0 cache not present"
)
@pytest.mark.parametrize("task", ["fix-git", "financial-document-processor"])
def test_real_tb2_dockerfiles_convert(task: str) -> None:
    env_dir = TB2_CACHE / task / "environment"
    if not (env_dir / "Dockerfile").is_file():
        pytest.skip(f"{task} not in the cache")
    d = bi.dockerfile_to_def((env_dir / "Dockerfile").read_text(), str(env_dir))
    assert d.text.startswith("Bootstrap: docker")
    assert d.workdir.startswith("/")


@pytest.mark.skipif(
    not TB2_CACHE.is_dir(), reason="TerminalBench 2.0 cache not present"
)
def test_all_cached_tb2_dockerfiles_convert() -> None:
    for task in bi.load_tasks(TB2_CACHE):
        bi.definition_for(task, "tb2", None)
