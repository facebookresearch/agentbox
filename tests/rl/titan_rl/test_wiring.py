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


"""Tests for rl.titan_rl.wiring (no TitanRL needed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from agentbox.actors.mesh_schema import is_agentbox_failure
from rl.titan_rl.wiring import (
    AGENTBOX_PROCS,
    host_slices,
    interception_for_rank,
    unique_by_identity,
)


class FakeMesh:
    """A proc mesh of *size* procs whose slices record their coordinates."""

    def __init__(self, name: str, size: int) -> None:
        self.name = name
        self.procs = size

    def flatten(self, dim: str) -> FakeMesh:
        assert dim == "rank"
        return self

    def size(self) -> int:
        return self.procs

    def slice(self, **coords: int) -> tuple[str, dict[str, int]]:
        return (self.name, coords)


def test_host_slices_one_per_host() -> None:
    meshes = [FakeMesh("a", 2), FakeMesh("b", 1)]  # 2 hosts; this_host()
    assert host_slices(meshes) == [
        ("a", {"rank": 0}),
        ("a", {"rank": 1}),
        ("b", {"rank": 0}),
    ]


def test_unique_by_identity_keeps_order() -> None:
    a, b = object(), object()
    assert unique_by_identity([a, b, a, b, a]) == [a, b]


def test_agentbox_proc_names_are_classified_as_agentbox() -> None:
    def failure(mesh_name: str) -> SimpleNamespace:
        return SimpleNamespace(mesh_name=mesh_name)

    assert is_agentbox_failure(failure(f"{AGENTBOX_PROCS}_0-AbCdEf"))
    assert not is_agentbox_failure(failure("generator_0-xyz"))
    assert not is_agentbox_failure(failure("container_service-xyz"))


def test_interception_for_rank_sets_one_reachable_server() -> None:
    vf = pytest.importorskip("verifiers.v1")
    from verifiers.v1.configs.interception import InterceptionServerConfig

    env = vf.SingleAgentEnvConfig()
    out = interception_for_rank(env, host="10.1.2.3", base_port=47000, rank=5)
    assert isinstance(out.interception, InterceptionServerConfig)
    assert out.interception.tunnel.url == "http://10.1.2.3:47005"
    assert out.interception.tunnel.port == 47005
    # The input config is untouched; other fields carry over.
    assert env.interception.type == "elastic"
    assert out.agent == env.agent
    assert type(out) is type(env)


def test_interception_for_rank_rejects_bad_port() -> None:
    vf = pytest.importorskip("verifiers.v1")
    with pytest.raises(ValueError, match="out of range"):
        interception_for_rank(
            vf.SingleAgentEnvConfig(), host="h", base_port=65535, rank=1
        )
