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

import pytest
from rl.titan_rl.wiring import interception_for_rank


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
