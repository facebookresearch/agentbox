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


"""Tests for the TitanRL rollout worker (need torchtitan)."""

from __future__ import annotations

import time
from dataclasses import fields
from types import SimpleNamespace

import pytest

pytest.importorskip("torchtitan")
pytest.importorskip("verifiers.v1")

from rl.titan_rl import worker as worker_module  # noqa: E402
from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker  # noqa: E402


def test_worker_config_adds_service_fields() -> None:
    names = {f.name for f in fields(AgentBoxVerifiersRolloutWorker.Config)}
    assert {
        "interception_base_port",
        "interception_host",
        "service_url",
        "service_token",
        "service_file",
        "service_wait",
    } <= names


class FakeClient:
    def __init__(self, hosts_after: int | None) -> None:
        self.calls, self.hosts_after = 0, hosts_after

    async def astatus(self) -> SimpleNamespace:
        self.calls += 1
        joined = self.hosts_after is not None and self.calls > self.hosts_after
        return SimpleNamespace(hosts={"h0": object()} if joined else {})


async def test_setup_waits_for_a_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module, "_HOST_POLL_INTERVAL", 0.0)
    client = FakeClient(hosts_after=2)  # 2 polls before a worker joins
    status = await worker_module._await_hosts(client, time.monotonic() + 60)
    assert status.hosts and client.calls == 3


async def test_setup_fails_without_hosts() -> None:
    with pytest.raises(RuntimeError, match="no hosts"):
        await worker_module._await_hosts(FakeClient(None), time.monotonic() - 1)
