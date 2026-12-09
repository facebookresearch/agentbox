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

from dataclasses import fields

import pytest

pytest.importorskip("torchtitan")
pytest.importorskip("verifiers.v1")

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
