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


"""Ready-made provision hooks for agent containers: :class:`StockContainerHooks`."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shlex
import uuid
from pathlib import Path
from typing import Any

from agentbox import ApptainerOptions, Container, Machine
from agentbox.applications.container_pool._service import ContainerPlan, ProvisionHooks
from agentbox.applications.container_pool._types import ContainerSpec
from agentbox.applications.private_network import PrivateNetwork

logger = logging.getLogger(__name__)

# Memory (GiB) for containers that declare none (what TerminalBench tasks declare).
DEFAULT_MEMORY_GB = 2.0


class StockContainerHooks(ProvisionHooks):
    """A ready-made :class:`ProvisionHooks` for agent containers.

    Pass it to a pool (``--provision-hooks
    agentbox.applications.container_pool:StockContainerHooks``, or
    ``provision_hooks=StockContainerHooks(...)``) and each container gets:

    * the prebuilt SIF of its image (a Docker reference) for the host's
      architecture, at :meth:`sif_path`, and the working directory recorded
      next to it (``<image key>.json``: ``{"workdir": ...}``), unless the
      client gives one;
    * a writable overlay directory on node-local disk, removed when the
      container stops;
    * a private network whose only way out is a forward proxy on the host
      (:class:`~agentbox.applications.private_network.PrivateNetwork`, one per
      host).
    * with ``limits=True``, caps at its declared CPUs and at ``memory_factor``
      x its declared memory + ``memory_headroom_gb``, swap off
      (:attr:`ApptainerOptions.cpus`, ``memory``, ``memory_swap``). The worker
      must be able to enforce them: Apptainer's native limits, or a cgroup v2
      subtree delegated to it (on Slurm, some sites need a setting for that:
      the pool's ``--extra-srun-env``). The cap protects the host's other
      containers rather than enforcing the task's budget: an agent's harness and
      its installs run in the container too, and spike by several GiB.

    Subclass it to change one piece, or subclass :class:`ProvisionHooks` for
    hooks of your own.

    Args:
        sif_dir: Root of the prebuilt SIFs, a shared directory (e.g. on NFS)
            at the same path on the pool's service, which looks SIFs up, and
            on every host, which starts them; ``<sif_dir>/<arch>`` must exist
            for each host's architecture, and a missing SIF fails the start.
            ``None``: pull ``docker://<image>`` on the host instead.
        overlay_root: Node-local directory for per-container writable overlays;
            ``None``: a private directory under ``/tmp`` on each host
            (``mktemp -d``), so services of other users can share the host.
        private_network: Give each container its own network namespace.
        fakeroot: Run containers with ``--fakeroot``; without it, the private
            network runs them with ``--userns``.
        limits: Cap each container's CPUs and memory (see above).
        memory_factor: Memory cap as a multiple of the declared memory
            (:data:`DEFAULT_MEMORY_GB` when the container declares none).
        memory_headroom_gb: Memory (GiB) added to the cap, for what runs next
            to the task (the agent's harness, installs).
    """

    def __init__(
        self,
        *,
        sif_dir: str | None = None,
        overlay_root: str | None = None,
        private_network: bool = True,
        fakeroot: bool = True,
        limits: bool = False,
        memory_factor: float = 1.5,
        memory_headroom_gb: float = 4.0,
    ) -> None:
        if memory_factor <= 0 or memory_headroom_gb < 0:
            raise ValueError("memory_factor must be > 0 and memory_headroom_gb >= 0")
        self.limits = limits
        self.memory_factor = memory_factor
        self.memory_headroom_gb = memory_headroom_gb
        self.sif_dir = sif_dir
        self.overlay_root = overlay_root
        self.private_network = private_network
        self.fakeroot = fakeroot
        self._arch = ""
        self._overlays = ""
        self._network: PrivateNetwork | None = None

    @staticmethod
    def sif_path(sif_dir: str | os.PathLike[str], arch: str, image: str) -> Path:
        """Where the SIF of *image* for *arch* (``uname -m``) is looked up.

        ``<sif_dir>/<arch>/<image key>.sif``: the image key is the Docker
        reference without ``docker://``, with every character outside
        ``A-Za-z0-9._-`` replaced by ``_``, then ``-`` and the first 8 hex
        digits of the reference's SHA-256, so references that read the same
        (``team/tool:v1``, ``team_tool:v1``) get different files
        (``alexgshaw/fix-git:20251031`` -> ``alexgshaw_fix-git_20251031-15072d7d``).
        """
        reference = image.removeprefix("docker://")
        readable = re.sub(r"[^A-Za-z0-9._-]", "_", reference)
        digest = hashlib.sha256(reference.encode()).hexdigest()[:8]
        return Path(sif_dir) / arch / f"{readable}-{digest}.sif"

    async def setup_host(self, machine: Machine) -> None:
        """Check that the service and the host see ``sif_dir``, start the
        host's private network, and make its overlay directory."""
        self._arch = (await machine.arun(["uname", "-m"], check=True)).stdout.strip()
        if self.sif_dir:
            # The service looks SIFs up and the host starts them: both must see
            # <sif_dir>/<arch>. A host that can't would fail every start there.
            sifs = os.path.join(self.sif_dir, self._arch)
            if not await asyncio.to_thread(os.path.isdir, sifs):
                raise FileNotFoundError(f"the pool's service can't see {sifs}")
            if (await machine.arun(["test", "-d", sifs])).returncode != 0:
                raise FileNotFoundError(
                    f"this host can't see {sifs}: sif_dir must be shared with "
                    "the pool's service at the same path"
                )
        if self.private_network:
            network = PrivateNetwork(machine)
            await network.__aenter__()
            self._network = network
        # One overlay directory per service and host, removed in teardown_host.
        try:
            if self.overlay_root is None:
                template = "/tmp/agentbox-overlays.XXXXXXXX"
                made = await machine.arun(["mktemp", "-d", template], check=True)
                self._overlays = made.stdout.strip()
            else:
                self._overlays = os.path.join(self.overlay_root, uuid.uuid4().hex[:12])
                await machine.arun(["mkdir", "-p", self._overlays], check=True)
        except BaseException:
            # The pool doesn't tear down a host whose setup failed.
            if self._network is not None:
                await self._network.__aexit__(None, None, None)
                self._network = None
            raise

    async def prepare(self, machine: Machine, spec: ContainerSpec) -> ContainerPlan:
        """Plan *spec*'s container: its SIF and recorded workdir (or
        ``docker://<image>``), an overlay directory, the private network's
        options and proxy environment, and caps with ``limits=True``."""
        image, workdir = await asyncio.to_thread(self._resolve, spec.image)
        overlay = os.path.join(self._overlays, uuid.uuid4().hex[:12])
        options = ApptainerOptions(
            fakeroot=self.fakeroot,
            # The private network needs a user namespace: fakeroot's, or --userns.
            userns=self._network is not None and not self.fakeroot,
            overlay=[overlay],
            **self._limits(spec),
        )
        env = dict(spec.env)
        if self._network is not None:
            options = self._network.container_options(options)
            env = self._network.container_env(env)
        # Last, so a failure above leaves nothing behind (cleanup only runs
        # after a successful prepare).
        await machine.arun(["mkdir", "-p", overlay], check=True)
        return ContainerPlan(
            image=image,
            options=options,
            env=env,
            workdir=spec.workdir or workdir or "/",
            info={"image_path": image},
            state={"overlay": overlay},
        )

    def _limits(self, spec: ContainerSpec) -> dict[str, Any]:
        """``ApptainerOptions`` caps for *spec*: its CPUs, and memory (swap off)."""
        if not self.limits:
            return {}
        declared = spec.memory_gb or DEFAULT_MEMORY_GB
        gb = declared * self.memory_factor + self.memory_headroom_gb
        memory = f"{math.ceil(gb * 1024)}M"  # Apptainer's M is MiB
        return {"cpus": spec.cpus, "memory": memory, "memory_swap": memory}

    def _resolve(self, image: str) -> tuple[str, str | None]:
        """Return the image to start and the workdir recorded for it, if any."""
        if self.sif_dir:
            sif = self.sif_path(self.sif_dir, self._arch, image)
            if not sif.exists():
                raise FileNotFoundError(f"no prebuilt SIF for {image}: {sif}")
            sidecar = sif.with_suffix(".json")
            recorded = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            return str(sif), recorded.get("workdir")
        return f"docker://{image.removeprefix('docker://')}", None

    async def started(
        self, machine: Machine, container: Container, plan: ContainerPlan
    ) -> None:
        """Attach the container to the host's private network."""
        plan.state["container"] = container
        if self._network is not None:
            await self._network.aattach(container)

    async def cleanup(self, machine: Machine, plan: ContainerPlan) -> None:
        """Detach the container from the private network and remove its overlay."""
        container = plan.state.get("container")
        if self._network is not None and container is not None:
            try:
                await self._network.adetach(container)
            except Exception:
                logger.warning("detaching the private network failed", exc_info=True)
        overlay = plan.state.get("overlay")
        if overlay:
            await _remove_tree(machine, overlay)

    async def teardown_host(self, machine: Machine) -> None:
        """Stop the host's private network and remove its overlay directory."""
        network, self._network = self._network, None
        if network is not None:
            await network.__aexit__(None, None, None)
        if self._overlays:
            await _remove_tree(machine, self._overlays)


async def _remove_tree(machine: Machine, path: str) -> None:
    """Delete a directory on the host, including files of the container's subuids;
    log a failure (what is left fills the host's disk).

    Files a container created as non-root users belong to the host user's
    subuid range, which plain ``rm`` can't remove; retry inside a user namespace
    that maps that range.
    """
    quoted = shlex.quote(path)
    script = (
        f"rm -rf {quoted} 2>/dev/null || "
        f"unshare --map-root-user --map-auto rm -rf {quoted}"
    )
    try:
        result = await machine.arun(["sh", "-c", script])
    except Exception:
        logger.warning("removing %s failed", path, exc_info=True)
        return
    if result.returncode != 0:
        logger.warning("removing %s failed: %s", path, result.stderr.strip()[-500:])
