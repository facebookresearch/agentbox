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
import json
import logging
import os
import re
import shlex
import uuid
from pathlib import Path

from agentbox import ApptainerOptions, Container, Machine
from agentbox.applications.container_pool._service import ContainerPlan, ProvisionHooks
from agentbox.applications.container_pool._types import ContainerSpec
from agentbox.applications.package_cache import PackageCache
from agentbox.applications.private_network import PrivateNetwork

logger = logging.getLogger(__name__)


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
      host);
    * optionally, pip and uv pointed at a package cache on the host
      (``package_cache``: :class:`~agentbox.applications.package_cache.PackageCache`,
      one per host), so the host downloads each package once.

    Subclass it to change one piece, or subclass :class:`ProvisionHooks` for
    hooks of your own.

    Args:
        sif_dir: Root of the prebuilt SIFs; ``None`` pulls ``docker://<image>``
            on the host.
        require_sif: Fail instead of pulling when an image's SIF is missing.
        overlay_root: Node-local directory for per-container writable overlays.
        private_network: Give each container its own network namespace.
        fakeroot: Run containers with ``--fakeroot``.
        package_cache: Run a package cache on each host and point pip and uv
            in its containers at it (the client's environment can override
            those variables); needs ``agentbox[package-cache]`` on the hosts.
    """

    def __init__(
        self,
        *,
        sif_dir: str | None = None,
        require_sif: bool = True,
        overlay_root: str = "/tmp/agentbox-overlays",
        private_network: bool = True,
        fakeroot: bool = True,
        package_cache: bool = False,
    ) -> None:
        if require_sif and not sif_dir:
            raise ValueError("require_sif needs sif_dir")
        self.sif_dir = sif_dir
        self.require_sif = require_sif
        self.overlay_root = overlay_root
        self.private_network = private_network
        self.fakeroot = fakeroot
        self.package_cache = package_cache
        self._cache: PackageCache | None = None
        self._arch = ""
        self._overlays = ""
        self._network: PrivateNetwork | None = None

    @staticmethod
    def sif_path(sif_dir: str | os.PathLike[str], arch: str, image: str) -> Path:
        """Where the SIF of *image* for *arch* (``uname -m``) is looked up.

        ``<sif_dir>/<arch>/<image key>.sif``: the image key is the Docker
        reference without ``docker://`` and with every character outside
        ``A-Za-z0-9._-`` replaced by ``_`` (``alexgshaw/fix-git:20251031`` ->
        ``alexgshaw_fix-git_20251031``).
        """
        key = re.sub(r"[^A-Za-z0-9._-]", "_", image.removeprefix("docker://"))
        return Path(sif_dir) / arch / f"{key}.sif"

    async def setup_host(self, machine: Machine) -> None:
        self._arch = (await machine.arun(["uname", "-m"], check=True)).stdout.strip()
        if self.private_network:
            network = PrivateNetwork(machine)
            await network.__aenter__()
            self._network = network
        # One overlay directory per service and host, removed in teardown_host.
        self._overlays = os.path.join(self.overlay_root, uuid.uuid4().hex[:12])
        try:
            await machine.arun(["mkdir", "-p", self._overlays], check=True)
            if self.package_cache:
                cache = PackageCache(machine)
                await cache.__aenter__()
                self._cache = cache
        except BaseException:
            # The pool doesn't tear down a host whose setup failed.
            await _remove_tree(machine, self._overlays)
            if self._network is not None:
                await self._network.__aexit__(None, None, None)
                self._network = None
            raise

    async def prepare(self, machine: Machine, spec: ContainerSpec) -> ContainerPlan:
        image, workdir = await asyncio.to_thread(self._resolve, spec.image)
        overlay = os.path.join(self._overlays, uuid.uuid4().hex[:12])
        options = ApptainerOptions(fakeroot=self.fakeroot, overlay=[overlay])
        env = dict(spec.env)
        if self._cache is not None:
            env = self._cache.container_env(env)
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

    def _resolve(self, image: str) -> tuple[str, str | None]:
        """Return the image to start and the workdir recorded for it, if any."""
        if self.sif_dir:
            sif = self.sif_path(self.sif_dir, self._arch, image)
            if sif.exists():
                sidecar = sif.with_suffix(".json")
                recorded = json.loads(sidecar.read_text()) if sidecar.exists() else {}
                return str(sif), recorded.get("workdir")
            if self.require_sif:
                raise FileNotFoundError(f"no prebuilt SIF for {image}: {sif}")
            logger.warning("no prebuilt SIF at %s; pulling docker://", sif)
        return f"docker://{image.removeprefix('docker://')}", None

    async def started(
        self, machine: Machine, container: Container, plan: ContainerPlan
    ) -> None:
        plan.state["container"] = container
        if self._network is not None:
            await self._network.aattach(container)

    async def cleanup(self, machine: Machine, plan: ContainerPlan) -> None:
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
        cache, self._cache = self._cache, None
        if cache is not None:
            await cache.__aexit__(None, None, None)
        network, self._network = self._network, None
        if network is not None:
            await network.__aexit__(None, None, None)
        if self._overlays:
            await _remove_tree(machine, self._overlays)


async def _remove_tree(machine: Machine, path: str) -> None:
    """Delete a directory on the host, including files of the container's subuids.

    Files a container created as non-root users belong to the host user's
    subuid range, which plain ``rm`` can't remove; retry inside a user namespace
    that maps that range.
    """
    quoted = shlex.quote(path)
    script = (
        f"rm -rf {quoted} 2>/dev/null || "
        f"unshare --map-root-user --map-auto rm -rf {quoted} 2>/dev/null || true"
    )
    try:
        await machine.arun(["sh", "-c", script])
    except Exception:
        logger.warning("removing %s failed", path, exc_info=True)
