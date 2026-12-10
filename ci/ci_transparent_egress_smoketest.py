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

"""AgentBox private network smoketest, transparent mode.

Starts a fakeroot and a userns container with transparent private networks on
one worker, against the CI-built SIF, and checks in each that a client that
ignores the proxy variables:
  1. reaches the internet and an HTTP server on the worker host by name or
     address, through the redirect;
  2. still reaches the container's own ``127.0.0.1:8000`` directly;
  3. has other UDP refused at once instead of sent nowhere.
"""

import http.server
import threading

from _common import resolve_image, run_smoketest
from agentbox import AgentBoxManager, ApptainerOptions, Container, Machine
from agentbox.applications.private_network import PrivateNetwork
from ci_private_network_smoketest import _check, _Hello, _host_address, _url_host

SERVE = (
    "mkdir -p /tmp/www && echo own >/tmp/www/name && "
    "exec python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/www"
)
# Send a UDP datagram to a TEST-NET address; print what happens.
UDP = """
import socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(5)
sock.connect(("192.0.2.1", 9))
try:
    sock.send(b"x")  # refused in the output path: EPERM
    sock.recv(10)
    print("answered")
except PermissionError:
    print("refused")
except TimeoutError:
    print("sent nowhere")
"""
# The container gets no proxy variables (no container_env()); clear any the
# worker passes through, so the client can only get out through the redirect.
NO_PROXY_ENV = {
    "HTTP_PROXY": "",
    "HTTPS_PROXY": "",
    "http_proxy": "",
    "https_proxy": "",
}


def main(local: bool = False) -> None:
    image = resolve_image(local=local)
    print(f"Starting AgentBox transparent egress smoketest (image={image})...")

    host = _host_address()
    if ":" in host:
        raise RuntimeError(f"transparent mode redirects IPv4 only, not {host}")
    server = http.server.ThreadingHTTPServer((host, 0), _Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    worker_url = f"http://{_url_host(host)}:{server.server_address[1]}/"

    with AgentBoxManager.create_local(num_workers=1) as manager:
        with (
            manager.acquire_machine() as machine,
            PrivateNetwork(machine, transparent=True) as network,
        ):
            try:
                for options in (
                    ApptainerOptions(fakeroot=True, writable_tmpfs=True),
                    ApptainerOptions(userns=True, writable_tmpfs=True),
                ):
                    _check_container(machine, network, image, worker_url, options)
            except Exception:
                tail = machine.run(["tail", "-n", "50", network.log_path]).stdout
                print(f"Service log:\n{tail}")
                raise
    server.shutdown()
    print("All AgentBox transparent egress smoketest checks passed.")


def _check_container(
    machine: Machine,
    network: PrivateNetwork,
    image: str,
    worker_url: str,
    options: ApptainerOptions,
) -> None:
    mode = "fakeroot" if options.fakeroot else "userns"
    options = network.container_options(options)
    with Container(machine, image, options=options) as box:
        network.attach(box)
        print(f"Container started ({mode}).")
        box.spawn(["sh", "-c", SERVE])
        _check(box, "http://127.0.0.1:8000/name", "own", f"own port ({mode})")
        pypi = "https://pypi.org/simple/pip/"  # retried: a remote site may blip
        _check(
            box, pypi, "<!DOCTYPE html>", f"internet by name ({mode})",
            env=NO_PROXY_ENV, attempts=3,
        )  # fmt: skip
        _check(
            box, worker_url, "hello from the worker", f"worker by address ({mode})",
            env=NO_PROXY_ENV,
        )  # fmt: skip
        result = box.run(["python3", "-c", UDP], timeout=60)
        if result.stdout.strip() != "refused":
            raise AssertionError(
                f"other UDP ({mode}): {result.stdout!r} (stderr={result.stderr!r})"
            )
        print(f"  [PASS] other UDP refused ({mode})")


if __name__ == "__main__":
    run_smoketest("AgentBox transparent egress smoketest", main)
