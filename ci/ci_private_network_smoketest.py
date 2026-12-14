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

"""AgentBox private network CI smoketest.

Starts two containers with private networks on one worker, against the
CI-built SIF, one with ``fakeroot=True`` and one with ``userns=True`` (the
default), and checks that:
  1. Each has its own ports and ``localhost``: both serve on ``127.0.0.1:8000``,
     and each reaches only its own server.
  2. A proxied client in a container reaches the internet and an HTTP server
     on the worker host; a direct one can't reach that server.
  3. The service lets go of the containers when they stop.
"""

import http.server
import socket
import threading
import time

from _common import resolve_image, run_smoketest
from agentbox import AgentBoxManager, ApptainerOptions, Container, Machine
from agentbox.applications.private_network import PrivateNetwork

# Serve this container's name on 127.0.0.1:8000.
SERVE = (
    "mkdir -p /tmp/www && echo {name} >/tmp/www/name && "
    "exec python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/www"
)
# Print the first line a URL returns, the HTTP error or "unreachable: <error>";
# retry for a while if the connection is refused (a server still starting).
FETCH = """
import sys, time, urllib.error, urllib.request
deadline = time.monotonic() + 30
while True:
    try:
        body = urllib.request.urlopen(sys.argv[1], timeout=10).read().decode()
        print(body.strip().partition("\\n")[0])
    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code}")
    except OSError as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, ConnectionRefusedError) and time.monotonic() < deadline:
            time.sleep(0.2)
            continue
        print(f"unreachable: {reason}")
    break
"""


def main(local: bool = False) -> None:
    image = resolve_image(local=local)
    print(f"Starting AgentBox private network smoketest (image={image})...")

    host = _host_address()
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    server_class = type(
        "Server", (http.server.ThreadingHTTPServer,), {"address_family": family}
    )
    server = server_class((host, 0), _Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    worker_url = f"http://{_url_host(host)}:{server.server_address[1]}/"

    with AgentBoxManager.create_local(num_workers=1) as manager:
        with manager.acquire_machine() as machine, PrivateNetwork(machine) as network:
            try:
                _check_containers(machine, network, image, worker_url)
            except Exception:
                tail = machine.run(["tail", "-n", "50", network.log_path]).stdout
                print(f"Service log:\n{tail}")
                raise
    server.shutdown()
    print("All AgentBox private network smoketest checks passed.")


def _check_containers(
    machine: Machine, network: PrivateNetwork, image: str, worker_url: str
) -> None:
    fakeroot = network.container_options(
        ApptainerOptions(fakeroot=True, writable_tmpfs=True)
    )
    userns = network.container_options(
        ApptainerOptions(userns=True, writable_tmpfs=True)
    )
    env = network.container_env()
    with (
        Container(machine, image, options=fakeroot, env=env) as a,
        Container(machine, image, options=userns, env=env) as b,
    ):
        print("Containers started.")
        for name, container in (("a", a), ("b", b)):
            network.attach(container)
            container.spawn(["sh", "-c", SERVE.format(name=name)])
        for name, container in (("a", a), ("b", b)):
            _check(container, "http://127.0.0.1:8000/name", name, f"own port ({name})")
        pypi = "https://pypi.org/simple/pip/"  # retried: a remote site may fail transiently
        _check(a, pypi, "<!DOCTYPE html>", "internet", attempts=3)
        _check(a, worker_url, "hello from the worker", "proxied egress")
        direct = {"no_proxy": "*", "NO_PROXY": "*"}
        _check(a, worker_url, "unreachable:", "no direct egress", env=direct)
    deadline = time.monotonic() + 30  # the service notices the exits on its own
    while network.stats()["containers"] and time.monotonic() < deadline:
        time.sleep(0.5)
    if network.stats()["containers"]:
        raise AssertionError(f"stopped containers still attached: {network.stats()}")
    print("  [PASS] detached on stop")


class _Hello(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b"hello from the worker\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def _host_address() -> str:
    """This host's address on its default route (the proxy refuses loopback)."""
    for family, probe in (
        (socket.AF_INET, "192.0.2.1"),
        (socket.AF_INET6, "2001:db8::1"),
    ):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.connect((probe, 9))  # picks a route; sends nothing
                return str(sock.getsockname()[0])
        except OSError:
            continue
    raise RuntimeError("no non-loopback address for this host")


def _url_host(address: str) -> str:
    return f"[{address}]" if ":" in address else address


def _check(
    container: Container,
    url: str,
    expected: str,
    label: str,
    env: dict[str, str] | None = None,
    attempts: int = 1,
) -> None:
    for attempt in range(attempts):
        result = container.run(["python3", "-c", FETCH, url], env=env, timeout=120)
        if result.stdout.strip().startswith(expected):
            print(f"  [PASS] {label}")
            return
        time.sleep(5 * (attempt < attempts - 1))
    raise AssertionError(
        f"{label}: expected {expected!r} from {url}, got {result.stdout!r} "
        f"(stderr={result.stderr!r})"
    )


if __name__ == "__main__":
    run_smoketest("AgentBox private network smoketest", main)
