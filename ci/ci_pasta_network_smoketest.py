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

"""Prototype smoke test for PastaNetwork (needs pasta on the host; not in CI yet).

Two containers with pasta networks on one worker, against the CI image:
  1. Each has its own ports and ``localhost``.
  2. A client with no proxy settings reaches an HTTP server on the worker host
     (this is what proxy-unaware clients, e.g. Verifiers' relay, need).
  3. The worker's loopback services stay out of reach.
  4. Internet: direct, and through the proxy with ``proxy=True`` (reported; a
     site whose egress refuses pasta's connections fails the direct check).
  5. Stopping the containers ends their pasta processes.
"""

import http.server
import socket
import threading

from _common import resolve_image, run_smoketest
from agentbox import AgentBoxManager, ApptainerOptions, Container, Machine
from agentbox.applications.private_network import PastaNetwork

SERVE = (
    "mkdir -p /tmp/www && echo {name} >/tmp/www/name && "
    "exec python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/www"
)
FETCH = """
import sys, time, urllib.error, urllib.request
deadline = time.monotonic() + 30
while True:
    try:
        body = urllib.request.urlopen(sys.argv[1], timeout=10).read().decode()
        print(body.strip().partition("\\\\n")[0])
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
    print(f"Starting PastaNetwork smoketest (image={image})...")
    host = _host_address()
    server = http.server.ThreadingHTTPServer((host, 0), _Hello)
    loopback = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hello)
    for s in (server, loopback):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    worker_url = f"http://{host}:{server.server_address[1]}/"
    loopback_port = loopback.server_address[1]
    with AgentBoxManager.create_local(num_workers=1) as manager:
        with manager.acquire_machine() as machine:
            for proxy in (False, True):
                with PastaNetwork(machine, proxy=proxy) as network:
                    _check(machine, network, image, worker_url, loopback_port, proxy)
    print("All PastaNetwork smoketest checks passed.")


def _check(
    machine: Machine,
    network: PastaNetwork,
    image: str,
    worker_url: str,
    loopback_port: int,
    proxy: bool,
) -> None:
    label = "pasta+proxy" if proxy else "pasta"
    options = network.container_options(
        ApptainerOptions(fakeroot=True, writable_tmpfs=True)
    )
    env = network.container_env()
    with (
        Container(machine, image, options=options, env=env) as a,
        Container(machine, image, options=options, env=env) as b,
    ):
        for name, box in (("a", a), ("b", b)):
            network.attach(box)
            box.spawn(["sh", "-c", SERVE.format(name=name)])
        for name, box in (("a", a), ("b", b)):
            _expect(
                box, "http://127.0.0.1:8000/name", name, f"{label}: own port ({name})"
            )
        direct = {"no_proxy": "*", "NO_PROXY": "*"}  # as a proxy-unaware client
        _expect(
            a, worker_url, "hello from the worker", f"{label}: worker, direct", direct
        )
        for url in (
            f"http://127.0.0.1:{loopback_port}/",
            f"http://10.0.2.2:{loopback_port}/",
        ):
            _expect(
                a,
                url,
                "unreachable:",
                f"{label}: worker loopback refused ({url})",
                direct,
            )
        pypi = "https://pypi.org/simple/pip/"
        print(f"  [INFO] {label}: internet, direct: {_fetch(a, pypi, direct)}")
        if proxy:
            _expect(a, pypi, "<!DOCTYPE html>", f"{label}: internet via the proxy")
        processes = list(network._processes.values())
    for process in processes:  # the containers stopped
        process.wait(timeout=30)
    print(f"  [PASS] {label}: pasta exits with its container")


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
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect(("192.0.2.1", 9))  # picks a route; sends nothing
        return str(sock.getsockname()[0])


def _fetch(box: Container, url: str, env: dict[str, str] | None = None) -> str:
    result = box.run(["python3", "-c", FETCH, url], env=env, timeout=120)
    return str(result.stdout).strip()


def _expect(
    box: Container,
    url: str,
    expected: str,
    label: str,
    env: dict[str, str] | None = None,
) -> None:
    got = _fetch(box, url, env)
    if not got.startswith(expected):
        raise AssertionError(f"{label}: expected {expected!r} from {url}, got {got!r}")
    print(f"  [PASS] {label}")


if __name__ == "__main__":
    run_smoketest("PastaNetwork smoketest", main)
