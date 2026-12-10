# Private network

AgentBox containers share their worker's network namespace by default, so
containers on one host share `localhost` and ports. That bites when many
containers run the same software on one host (e.g. copies of one task in RL,
which often bind fixed ports): two copies collide (`EADDRINUSE`), or one
copy's client talks to the other copy's server without noticing.

`PrivateNetwork` gives every container its own network namespace
(`ApptainerOptions(network="none")`), so each has its own ports and
`localhost`. One service per worker host runs a small HTTP(S) forward proxy
and serves it on each container's `127.0.0.1:3128` from outside the
container, by handing the service a listening socket created inside the
container's network namespace; the docstring of
[`netshim_service.py`](netshim_service.py) explains the trick. Containers get `HTTP(S)_PROXY` pointing at it; no other
traffic leaves them. Only `PrivateNetwork` is public. Status: experimental.

```python
from agentbox import AgentBoxManager, Container
from agentbox.applications.private_network import PrivateNetwork

with AgentBoxManager.create_local(num_workers=1) as manager:
    with manager.acquire_machine() as machine, PrivateNetwork(machine) as network:
        with Container(
            machine,
            "docker://python:3.13-slim-bookworm",
            options=network.container_options(),  # fakeroot=True, network="none"
            env=network.container_env(),
        ) as box:
            network.attach(box)  # until network.detach(box) or the container stops
            url = "https://pypi.org/simple/"
            code = f"import urllib.request as u; print(u.urlopen({url!r}).status)"
            print(box.run(["python3", "-c", code], check=True).stdout.strip())  # 200
```

If the worker reaches the internet only through a proxy, pass it as
`PrivateNetwork(machine, upstream="proxy.example:3128")` (plain HTTP, no
credentials): the service doesn't read the worker's proxy variables.

## Prototype: `PastaNetwork`

`PastaNetwork(machine)` has the same wiring, but connects each container with a
[pasta](https://passt.top) process on the worker (rootless Podman's default
network) instead of a proxy: containers get an interface, routes and DNS, so
any client and protocol works, including ones that ignore `HTTP(S)_PROXY`. It
needs pasta on the workers, and gives up the proxy's egress rules: containers
reach whatever the worker reaches, except the worker's loopback (no port
forwarding, no gateway mapping). `proxy=True` adds this page's proxy for
proxy-aware tools, for sites whose egress refuses pasta's connections. See the
docstring of [`_pasta.py`](_pasta.py).

## Limits

- Only clients that honor `HTTP(S)_PROXY` reach the internet (apt, pip, uv,
  curl, git over https, requests, httpx), not processes that clear or ignore
  the environment (`sudo`, `env -i`, aiohttp without `trust_env`, Node's
  `fetch`). No DNS, ssh, `git@...`, databases or UDP.
- Not a security boundary: the proxy refuses only loopback, unspecified and
  cloud metadata (e.g. 169.254.169.254) destinations, so containers reach
  anything else the worker can, cluster network included. The rules
  (`allow_destination` in `netshim_service.py`) aren't configurable; with
  `upstream=`, the upstream proxy's apply instead.
- No inbound connections: only processes in a container (`box.run`,
  `box.spawn`) reach its servers. Port 3128 (`port=`) is taken in each.
- One service serves all of a worker's containers, with no per-container
  connection or bandwidth limit: one busy container can use up the service's
  open files for all. If it dies, they lose the network (nothing restarts
  it). Its log is at `network.log_path` on the worker.
- Linux only. Containers need their own user namespace (`fakeroot=True` or
  `userns=True`), and the worker host needs Python 3.12+ (`python=`).
