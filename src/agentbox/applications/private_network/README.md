# Private network

AgentBox containers share their worker's network namespace by default, so
containers on one host share `localhost` and ports. That causes problems when
many containers run the same software on one host (e.g. copies of one task in
RL, which often bind fixed ports): two copies collide (`EADDRINUSE`), or one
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
            options=network.container_options(),  # userns=True, network="none"
            env=network.container_env(),
        ) as container:
            network.attach(container)  # until network.detach(container) or it stops
            url = "https://pypi.org/simple/"
            code = f"import urllib.request as u; print(u.urlopen({url!r}).status)"
            print(container.run(["python3", "-c", code], check=True).stdout.strip())  # 200
```

`container_options(options)` returns your options with `network="none"`
added (default `ApptainerOptions(userns=True)`), keeping everything else, such
as GPUs or overlays. It raises if they set another network, or don't give the
container its own user namespace (see Limits).

If the worker reaches the internet only through a proxy, pass it as
`PrivateNetwork(machine, upstream="proxy.example:3128")` (plain HTTP, no
credentials): the service doesn't read the worker's proxy variables.

## Limits

- Only clients that honor `HTTP(S)_PROXY` reach the internet: apt, pip, uv,
  curl, git over https, requests and httpx do; processes that clear or ignore
  the environment (`sudo`, `env -i`, aiohttp without `trust_env`, Node's
  `fetch`) don't. DNS, ssh, `git@...`, databases and UDP don't work.
- The proxy is not a security boundary. It refuses only loopback, unspecified
  and cloud metadata destinations (e.g. 169.254.169.254), so a container
  reaches anything else the worker can, including the cluster network. You
  can't configure these rules (`allow_destination` in `netshim_service.py`);
  with `upstream=`, the upstream proxy applies its own.
- Nothing outside a container can connect to its servers; only processes in
  the container (`Container.run`, `Container.spawn`) reach them. The proxy
  takes port 3128 (`port=`) in each container.
- One service serves all of a worker's containers, with no per-container limit
  on connections or bandwidth, so one busy container can use up the service's
  open files for all of them. If the service dies, they all lose the network,
  and nothing restarts it. Its log is at `network.log_path` on the worker.
- Linux only, and the worker host needs Python 3.12+ (`python=`). Containers
  need their own user namespace (`userns=True`, the default, or
  `fakeroot=True`): the service joins each container's network namespace
  without root, which Linux allows only if that namespace belongs to a user
  namespace of the worker's user. Without one, `container_options()` raises
  instead of falling back to the shared network, which would bring back the
  port collisions.
