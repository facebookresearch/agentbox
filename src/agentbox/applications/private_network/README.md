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

## Transparent mode

`PrivateNetwork(machine, transparent=True)` also gives a way out to clients
that ignore the proxy variables: any TCP client, including static binaries,
ssh, `git@...` and database clients, plus DNS. On `attach`, the same helper
gives the container a default route over its loopback and nftables rules that
redirect its outgoing TCP and its DNS queries to two more sockets the service
serves from outside (the module docstring of
[`netshim_service.py`](netshim_service.py) has the details). Nothing runs in
the container and its `resolv.conf` stays as it is.

The service answers DNS queries with addresses from `198.18.0.0/15` that stand
for the names, so it knows the name behind each connection and reaches it as
the proxy does: through the same egress rules, or through `upstream=` with a
`CONNECT` for the name. Proxy-aware clients keep using the proxy.

- Attach before running anything that needs the network: until then, the
  container has only its loopback.
- IPv4 TCP and DNS only. DNS answers carry IPv4 addresses only; other UDP
  (e.g. QUIC, which clients retry over TCP) and IPv6 destinations fail at once
  (`EPERM`, unreachable). Connections to an IP address are reached by address.
- Ports 3129 and 3053 are taken in each container, and port 53 on its loopback
  is redirected too, so a DNS server of its own there isn't reached.
- Without `upstream=`, names that don't resolve on the worker get `NXDOMAIN`;
  with it, every name gets an address and unknown ones fail when connecting.
- Needs `ip` and `nft` on the worker host and nftables NAT in the kernel.
  Root in the container can remove the rules, which only cuts it off.

## Limits

- Without transparent mode, only clients that honor `HTTP(S)_PROXY` reach the
  internet (apt, pip, uv, curl, git over https, requests, httpx), not processes
  that clear or ignore the environment (`sudo`, `env -i`, aiohttp without
  `trust_env`, Node's `fetch`). No DNS, ssh, `git@...`, databases or UDP.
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
