# Private network

AgentBox containers share their worker's network namespace by default, so
containers on one host share `localhost` and ports. That bites when many
containers run the same software on one host (e.g. copies of one task in RL,
which often bind fixed ports): two copies collide (`EADDRINUSE`), or one
copy's client talks to the other copy's server without noticing.

`PrivateNetwork` gives every container its own network namespace
(`ApptainerOptions(network="none")`), so each has its own ports and
`localhost`. One service per worker host (started with `Machine.spawn`) runs a
small HTTP(S) forward proxy and, for each container, opens a listener on the
container's `127.0.0.1:3128` that forwards to that proxy. Containers get
`HTTP(S)_PROXY` pointing at it, so proxy-aware tools reach the internet and
nothing else leaves the container. It uses only AgentBox's public API.
Status: experimental.

```python
from agentbox import AgentBoxManager
from agentbox.applications.private_network import PrivateNetwork

with AgentBoxManager.create_local(num_workers=1) as manager:
    with manager.acquire_machine() as machine:
        with PrivateNetwork(machine) as network:
            # Defaults to ApptainerOptions(fakeroot=True) with network="none".
            with network.container("docker://python:3.13-slim-bookworm") as box:
                box.run(["python3", "-c", "import urllib.request as u; "
                         "print(u.urlopen('https://pypi.org/simple/').status)"])
```

To give containers you start yourself (e.g. from a container pool's
`ProvisionHooks`) a private network, use `network.container_options()` and
`network.container_env()` when you start them and `network.aattach(container)`
once they run; see the docstrings in [`_network.py`](_network.py). The
worker-host service is [`netshim_service.py`](netshim_service.py).

## Limits

- Only proxy-aware tools (apt, pip, uv, curl, git over https, Python HTTP
  clients) reach the internet; containers have no DNS of their own.
- No egress filtering yet: the proxy forwards to any destination. It has a
  single `allow_destination` hook where a policy can go.
- Linux only. Containers need their own user namespace (`fakeroot=True` or
  `userns=True`), and the worker host needs `python3` 3.12+.
