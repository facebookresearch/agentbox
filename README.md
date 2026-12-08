# AgentBox

> [!WARNING]
> AgentBox is under construction. APIs and documentation may
> change without notice.

AgentBox is a distributed container orchestrator for AI agents. It is built for
researchers studying multi-agent systems on (GPU-enabled) high-performance computing (HPC)
clusters without requiring `root` access (while still allowing an emulated `fakeroot` mode).
It was originally built at Meta FAIR to [study research agents](https://arxiv.org/abs/2603.26499) and has since
been refactored and improved. AgentBox uses
[Apptainer](https://apptainer.org/) to isolate agents from each other and from accessing privileged test sets. AgentBox leans on
[Monarch](https://github.com/meta-pytorch/monarch) to coordinate agent containers.

> **Supported platforms:** Linux (local and [Slurm](https://slurm.schedmd.com/overview.html)). macOS works for local
> workers; containers on macOS run through a
> [Lima-backed Apptainer](docs/installation.md#macos). Windows is not
> supported.

## Quick start

Requires Python 3.12+. Containers additionally need `apptainer` on the worker.

### Installation
**Install from [pypi](https://pypi.org/project/fair-agentbox/):**
```bash
pip install fair-agentbox
```

**Install from source (this repo):**
```bash
pip install -e .
```

### API
**Local:**
To get started, you can run the following locally to do a "hello world" example from *within* a `container`.
Note that `machines` are the abstractions to the host, and you can also run commands on them (e.g., `uname`).
Thus, the API of AgentBox lets you run commands either with or without containers, and we typically use the host
to "bootstrap" the containers (e.g., efficiently create setup files used by many containers on one host).
In agentic systems, one can use these APIs to set up an environment for an agent, launch the agent in the environment, and then
grade the agent or otherwise extract the results from the container (using the `upload` and `download` commands described in [Core concepts](docs/concepts.md)).

```python
from agentbox import AgentBoxManager, Container

with AgentBoxManager.create_local(num_workers=1) as manager:
    with manager.acquire_machine() as machine:
        print(machine.run("uname -a").stdout)  # on the worker host

        with Container(machine, image="docker://python:3.12-slim") as box:
            result = box.run(["python3", "-c", "print('hello from a container')"])
            print(result.stdout)
```

**Slurm:**
To run on Slurm instead, replace the manager and use the same machine/container API except in a distributed context.
In this context, the `machines` are Slurm allocations, which may themselves be using containerization technology
under the hood to isolate resources (e.g., using only a fraction of a node's CPUs/memory/GPUs).
AgentBox then provides the ability to nest application-level containers on top of these allocations using a uniform API.

```python
from agentbox import AgentBoxManager, SlurmAllocation

manager = AgentBoxManager.create_slurm(
    allocation=SlurmAllocation(partition="cpu", cpus_per_task=8),
    num_workers=16,
)
manager.wait_for_workers(min_available=16)
```

## Documentation

- [Installation](docs/installation.md)
- [Core concepts](docs/concepts.md)
- [Containers](docs/containers.md)
- [Applications](src/agentbox/applications/README.md) built on AgentBox, e.g. the
  [container pool](src/agentbox/applications/container_pool/README.md)
- [API map](docs/api.md)
- [Examples](docs/examples.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and our
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

AgentBox is Apache 2.0 licensed, as found in the [LICENSE](LICENSE) file.

## Citation
If you use this library in your work, please cite the following paper:

```
@article{hambardzumyan2026aira_2,
  title={AIRA\_2: Overcoming Bottlenecks in AI Research Agents},
  author={Hambardzumyan, Karen and Baldwin, Nicolas and Toledo, Edan and Hazra, Rishi and Kuchnik, Michael and Omari, Bassel Al and Foster, Thomas Simon and Protopopov, Anton and Gagnon-Audet, Jean-Christophe and Mediratta, Ishita and others},
  journal={arXiv preprint arXiv:2603.26499},
  year={2026}
}
```
