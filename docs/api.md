# API map

This page maps concepts to their implementations. The public API is exported
from [`src/agentbox/__init__.py`](../src/agentbox/__init__.py); source
docstrings and [tests](../tests) are the reference for signatures, defaults,
exceptions, and edge cases.

| Area | Purpose | Source | Tests and examples |
| --- | --- | --- | --- |
| Manager | Create pools, acquire machines, scale, shut down | [`actors/manager.py`](../src/agentbox/actors/manager.py) | [`test_manager_*`](../tests) |
| Execution API | `run`, `arun`, `spawn`, `upload`, `download` shared by `Machine` and `Container` | [`actors/target.py`](../src/agentbox/actors/target.py) | [`test_machine.py`](../tests/test_machine.py), [`machine_demo.py`](../examples/machine_demo.py) |
| Machine | Leased worker host | [`actors/machine.py`](../src/agentbox/actors/machine.py) | [`test_machine.py`](../tests/test_machine.py) |
| Container | Apptainer lifecycle, isolation options, bind mounts | [`actors/container.py`](../src/agentbox/actors/container.py) | [`test_external_container.py`](../tests/test_external_container.py), [`container_demo.py`](../examples/container_demo.py) |
| Container pool | Lease containers to any process over a REST API (`ContainerPoolClient`, `ContainerRef`), with ready-made hooks for agent containers (`StockContainerHooks`) | [`applications/container_pool`](../src/agentbox/applications/container_pool) | [`test_container_pool.py`](../tests/test_container_pool.py), [`test_stock_container_hooks.py`](../tests/test_stock_container_hooks.py), [`ci_container_pool_smoketest.py`](../ci/ci_container_pool_smoketest.py), [README](../src/agentbox/applications/container_pool/README.md) |
| Private network | Per-container network namespace with proxied egress (`PrivateNetwork`) | [`applications/private_network`](../src/agentbox/applications/private_network) | [`test_private_network.py`](../tests/test_private_network.py), [README](../src/agentbox/applications/private_network/README.md) |
| Verifiers runtime | Verifiers 0.5.0 runtime backed by a container pool (`AgentBoxRuntimeConfig`) | [`applications/verifiers_runtime`](../src/agentbox/applications/verifiers_runtime) | [`test_verifiers_runtime.py`](../tests/test_verifiers_runtime.py), [README](../src/agentbox/applications/verifiers_runtime/README.md) |
| Resource managers | Local and [Slurm](https://slurm.schedmd.com/overview.html) backends behind one pool interface | [`actors/resource_managers`](../src/agentbox/actors/resource_managers) | [`test_resource_manager.py`](../tests/test_resource_manager.py), [`test_slurm_array.py`](../tests/test_slurm_array.py) |
| Remote primitives | Process, PTY, streaming, and file-transfer actors | [`remote`](../src/agentbox/remote) | [`test_pty.py`](../tests/test_pty.py), [`tty_terminal.py`](../examples/tty_terminal.py) |
| File transfer | Verified streaming copies over Ethernet or RDMA | [`remote/file_transfer.py`](../src/agentbox/remote/file_transfer.py), [`remote/chunk_io.py`](../src/agentbox/remote/chunk_io.py), [`remote/rdma.py`](../src/agentbox/remote/rdma.py) | [`test_file_transfer.py`](../tests/test_file_transfer.py), [`test_rdma_transfer.py`](../tests/test_rdma_transfer.py) |
| Telemetry | Monarch spans around lifecycle operations, OTLP command and resource metrics | [`telemetry.py`](../src/agentbox/telemetry.py) | [`test_telemetry.py`](../tests/test_telemetry.py), [Telemetry](telemetry.md) |

## API shape

Applications acquire a `Machine` from `AgentBoxManager`, optionally wrap it in
a `Container`, and call the execution API on either. The manager owns worker
lifetime; context managers own leases and containers.

- `run(cmd, *, cwd, env, input, timeout, check, text)` always captures output
  and returns a `CompletedProcess`; it raises `TimeoutExpired`, and
  `CalledProcessError` when `check=True`.
- `spawn(cmd, *, pty=False, ...)` returns a pipe-backed `Popen`, or a
  `PtyProcess` with `pty=True`.
- `env` adds variables to the target's environment; `cwd` is a path on the
  target.

Use synchronous methods from synchronous code and the `a`-prefixed methods
from an event loop. Modules and names beginning with `_` are implementation
details.

## Slurm worker environment

Pass Slurm's [`--export`](https://slurm.schedmd.com/srun.html#OPT_export) option
through `SlurmAllocation.extra_srun_args` to choose which launcher variables
the worker inherits. `--export=ALL` includes values from `extra_srun_env`:

```python
from agentbox import AgentBoxManager, SlurmAllocation

allocation = SlurmAllocation(
    extra_srun_env={"SITE_SETTING": "value"},
    extra_srun_args=("--export=ALL",),
)
with AgentBoxManager.create_slurm(allocation=allocation) as manager:
    manager.wait_for_workers(min_available=1)
    with manager.acquire_machine() as machine:
        print(machine.run(["printenv", "SITE_SETTING"], check=True).stdout)
```

## Extending AgentBox

Integrations with other systems, such as evaluation harnesses or agent
frameworks, live in their own packages that depend on
`agentbox`. The core does not import them or carry options for them.
That said, it is not unusual to subtree `agentbox` for customizations inside
larger projects.

An integration typically:

1. Owns an `AgentBoxManager` (local or Slurm) for its process and decides how
   many workers to start and when to shut them down.
2. Leases a `Machine` per unit of work with `acquire_machine()` or
   `aacquire_machine()`, using the lease as a context manager.
3. Optionally wraps the machine in a `Container` with `ApptainerOptions` and
   `BindMount`s for isolation.
4. Maps its own operations onto the shared execution API (`run`/`arun`,
   `spawn`, `upload`/`download`), which `Machine` and `Container` both
   implement through `ExecutionTarget`.

Import only the top-level exports from
[`agentbox/__init__.py`](../src/agentbox/__init__.py) and the
[`agentbox.telemetry`](../src/agentbox/telemetry.py) module; underscored
modules and names can change without notice. The
[applications](../src/agentbox/applications/README.md) in this
repository use only these exports too; import each from
`agentbox.applications.<name>`, whose exports are its public API. Code written against
`ExecutionTarget` works on both hosts and containers; see
[`tests/typecheck/target.py`](../tests/typecheck/target.py) for that contract.

See [Core concepts](concepts.md) for the architecture and
[Examples](examples.md) for runnable entry points.
