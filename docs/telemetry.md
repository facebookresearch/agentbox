# Telemetry

AgentBox records spans and metrics through
[Monarch](https://github.com/meta-pytorch/monarch)'s telemetry system.
Everything lives in [`agentbox.telemetry`](../src/agentbox/telemetry.py),
which is public (but it isn't re-exported from `agentbox` due to potential
for name collisions).

## Profiling

`profile()` works similar to PyTorch's profiling API.
It supports printing or exporting to Chrome once the profile is gathered.

```python
from agentbox import AgentBoxManager
from agentbox.telemetry import profile

with profile() as prof:
    with AgentBoxManager.create_local(num_workers=2) as manager:
        with manager.acquire_machine() as machine:
            machine.run(["sleep", "0.1"])

print(prof.key_averages().table(sort_by="total", row_limit=10))
prof.export_chrome_trace("trace.json", metadata={"run": "baseline"})
```

Only processes started while telemetry is on report to it, so create the
manager inside the block. To keep a manager and its warm pool across
profiles, turn telemetry on first and profile just the part you care about:

```python
from agentbox.telemetry import enable_telemetry, profile

enable_telemetry()
with AgentBoxManager.create_local(num_workers=2) as manager:
    with manager.acquire_machine() as machine:
        with profile() as first:
            machine.run(["sleep", "0.1"])
        with profile() as second:
            machine.run(["sleep", "0.2"])
```

Telemetry stays on from the first `enable_telemetry()` or `profile()` until
the interpreter exits, and later profiles reuse it. Monarch connects a
process to its telemetry sidecar only once, so `disable_telemetry()`, which
stops the sidecar early, can't be undone in the same process. `prof.spans` holds the
finished spans as `SpanRecord`s (name, process, thread, asyncio task, start,
end, attributes). `key_averages().table()` sorts by `total`, `count`, `mean`,
`max`, or `name`.

[`telemetry_demo.py`](../examples/telemetry_demo.py) profiles concurrent jobs,
with threads or `--async` tasks, prints the table, and writes the trace.

You can view the Chrome trace in the browser with [ui.perfetto.dev](https://ui.perfetto.dev).
Choose "Open trace file", and pick the file.

## Spans

| Span | Recorded in | Attributes |
| --- | --- | --- |
| `agentbox.acquire_machine` (`.acquire_rpc`, `.connect`) | client | `blocking`, `handle_id` |
| `agentbox.release_machine` (`.machine_release`, `.release_rpc`) | client | `handle_id` |
| `agentbox.connect` | client | `addresses`, `max_retries`, `attempts`; an `attempt_failed` event per retry |
| `agentbox.machine.init` | worker | `hostname` |
| `agentbox.machine.run` | client | `program` (the executable's base name, never its arguments), `returncode` |
| `agentbox.machine.upload`, `.download` | client | `source`, `dest`, `bytes_transferred`, `transport` |
| `agentbox.machine.copy_to` | client | `source`, `dest` |
| `agentbox.container.start`, `.stop` | client | `image`, `instance` |
| `agentbox.container.instance_start`, `.instance_stop` | worker | `image`, `instance` |
| `agentbox.container.run` | client | `program`, `returncode` |
| `agentbox.container.upload`, `.download` | client | `source`, `dest`, `bytes_transferred`, `transport` |
| `agentbox.pool.acquire`, `.release`, `.scale_by`, `.health_check` | resource manager | `requested`, `handle_id`, `delta` |
| `agentbox.pool.wait` | client | `min_available` |
| `agentbox.slurm.sbatch`, `.squeue`, `.scancel` | resource manager | `chunk_size`, `max_parallel`, `job_id`, `task_id` |

Successful uploads and downloads record the verified payload size in
`bytes_transferred`: the file size, or the tar archive size for a directory.
`transport` is the path that completed the copy (`rdma` or `ethernet`, the
Monarch message path). Neither field counts retries or protocol overhead.
Failed operations omit both fields.

A span that raises also gets an `error` attribute with the exception type.
Add your own spans with `span("myapp.step", key=value)` or the
`@traced("myapp.step")` decorator. Both work on sync and async code, and
concurrent asyncio tasks are told apart by their task name; name tasks
(`asyncio.create_task(coro, name="job_0")`) to make them easy to find.

Spans from workers on other hosts, such as Slurm workers, are not collected
yet, because workers report to the sidecar over a Unix socket on the client
host.

## Querying with SQL

For your own queries, `enable_telemetry()` starts the sidecar and returns
Monarch's SQL client, and `read_spans(client)` turns its rows into
`SpanRecord`s, which `export_chrome_trace(spans, path)` and
`key_averages(spans)` accept. The sidecar is stopped when the interpreter
exits.

Monarch stores AgentBox spans with `name = 'python_user_span'`, the same name
it gives its own endpoint calls, and keeps the span name in `fields_json` as
`<name>#<id>`, with a random id unique to the span, such as
`agentbox.container.start#3f9a1c2b4d5e6f70`. Just before it closes, each span
also writes one message to the `events` table starting with the same
`<name>#<id>`, such as `agentbox.container.start#3f9a1c2b4d5e6f70
thread=MainThread task=job_0 image=... instance=...`. `task` is the asyncio
task the span ran in, and is left out outside one. The spans table doesn't
record the thread or task, so `read_spans` joins each span to its message on
`<name>#<id>`.

## Metrics

Metrics are exported over OTLP only and don't appear in the SQL tables. Point
them at a collector before creating a manager:

```python
from agentbox.telemetry import configure_otel, OtelConfig

configure_otel(OtelConfig(endpoint="http://localhost:4318"))
```

| Metric | Type | Attributes |
| --- | --- | --- |
| `agentbox.command.count` | counter | `mode` (`subprocess` or `streaming`), `status` (`ok`, `error`, `timeout`), `return_code` |
| `agentbox.command.duration_ms` | histogram | same as above |
| `agentbox.resources.active` | up-down counter | `resource` (`machine` or `container`) |

Command metrics are recorded on the worker that ran the command, which reads
the `OTEL_*` variables when it starts. Local workers inherit them from the
client. Slurm workers get them through `sbatch`'s default `--export=ALL`, so
call `configure_otel` before `create_slurm`, and make sure the collector is
reachable from the compute nodes. Monarch also exports its own message and
mailbox metrics once an endpoint is set. If the endpoint's host can't be resolved,
Monarch's telemetry fails in the processes it spawns, spans included;
`profile()` then warns that spans may be lost. Create more instruments with
`get_meter()`.
