# AgentBox applications

Utilities built on top of AgentBox for specific use cases. They are not part
of AgentBox's core:

- They use only AgentBox's public API (`Machine`, `Container`,
  `AgentBoxManager`, ...), and the core never imports them.
- Each may need extra dependencies, installed with its own extra.
- Each documents itself in a README in its directory.

| Application | What it does |
|---|---|
| [`private_network`](private_network/) | Gives containers their own network namespace, with internet access through a per-host proxy |
