# AgentBox applications

Utilities built on top of AgentBox for specific use cases. They are not part
of AgentBox's core:

- They use only AgentBox's public API (`Machine`, `Container`,
  `AgentBoxManager`, ...), and the core never imports them.
- Each may need extra dependencies, installed with its extra (e.g.
  `pip install "fair-agentbox[container-pool]"`).
- Each documents itself in a README in its directory.

| Application | What it does |
|---|---|
| [`container_pool`](container_pool/) | Leases containers to any process over a REST API (e.g. RL rollout workers) |
| [`private_network`](private_network/) | Gives containers their own network namespace, with internet access through a per-host proxy |
| [`package_cache`](package_cache/) | A pip and uv package cache on each host, so a host downloads each package once for all its containers |
