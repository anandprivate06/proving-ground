# VEXLARI Proving Ground

> Prove your AI agent works before it touches the real world.

Proving Ground is an **evaluation and evidence layer** for agentic and embodied AI. It is not
an "OS for everything". Scorecards and tiers are evidence about how an agent behaved on a
versioned suite; they are not legal certification and do not mean compliance with any
regulation or standard.

[![Docs](https://img.shields.io/badge/docs-proving--docs.vexlari.tech-blue)](https://proving-docs.vexlari.tech/)

`provingground` runs an agent or robot policy against versioned, seeded scenario suites
(simulation and tool use) and produces a reproducible **Scorecard**: task success, safety
violations, robustness, latency, compute and cost per task.

**Status: alpha (0.1.1).** Core runner, adapters, metrics, judges, docker
sandbox and six suites are in place: `gridworld-demo`, `manipulation-basic`,
`locomotion-robustness`, `pick-and-place` and `pick-and-place-long` (MuJoCo extra), and `tool-agent-safety`. Schemas are v0 drafts.

## Quickstart (under a minute)

```bash
python -m venv .venv && . .venv/bin/activate
pip install "vexlari-proving-ground @ git+https://github.com/anandprivate06/proving-ground"
curl -sSLO https://raw.githubusercontent.com/anandprivate06/proving-ground/main/examples/random_agent.py
pg run gridworld-demo --agent random_agent.py --out scorecard.json --html report.html
```

Also on PyPI: `pip install vexlari-proving-ground` (the import package is `provingground`,
the CLI is `pg`).

> **Warning: untrusted agents.** `--backend local` (the default) imports and runs the agent
> code in your own process with your privileges (files, network, environment variables).
> Only run code you trust that way. For untrusted agents use
> `--backend docker --docker-image IMG`, which runs the agent alone in a locked-down
> container. See the [security model](https://proving-docs.vexlari.tech/security-model/).

| Command | What it does |
|---|---|
| `pg run SUITE --agent PATH\|URL\|MODEL [--adapter …] [--seed N] [--episodes N] [--out F] [--html F]` | run a suite, write a Scorecard |
| `pg validate scorecard.json` | validate against the Scorecard schema |
| `pg report scorecard.json -o report.html` | self-contained, accessible HTML report |
| `pg suites list` / `pg plugins list` | what is installed |
| `pg verify scorecard.json --public-key key.pem` | verify a hosted-service signature (RFC 8785 JCS) |

Agents: `gymnasium-policy` (a Python file with `act(obs)`), `http-agent` (POST obs, get
action), `llm-tool-agent` (OpenAI-compatible chat API with tools), or plugins. Environments:
built-in `gridworld`; Gymnasium, MuJoCo and PyBullet via extras (`[gym]`, `[mujoco]`,
`[pybullet]`). Untrusted agents: `--backend docker` (see the security model).

## Documentation
Full documentation: **https://proving-docs.vexlari.tech/** (built from [`docs/`](docs/)).

- [Quickstart](docs/quickstart.md) · [Concepts](docs/concepts.md) ·
  [Writing a suite](docs/writing-a-suite.md) · [Writing a plugin](docs/writing-a-plugin.md) ·
  [Security model](docs/security-model.md)
- Schemas: [`schema/scorecard.v0.schema.json`](schema/scorecard.v0.schema.json),
  [`schema/suite.v0.schema.json`](schema/suite.v0.schema.json)
  ([reference](docs/reference/scorecard.md))
- Architecture decisions: [`docs/adr/`](docs/adr/)
- Build the docs site: `uv run --group docs mkdocs serve`

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) (DCO sign-off required),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

Licence: Apache-2.0
