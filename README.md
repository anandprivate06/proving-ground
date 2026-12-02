# VEXLARI Proving Ground

> Prove your AI agent works before it touches the real world.

`provingground` runs an agent or robot policy against versioned, seeded scenario suites (simulation and tool use) and produces a reproducible **Scorecard**: task success, safety violations, robustness, latency, compute and cost per task.

**Status: Phase 1 (design).** The Scorecard schema v0 and core interfaces exist; the runner and suites ship in v0.1.0. Not on PyPI yet.

- Scorecard schema: [`schema/scorecard.v0.schema.json`](schema/scorecard.v0.schema.json)
- Architecture decisions: [`docs/adr/`](docs/adr/)
- Licence: Apache-2.0
