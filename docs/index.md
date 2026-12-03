# VEXLARI Proving Ground

> Prove your AI agent works before it touches the real world.

Proving Ground is an **evaluation and evidence layer** for agentic and embodied AI. It is not
an "OS for everything". Scorecards and tiers are evidence about how an agent behaved on a
versioned suite; they are not legal certification and do not mean compliance with any
regulation or standard.

Proving Ground runs an agent or robot policy against **versioned, seeded scenario suites** and
writes a reproducible **Scorecard**: task success, safety violations by rule and severity,
robustness under perturbations, latency, compute and (with your own price table) cost.

- **Reproducible**: every episode seed is derived from the suite seed; the Scorecard manifest
  records sha256 hashes of the agent and suite, environment versions, Python and platform.
- **Pluggable**: agents (`gymnasium-policy`, `http-agent`, `llm-tool-agent`), environments,
  metrics, judges and suites can all come from plugins.
- **Honest numbers**: measured fields with no meter (energy) are `null`; cost needs a
  user-supplied price table with a source. Nothing is estimated silently.
- **Sandboxable**: the docker backend runs the agent alone in a locked-down container while
  the trusted runner builds the Scorecard on the host.

Start with the [Quickstart](quickstart.md), then read [Concepts](concepts.md).

Status: **alpha (v0.1.1)**. The Scorecard and suite schemas are v0 drafts and may change
before 1.0.
