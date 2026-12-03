# Vision

Proving Ground is an **evaluation and evidence layer** for agentic and embodied AI. It is not
an "OS for everything": it does not run your product, orchestrate your agents or replace your
safety case. It produces reproducible, signed evidence about how an agent behaved on a
versioned, seeded suite, so a human can decide whether to trust it.

## Principles
- **Evidence, not certification.** A Scorecard or a tier says what was measured under which
  suite, seed and environment. It is not legal certification and does not mean compliance with
  any law or standard. See the [standards map](standards-map.md).
- **Reproducible.** Seeds, hashes of agent and suite, and environment versions are recorded so
  a result can be re-run and checked.
- **Honest.** Unmeasured fields are `null`; cost needs a user-supplied price table; nothing is
  estimated silently.
- **Safety first.** Safety violations are never averaged away. A planned hard floor caps the
  result when a serious violation occurs (see [architecture](architecture.md)).
- **Open core.** The harness is Apache-2.0. Anyone can run it and produce a self-assessed
  Scorecard. Independently verifiable results come from a hosted service.
- **Hostile input by default.** Agents, suites and judge outputs are treated as untrusted.

## Where this goes
The [roadmap](roadmap.md) (R0 to R8) moves from the current harness to a structured trace
format, a published scoring model with tiers, robotics and domain suites, and a trust layer
that makes issued results independently checkable. Anything that needs domain-expert or legal
review is marked **[VALIDATE]** and is not a claim until validated.

## Non-goals
- Real-world certification or regulatory approval.
- Guaranteeing that an agent is safe outside the tested suites.
- Storing agent data or secrets on a public ledger. Only hashes are ever anchored.
