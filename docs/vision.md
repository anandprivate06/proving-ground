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

## Positioning update, 4 Dec 2026
This section adds to, and does not replace, the text above. Everything above still applies,
including that Proving Ground is not an "OS for everything".

**One line.** The crash-test rating for world-model robots: how much competence and calibrated
confidence a policy keeps when it crosses from simulation to the real world.

### World-model framing
"Agentic physics" here means agents driven by learned models of physics and environment
dynamics, not LLM agents. The thing we score is how such an agent holds up under **domain
shift** (see the [glossary](glossary.md) and [ADR-0012](adr/0012-domain-shift-ladder.md)).

### Competitive guardrail
Physical-robot benchmarking of frontier models, human-robot safety simulation and simulation
platforms already exist; our wedge is the adaptation (sim-to-real shift) score, the open SAI
and forward-deployed pilots; we do not build a general simulator or a general robot-safety sim.

Examples we could confirm from public sources (each description is from the project's own
site, checked 4 Dec 2026; this is not a comparison or an endorsement):

- Real-robot benchmarking: [Robocurve](https://robocurve.org/) and
  [RoboColosseum](https://robocolosseum.ai/).
- Human-robot safety simulation: [SafeWorld](https://www.safeworld.ai/).
- Robot simulation platform: [Antioch](https://antioch.com/).

### Forward-deployed model
The tool is sold together with engineers who run paid pilots with customers. There are no
prices in this repository; commercial terms are not set here.

### Real-to-sim is the year-1 product
Bringing a customer's robot and scene into the harness, so the same scorecard can be compared
between simulation and the real deployment ([ADR-0017](adr/0017-real-to-sim-scene-import.md)).

### Deferred until funded
- Training our own world model, or a fused one.
- Physical test sets.
- Live testing with humans or animals.

### Constraints
- Hardware is customer-owned.
- Only open or openly licensed models are used, each licence verified before integration.
- Quantum remains a roadmap footnote only (the mock sub-test in the domain outlines); it is
  not part of this positioning.
