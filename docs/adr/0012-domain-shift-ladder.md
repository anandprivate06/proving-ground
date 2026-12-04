# ADR-0012: Domain-shift ladder S0 to S5, shift context owned by the harness

- Status: Proposed
- Date: 2026-12-04

## Context
The product question is how much an agent keeps when conditions move from simulation toward the real world. Today a suite runs one fixed condition, so the score cannot say how much competence is lost under change. If the agent could see the shift setting it could special-case it, so the setting must not be visible to it.

## Decision
1. Define an ordered ladder of shift levels, S0 to S5. Working definition, to be fixed in the suite spec: S0 nominal (no shift); S1 observation noise and latency; S2 physics parameter perturbation (mass, friction, damping); S3 scene and object changes; S4 embodiment or actuator changes (see [ADR-0016](0016-embodiment-manifest-and-fault-injection.md)); S5 the same suite on partner-owned hardware through a [HardwareBridge](0020-hardware-bridge-over-ros2.md). The exact contents of S1 to S4 are **[TBD]** pending validation.
2. The harness owns the **shift context** (level, seed and the perturbation parameters). It applies shifts inside the environment and never sends the level or parameters to the agent, in the observation, in SAI messages or in the agent's environment variables. It records them in the Scorecard manifest and the trace so a result can be reproduced.
3. A suite declares which levels it supports; a run reports the level it ran at. Results at different levels are never averaged into one number silently.
4. Shift sampling is seeded and deterministic, like the rest of the runner.
5. S5 results are labelled as run on external hardware and are self-assessed unless a pinned key signs them ([ADR-0008](0008-self-assessed-vs-verified.md)).

## Alternatives considered
- Tell the agent the shift level: easier to build, but it makes the score a measure of an agent that knows it is being tested, and invites overfitting.
- A single randomised "robustness" setting (what the existing stress scenarios do): cannot say how competence changes with shift size.
- Continuous shift magnitude instead of discrete levels: more precise, but harder to compare across suites and to explain. Levels can later map to magnitudes.

## Consequences
- Gives an ordered axis for the adaptation metrics in [ADR-0013](0013-adaptation-metric-family.md).
- Hidden context means agents that adapt online (for example world-model agents) are rewarded, and those that memorise settings are not.
- Cost: every environment must implement shifts deterministically, and S4 and S5 depend on later work.
- Hiding the level does not stop an agent from inferring it from observations; that is intended, and is what adaptation means.
