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

## Implementation notes (v0.4.0, added 2026-12-04)
The ladder is implemented in `provingground.shift`, suite schema v1.1 (`shift_ladder`) and the
runner. The text above is kept unchanged; where the implementation differs, these notes say
so. The ADR status stays Proposed until the founder decides it.

- **Level definitions.** The working definition in Decision 1 is superseded by the definitions
  in the v0.4 brief, which the code (`ShiftLevel`) and [Scoring v1, "Domain-shift
  ladder"](../scoring.md#domain-shift-ladder) use: S0 nominal simulation; S1 parameter
  randomisation (friction, mass, lighting); S2 sensor realism (noise, blur, dropout,
  latency); S3 dynamics mismatch (actuator lag, compliance, unmodelled contact); S4 held-out
  simulated world; S5 real or partner hardware through the hardware bridge (optional). Which
  perturbation belongs at which level is still the suite author's call and is not checked;
  validated per-domain contents remain [TBD].
- **Shift context.** The harness writes `shift_context` (level and perturbation ids) into
  `results[].shift_levels` and into the SAI trace (`episode_start` event and `judge`
  payloads). The perturbation parameters are in the suite (covered by `suite_hash`); the
  levels run are in `manifest.shift_ladder`. Nothing is sent to the agent: leakage tests
  cover observations, reset seeds, the step info dict, judge transcripts and the in-process,
  HTTP and worker (docker) adapter payloads. The worker's environment variables carry no
  shift data.
- **Determinism.** Every level reuses the nominal episode seeds (a paired design), so the seed
  reveals nothing about the level. Sampled parameters (`$sample`) are drawn from a seed
  derived from the run seed, scenario, level and episode.
- **S5.** Runs only with an explicit operator opt-in (`pg run --shift-hardware`, local
  backend); otherwise recorded as `status: skipped`. Open-source runs stay self-assessed.
- **Scoring.** Per-level results are recorded as evidence and recomputed by `pg validate`; they
  are never averaged into Scoring v1, the verdict, tiers or the hard safety floor. How they
  are scored is [ADR-0013](0013-adaptation-metric-family.md) work, [TBD].
