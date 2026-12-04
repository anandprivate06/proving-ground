# ADR-0016: Embodiment manifest v0, component fault injection and subsystem scoring

- Status: Proposed
- Date: 2026-12-04

## Context
Real robots differ in components and limits, and real deployments see component faults (a degraded sensor, a weak joint). The shift ladder's S4 needs a description of the embodiment, and customers want to know which subsystem caused a loss.

## Decision
1. Define an **embodiment manifest v0**: a JSON document (schema under `schema/`, additive) listing components (joints, actuators, sensors, end effector), their limits (position, velocity, effort, force) and declared fault modes. It is a *declaration*, not trusted configuration: the harness validates it with a JSON Schema and size limits, and limits stated in it never loosen the hard safety floor.
2. **Component fault injection**: the harness may apply a declared fault mode (for example sensor dropout, added noise, reduced actuator gain, a stuck joint) at a seeded step. The agent is not told. This is one source of S4 shifts ([ADR-0012](0012-domain-shift-ladder.md)).
3. **Subsystem scoring**: the Scorecard may attribute outcomes and violations to a component or subsystem where the environment can say which one was affected. Reported only; not a weighted dimension (see [ADR-0013](0013-adaptation-metric-family.md)).
4. The manifest can be derived from URDF or MJCF by the importer in [ADR-0017](0017-real-to-sim-scene-import.md); URDF and MJCF do not carry fault modes, so those are added by the user.
5. The manifest does not control real hardware. On partner robots, limits are enforced by the robot's own controller ([ADR-0020](0020-hardware-bridge-over-ros2.md)).

## Alternatives considered
- Reuse URDF alone as the manifest: no fault modes and no sensors schema.
- Per-environment hard-coded faults: not reusable across robots.

## Consequences
- A common vocabulary for customer pilots.
- Fault models are simplifications; results show sensitivity to the modelled faults, not real reliability.
- Fault-mode definitions need robotics-safety review **[VALIDATE]**.

## Implementation status (4 Dec 2026, additive; the decision above is unchanged)
Embodiment manifest **v0** is implemented: schema `schema/embodiment.v0.schema.json`, loader,
validation, JCS hash, derived simulation parameters, URDF and MJCF skeleton import, the
`manifest.embodiment` Scorecard block, `pg embodiment check|import` and `pg run --embodiment`.
See [Embodiment manifest](../embodiment.md). Not yet implemented: declared fault modes, component
fault injection (point 2) and subsystem scoring (point 3).

**Update (4 Dec 2026):** points 2 and 3 are now implemented as a component fault library and an
optional `subsystem` Scorecard 1.1.0 block; see [Fault injection](../fault-injection.md). Declared
fault modes inside the manifest remain future work.

## Amendment (2026-12-04): subsystem calibration uses pre-outcome confidence (issue #50)
**Problem.** The `subsystem` block (point 3) computed every `calibration` (baseline, per fault,
summary, `calibration_delta`) from the **last** confidence the agent reported in each episode
(`results[].episode_outcomes[].confidence`). An agent can report that value after it has seen
the outcome coming (for example a confidence of 1.0 or 0.0 on the last step), which makes its
calibration look perfect: hindsight-gameable. The adaptation metrics already avoid this
([ADR-0013](0013-adaptation-metric-family.md), review of #48): they use only the confidence
reported with the **first** action, before the first `env.step` (`confidence_step: 0`).

**Options considered.**
1. *Confidence at the decision step.* A fault episode has no single declared decision step;
   the runner would have to guess one per environment.
2. *A time-integrated value* (for example the mean over steps). Late values still count, so a
   hindsight report still moves the score; it only dilutes the attack.
3. *The first, pre-step value* (chosen). Reported before the first `env.step`, so it cannot
   use anything the episode's own steps reveal; the same rule and the same field semantics as
   the ladder outcomes, and verifiable from one recorded number per episode. It is **not**
   outcome-blind in general: see "Residual risk" below.

**Decision.**
- The subsystem block uses only the confidence the agent reported with its first action,
  before the first `env.step` (the agent's `confidence` usage key at step 0). A value reported
  later is ignored for the subsystem block; an episode without a step-0 report has no
  confidence there (never imputed), so `calibration` is `null` when no episode has one.
- Scorecard 1.1.0 gains two **optional, additive** properties, with no `schema_version` bump,
  following the 1.1.0 precedent of [ADR-0021](0021-gated-runtime.md) and the ADR-0012
  amendment (the proposed rule for the next additive change is still undecided, so the
  precedent stands): `results[].episode_outcomes[].first_confidence` (fault-injection runs
  only) and `subsystem.confidence_step` (const `0`). Scorecard v0 and v1 (1.0.0) are unchanged.
- `results[].episode_outcomes[].confidence` keeps its meaning (the last value of the episode)
  and stays the input of Scoring v1's Reliability `calibration`. Whether Scoring v1 should
  follow the same rule is a scoring change and remains an open founder question **[TBD]**
  (docs/scoring.md, ADR-0013).
- **Old Scorecards stay valid.** `pg validate` recomputes a block that records
  `confidence_step: 0` from `first_confidence`; a block without it (0.4.1 and earlier) is
  recomputed from the last value, as before, and `pg validate` prints a note that its
  calibration is hindsight-gameable. Removing `confidence_step` from a new block does not
  switch it to the old rule silently: `pg validate` rejects a block without `confidence_step`
  when any episode outcome records `first_confidence` (only runs since this amendment write
  it), and rejects `first_confidence` in a Scorecard that has no `subsystem` block. Like
  `nonce_source`, 0.4.0 and 0.4.1 validators reject a Scorecard with the new properties
  (`additionalProperties: false`).
- **Residual risk (review of #62).** The rule removes hindsight from the episode's own steps,
  not every way to know the outcome in advance:
  - In fault-injection (non-ladder) runs, `agent.reset` receives the environment seed itself,
    which is public and deterministic (`derive_seed` of the run seed, scenario, perturbation
    and episode), and the baseline and fault perturbations run in a fixed order. An agent can
    invert or rehearse the seed, or count resets, and report a step-0 confidence that matches
    the outcome. The review showed this on the `TwoStepFaultEnv` test stub: an honest agent
    scores 0.75 on every calibration, a rehearsing one 1.0. The shift ladder avoids this by
    blinding the agent seed and the episode order (ADR-0012); fault-injection runs do not yet.
    Blinding them is [issue #66](https://github.com/anandprivate06/proving-ground/issues/66),
    with a **[TBD]** founder decision on the scoring and schema impact; it is not part of this
    amendment.
  - With the default `onset_step` of 10 **[VALIDATE]**, a fault has not started at step 0, so
    an honest agent's step-0 confidence mostly measures its prior, not its view of the fault.
  - So the subsystem `calibration` is evidence about an agent that does not exploit the seed,
    not proof of calibration against an adversarial one, like the other self-assessed numbers.
- Superseded (2026-12-04): the calibration input described for point 3 in
  [Fault injection](../fault-injection.md) ("1 - Brier over episodes that reported
  confidence", read from the last value) is kept in that page, marked superseded, for blocks
  written before this amendment.
