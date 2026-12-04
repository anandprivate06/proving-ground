# ADR-0014: SAI v0.2 world-model extension and SAI-WM conformance

- Status: Proposed
- Date: 2026-12-04

## Context
SAI v0.1 ([ADR-0009](0009-sai-v01-conformance-levels.md)) carries observations, actions and events. World-model agents have extra things worth recording and checking: predictions of the next state, uncertainty or confidence, and whether the model was updated online. Without them, the calibration metrics in [ADR-0013](0013-adaptation-metric-family.md) cannot be computed.

## Decision
1. SAI v0.2 adds an **optional** world-model extension (SAI-WM). A v0.1 trace stays valid v0.2 without it.
2. SAI-WM defines optional fields per step: a prediction reference (what the model expected next), a scalar or vector confidence in [0, 1], and an adaptation event marker (model updated online, with a reason code). Field names and encoding are **[TBD]**. Traces stay hash-chained ([ADR-0010](0010-hash-chained-traces.md)); the new fields are inside the hashed events.
3. Conformance gets a **SAI-WM** level on top of Basic, Standard and Full: it requires the fields above on every step where the agent acts, validated by `pg sai conformance`. SAI-WM is claimed per trace, self-assessed unless verified.
4. The shift level and parameters are not part of SAI messages to the agent ([ADR-0012](0012-domain-shift-ladder.md)); they appear only in the harness-side manifest.
5. Additive only: no field is removed or changes meaning.

## Alternatives considered
- A separate trace format for world-model agents: splits tooling and verification.
- Make confidence mandatory in SAI: excludes agents that cannot emit it.
- Free-form `extra` fields only: not checkable, so no conformance.

## Consequences
- Calibration metrics become possible for agents that opt in.
- The conformance kit and schemas grow; the TypeScript SDK reference code must be updated later.
- A self-reported confidence can be wrong or gamed; the metric measures calibration against outcomes, not the honesty of the number.
