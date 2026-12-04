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

## Implementation notes (planned for v0.4.0, added 2026-12-04)
SAI v0.2 is implemented in `schemas/sai/v0.2/message.schema.json`, `provingground.sai` and
`sdk/ts`; see [SAI v0.2 world-model extension](../sai/world-model-extension.md). The text
above is kept unchanged; these notes say where the implementation fills in or differs from it.
The ADR status stays Proposed until the founder decides it.

- **Field names (Decision 2, previously [TBD]).** Following the v0.4 brief: `world_model`
  `{predicted_outcome {schema_ref, payload}, prediction_horizon_ms, model_uncertainty (0..1),
  adaptation_state {online_updates, mode: frozen|online|few_shot}}` and `escalation_flag`
  (boolean), both on `action`/`tool_call` messages. Uncertainty is a scalar in [0, 1] (0 =
  certain) rather than a confidence; a vector form is not implemented. The adaptation marker is
  a running state (count and mode) rather than a per-update reason code.
- **SAI-WM (Decision 3).** SAI-Standard plus `world_model.predicted_outcome` and
  `world_model.model_uncertainty` on every acting message (and a v0.2 envelope), checked by
  `pg sai check --level wm` and the conformance kit (`pg sai conformance --level wm`). It does
  not require Full. Errors are reported separately (`wm_errors`) so v0.1 reports are unchanged.
- **Shift context (Decision 4).** The brief adds `shift_context` `{level, perturbation_ids}`
  (plus `sampled_params` from suite v1.1) to the v0.2 envelope, so it does appear in SAI
  *trace* messages, but only on harness-written kinds: the schema forbids it on `action` and
  `tool_call`, the runner rejects and logs an agent-supplied value, and it is never part of any
  message *sent to* the agent. This keeps Decision 4's intent (the agent never sees it) while
  making the trace self-describing.
- **Additive (Decision 5).** v0.1 messages are validated by the unchanged v0.1 schema
  (`validate_message` keeps its v0.1 meaning; `validate_envelope` dispatches by
  `sai_version`); the hash-chain rule and genesis prefix are unchanged.
- **TypeScript SDK.** Updated in the same release (generated v0.2 types, `worldModel`,
  `escalationFlag`, `shiftContext` options), not later as the Consequences anticipated.
