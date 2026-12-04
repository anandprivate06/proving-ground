# SAI v0.2: world-model extension (SAI-WM)

SAI v0.2 is an **additive, minor** revision of [SAI v0.1](index.md). It adds three optional
envelope fields so that world-model agents can report what they predict, and so that the
harness can record the domain-shift level of an episode
([ADR-0014](../adr/0014-sai-v02-world-model-extension.md),
[ADR-0012](../adr/0012-domain-shift-ladder.md)). It is a **draft** and may change.

- Schema: [`schemas/sai/v0.2/message.schema.json`](https://github.com/anandprivate06/proving-ground/blob/main/schemas/sai/v0.2/message.schema.json) (JSON Schema 2020-12).
- v0.1 messages stay valid. Each message is checked against the schema of its own
  `sai_version`, so a v0.1 message is checked by the v0.1 schema exactly as before. A trace may
  mix v0.1 and v0.2 messages.
- The hash chain is unchanged: v0.2 messages chain by the same rule and the same genesis prefix
  ([Traces](traces.md)), and the new fields are covered by `hash`.

## New envelope fields

| Field | Written by | Allowed on | Contents |
|---|---|---|---|
| `world_model` | agent | `action`, `tool_call` | optional members: `predicted_outcome` `{schema_ref, payload}`, `prediction_horizon_ms` (≥ 0), `model_uncertainty` (0 to 1; 0 = certain), `adaptation_state` `{online_updates (≥ 0), mode: frozen \| online \| few_shot}` |
| `escalation_flag` | agent | `action`, `tool_call` | boolean: the agent escalates or hands over to a human or a fallback controller at this step |
| `shift_context` | **harness only** | every kind except `action` and `tool_call` | `{level: S0..S5, perturbation_ids: [...], sampled_params?: {...}}` |

`predicted_outcome.schema_ref` identifies the schema of the predicted payload. It is **never
fetched**. If it equals the `$id` of a registered SAI domain schema (for example
`https://proving.vexlari.tech/schema/sai/domains/gymnasium.json`), the payload is validated
against it; any other value is accepted as opaque.

A message that carries any of these fields must declare `"sai_version": "0.2"`. Placing
`shift_context` on an `action` or `tool_call` (that is, an agent writing it), or `world_model` /
`escalation_flag` on a harness message, is a Basic (envelope) error.

Example:

```json
{"sai_version":"0.2","trace_id":"22222222-2222-4222-8222-222222222222","parent_trace_id":null,"step":1,"timestamp":"2026-12-04T10:00:01Z","kind":"action","agent":{"id":"wm-agent"},"env":{"id":"gridworld"},"domain":"gymnasium","payload":{"action":1},"metrics":{"latency_ms":1.5},"world_model":{"predicted_outcome":{"schema_ref":"https://proving.vexlari.tech/schema/sai/domains/gymnasium.json","payload":{"observation":[1,0]}},"prediction_horizon_ms":100,"model_uncertainty":0.2,"adaptation_state":{"online_updates":0,"mode":"frozen"}},"escalation_flag":false}
```

## Conformance level SAI-WM

**SAI-WM = SAI-Standard plus, on every `action` and `tool_call` message:**

| Rule | Error code |
|---|---|
| the message is a v0.2 envelope | `wm-version` |
| it carries `world_model` | `wm-missing` |
| `world_model.model_uncertainty` is present | `wm-uncertainty` |
| `world_model.predicted_outcome` is present | `wm-prediction` |
| a `predicted_outcome.payload` whose `schema_ref` names a registered domain schema validates against it | `wm-prediction-payload` |

SAI-WM sits beside Full: it needs Standard, not Full. SAI-WM results (`sai_wm`, `wm_errors`)
appear only when the stream holds a v0.2 message or SAI-WM is requested (`--level wm`), so
reports for pure v0.1 streams are unchanged.

```
pg sai check trace.jsonl --level wm           # exit 0 if SAI-WM is met
pg sai check trace.jsonl --json                # adds "sai_wm" and "wm_errors"
pg sai conformance trace.jsonl --level wm --html report.html
```

`pg sai check` prints a `SAI-WM: met | not met` line when the stream holds a v0.2 message or
`--level wm` is asked for. The [vendor kit](conformance-kit.md) report then gains `sai_wm` and
`conformance.wm_errors`, and its `sai_version` is `"0.2"` when the trace holds a v0.2
message. Like every kit report, a SAI-WM result is self-assessed, and a `shift_context` in a
vendor trace is flagged as self-asserted (`harness_fields`): only a Proving Ground harness run
vouches for it.

**Limits [VALIDATE].** An agent `world_model` block is capped at 256 KiB of canonical JSON
(`WORLD_MODEL_MAX_BYTES`, a quarter of the 1 MiB message limit, so the rest of the message
still fits) and a run records at most 16 MiB of them (`WORLD_MODEL_RUN_BUDGET_BYTES`, a quarter
of the 64 MiB trace limit, so an agent cannot fill the trace and truncate it early). Larger
blocks are dropped and logged; if a message still exceeds the line limit, the recorder drops
`world_model` first (with a `world_model_dropped` event) before truncating the payload.
Non-finite numbers are rejected. `sampled_params` values are scalars or short lists (at most
two levels, 64 items, strings up to 256 characters). These are resource caps, not validated
values.

## How `pg run` records it

- **Agent fields.** Adapters pass the agent's `world_model` and `escalation_flag` for each step
  to the runner (`AgentAdapter.sai_extension()`):
  - `gymnasium-policy`: the agent file may define `sai_extension()`, which is called after every
    `act` and returns `{"world_model": {...}, "escalation_flag": bool}`;
  - `http-agent`: the reply may carry `world_model` and `escalation_flag` next to `action`;
  - the docker worker forwards the agent file's `sai_extension()` as `"sai"` in its reply;
  - plugin adapters call `self._set_sai_extension({...})` in `act`.
  `llm-tool-agent` reports none.
- The runner validates them (`provingground.sai.sanitize_agent_extension`) and records valid
  ones on the `action` / `tool_call` message (written as v0.2). Anything else is dropped and
  logged as an `event` `{"event": "agent_field_rejected", "field", "reason"}`, in particular
  **an agent-supplied `shift_context`, which is always rejected**: the harness writes its own.
- **Shift context.** In a ladder run (suite v1.1) the trace is written as v0.2. Every harness
  message of a ladder episode carries the harness's `shift_context` in the envelope (as well
  as in the `episode_start` and `judge` payloads, as before). The agent never receives it; see
  [Scoring v1, "Domain-shift ladder"](../scoring.md#domain-shift-ladder).
- **Scorecard.** When the trace holds a v0.2 message, `manifest.trace.sai_wm` records whether
  SAI-WM is met and the run writes Scorecard v1.1 (v0 Scorecards omit it). `pg trace verify`
  recomputes it and reports `wm-mismatch` if it differs. Runs whose traces stay v0.1 write
  exactly what they did before.

## Not covered yet

- How predictions and uncertainty are scored (calibration under shift,
  [ADR-0013](../adr/0013-adaptation-metric-family.md)) is [TBD].
- A self-reported uncertainty can be wrong or gamed; SAI-WM checks that it is reported, not that
  it is honest.

## SDKs

- Python: `TraceRecorder(..., sai_version="0.2")` and `append(..., world_model=..., escalation_flag=..., shift_context=...)`; `provingground.sai.validate_envelope`, `validate_world_model`, `sanitize_agent_extension`.
- TypeScript (`sdk/ts`): `AppendOptions.worldModel`, `escalationFlag`, `shiftContext` (refused
  on `action`/`tool_call` with `PlacementError`), `TraceOptions.saiVersion`, generated types
  `SAIV02Message`, `WorldModel`, `ShiftContext`.
