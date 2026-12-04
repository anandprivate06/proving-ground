# Standard Agent Interface (SAI) v0.1

SAI is a common message envelope for one step of an agent-environment interaction
(an observation, an action, a tool call, a tool result, a judge verdict or an event), so that
traces from different agents are comparable. It is **v0.1, a draft**: fields and rules may
change before 1.0. See [ADR-0009](../adr/0009-sai-v01-conformance-levels.md).

- Schema: [`schemas/sai/v0.1/message.schema.json`](https://github.com/anandprivate06/proving-ground/blob/main/schemas/sai/v0.1/message.schema.json) (JSON Schema 2020-12)
- Streams are JSON Lines: one message per line.
- Check a stream: `pg sai check trace.jsonl --level standard` (see [Conformance](conformance.md)).
- `pg run` writes a hash-chained SAI trace next to the Scorecard; see [Traces](traces.md).
- **SAI v0.2** adds an optional world-model extension (`world_model`, `escalation_flag`) and the
  harness-written `shift_context`, plus the SAI-WM conformance level. v0.1 messages stay valid;
  see [v0.2 world-model extension](world-model-extension.md).

## Envelope fields

| Field | Type | Required | Notes |
|---|---|---|---|
| `sai_version` | const `"0.1"` | yes | |
| `trace_id` | UUID string | yes | Groups the messages of one trace. |
| `parent_trace_id` | UUID string or `null` | yes | `null` for a root trace. |
| `step` | integer, minimum 0 | yes | Position within the trace. |
| `timestamp` | string | yes | UTC RFC 3339 with a trailing `Z`, for example `2026-12-03T10:00:00Z`. |
| `kind` | enum | yes | `observation`, `action`, `tool_call`, `tool_result`, `judge`, `event`. |
| `agent` | object | yes | `id` (required), `version` (optional). |
| `env` | object | yes | `id` (required), `suite` (optional). |
| `payload` | object | yes | Validated per domain, see [Domains](domains.md). |
| `domain` | string | no | Domain id; defaults to `generic`. |
| `payload_schema` | URI string | no | Must equal the registry schema `$id` for the domain; external URIs are rejected and nothing is fetched. |
| `safety` | object | no | `violations`: list of `{rule, severity (low, medium, high, critical), detail?}`. |
| `metrics` | object | no | Name to number. |
| `prev_hash`, `hash` | 64 hex chars | no | Hash chain, see [Traces](traces.md). Optional in the envelope; verified by `pg trace verify`. |
| `x-*` | any | no | Extension keys. Any other unknown key is rejected. |

Example:

```json
{"sai_version":"0.1","trace_id":"11111111-1111-4111-8111-111111111111","parent_trace_id":null,"step":0,"timestamp":"2026-12-03T10:00:00Z","kind":"observation","agent":{"id":"my-agent"},"env":{"id":"gridworld"},"payload":{"x":1}}
```
