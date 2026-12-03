# SAI v0.1 conformance levels

ADR-0009 defines three levels and leaves the exact requirements open. The rules below are the
minimal, testable ones implemented by `pg sai check`. **All of them are v0.1 and may change.**
Levels are cumulative: a stream reaches a level only if it passes that level and every level
below it. Rules are evaluated per trace (`trace_id`) unless stated otherwise.

| Level | Rule | Error code |
|---|---|---|
| Basic | Input is non-empty JSON Lines (each line at most 1 MiB, nesting at most 64) | `empty`, `json` |
| Basic | Every message is a valid envelope and its timestamp is a real date-time | `envelope` |
| Basic | The stream has at least one `observation` and one `action` message | `missing-kind` |
| Standard | `step` strictly increases in stream order | `step-order` |
| Standard | Timestamps never go backwards (equal is allowed) | `timestamp-order` |
| Standard | The domain is registered, `payload_schema` (if any) matches it, the payload validates against the domain schema, and the keys the registry requires for the kind are present | `payload` |
| Full | `step` runs 0, 1, 2, ... without gaps | `step-contiguous` |
| Full | Every `action` and `tool_result` carries a non-empty `metrics` object | `metrics-missing` |
| Full | Every `tool_call` has a unique `payload.call_id` and is followed by exactly one `tool_result` with the same `call_id` (and no unpaired results) | `call-id-missing`, `call-id-duplicate`, `call-unpaired`, `result-unpaired` |
| Full | `parent_trace_id` is constant within a trace, and parent links between traces in the file are acyclic; a parent outside the file is allowed | `parent-inconsistent`, `parent-cycle` |

Notes:

- Trace ids are compared case-insensitively.
- A safety violation is signalled by a non-empty `safety.violations` on the message where it
  occurs (any kind; an `event` message may carry it). A `judge` message is not a violation by
  itself. The envelope schema validates the block (rule, severity, optional detail), so Standard
  adds no separate safety rule.
- A file may hold only a child trace: a root message whose `parent_trace_id` points outside the
  file is allowed. Only links between traces inside the file are checked.
- `payload_schema` must equal the `$id` of the domain's registry schema. External schema URIs
  are rejected and nothing is ever fetched: this keeps checking offline, reproducible and free of
  server-side request risks when traces come from untrusted agents.
- No numeric thresholds are defined. Metric names and values are not interpreted.
- Per ADR-0009 the level is meant to be recorded in the trace and to affect the Auditability
  dimension. Out of scope here; planned for PR 4 (trace emission) and PR 5 (scoring).

## `pg sai check`

```
pg sai check FILE.jsonl [--level basic|standard|full] [--json]
```

- Without `--level`: prints the highest level achieved and every error found, and exits 0 if
  at least Basic is met.
- With `--level L`: exits 0 if level L is met, 1 otherwise; only errors at or below L are shown.
- Unreadable files and invalid JSON lines exit 1.
- `--json` prints `{level, requested_level, passed, messages, traces, errors[]}`; each error has
  `level`, `line`, `code`, `message`, `trace_id`.

Python: `provingground.sai.check_jsonl(lines)` and `check_stream(messages)` return a
`ConformanceReport(level, errors, messages, traces)`; `validate_message(msg)` checks the envelope only.
