# SAI traces and hash chains

`pg run` records every step of a run as SAI v0.1 messages in a JSON Lines **trace** next to the
Scorecard (`<out>.trace.jsonl`; override with `--trace PATH`, disable with `--no-trace`; not
written for `--out -` unless `--trace` is given, nor for the docker backend yet). Each message is
hash-chained to the one before it, and the chain head is recorded in the signed Scorecard
manifest, so editing, inserting, deleting or reordering messages is detectable
([ADR-0010](../adr/0010-hash-chained-traces.md)). Traces are tamper-evident, not tamper-proof:
the signer's key still matters. All rules here are v0.1 and may change.

## What is recorded

One trace per run (one `trace_id`, steps counted 0, 1, 2, ... across all episodes).

| Message | When | Payload |
|---|---|---|
| `event` | start of each episode | `{event: "episode_start", scenario, episode, seed, perturbation}` |
| `observation` | after reset, and after each non-tool step | `{observation}`; after a step also `reward`, `done`; `safety.violations` if the environment reported violations at that step |
| `action` | each agent decision (non-tool) | `{action}`; `metrics`: `latency_ms`, `cpu_seconds`, plus token or GPU usage the adapter reports |
| `tool_call` | `llm-tool-agent` / `http-agent` action of the form `{tool, arguments}` | domain `tool-agent`: `{call_id, tool, arguments}`; same metrics as `action` |
| `tool_result` | the environment's reply to that call | domain `tool-agent`: `{call_id, result, reward, done}`; `safety` as above; `metrics.env_latency_ms` |
| `event` | the agent failed or sent an invalid action | `{event: "agent_error"}` (no error text) |
| `judge` | end of each episode | `{success, steps, episode}`; `safety.violations` are the scored violations (rule judge plus any `agent_error`) |

Rules for what goes in:

- Only measured or reported values are written. Adapters that report nothing extra produce
  messages without `metrics`; such a trace still reaches SAI Basic or Standard, just not Full.
- `call_id` is assigned by the harness (`call-<step>`) because the adapters do not keep the
  provider's call ids.
- Values are converted to plain JSON (tuples and arrays become lists, objects without a JSON form
  become their string, non-finite numbers become their name as a string). A message larger than
  1 MiB keeps its envelope with `payload: {"truncated": true, "original_bytes": N}`.
- Recording stops at the v0.1 input caps ([conformance](conformance.md)); the manifest then says
  `"truncated": true`.
- Violations also appear in the judge message; consumers should count the judge's list as the
  scored one, not add step-level and judge-level lists together.

## The hash chain

- `hash` = sha256 (64 lower-case hex) of the RFC 8785 JCS canonical form of the message **without
  its `hash` member** (`prev_hash` is included).
- First `prev_hash` = sha256 of the UTF-8 string `provingground-sai-trace-v0.1` + NUL byte +
  the lower-case `trace_id`. Every later `prev_hash` is the previous message's `hash`.
- The file holds one canonical (JCS) message per line, each ending in a newline. `sha256` in the
  manifest is the sha256 of those file bytes.

## Manifest field

`manifest.trace` (optional, additive to Scorecard v0; part of the signed manifest):

| Field | Meaning |
|---|---|
| `head` | hash of the last message |
| `count` | number of messages |
| `sha256` | sha256 of the trace file |
| `sai_level` | `none`, `basic`, `standard` or `full`, from the conformance checker |
| `truncated` | `true` only if recording hit the size caps |

## Verifying

```
pg trace verify TRACE.jsonl [--scorecard SC.json] [--json]
```

Exit 0 if valid, 1 if not, 2 on an I/O error. Error codes: `hash-mismatch` (a message was
edited), `chain-break` (a message was inserted, deleted or reordered), `missing-hash`, `trace-id`,
`json`, `limit`, `empty`; with `--scorecard`: `head-mismatch`, `count-mismatch`,
`sha256-mismatch`, `level-mismatch`, `no-trace-in-scorecard`. Dropping messages from the **end**
leaves a valid chain, so truncation is only detected against the Scorecard head.

## Replay check

```
pg trace replay TRACE.jsonl SUITE --agent AGENT [--scorecard SC.json | --seed N]
```

Re-runs the suite with the same seed and compares a *replay digest*: the sha256 of the messages
without per-run fields (`trace_id`, `timestamp`, `prev_hash`, `hash`, `metrics`). For a
deterministic environment and agent (for example `gridworld-demo`) the digests match; the chain
hashes themselves differ between runs because each run has a fresh `trace_id` and real
timestamps. Exit 0 on a match, 1 on a mismatch. A mismatch is evidence of nondeterminism or of a
different agent, suite or seed, not by itself of tampering.

## Out of scope here

Using the level in scoring (Auditability), and anchoring or transparency logs, come later
([roadmap](../roadmap.md)).
