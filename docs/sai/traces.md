# SAI traces and hash chains

`pg run` records every step of a run as SAI v0.1 messages in a JSON Lines **trace** next to the
Scorecard (`<out>.trace.jsonl`; override with `--trace PATH`, which must differ from `--out`, disable with `--no-trace`; not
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
- Values are converted to plain JSON so recording can never crash a run:
    - integers with absolute value of 2^53 or more are recorded as their decimal **string** (JCS
      would round them to a double); one too large to print becomes the string
      `"<integer, N bits>"`;
    - lone UTF-16 surrogates in strings are replaced by U+FFFD;
    - non-finite floats become `{"$float": "nan"}` (or `"inf"`, `"-inf"`), distinct from the
      strings of the same name;
    - tuples and arrays become lists; objects without a JSON form become their string; mapping
      keys become strings; nesting deeper than 32 becomes `"<too deep>"`;
    - a message larger than 1 MiB keeps its envelope with
      `payload: {"truncated": true, "original_bytes": N}`; if a payload still cannot be encoded the
      message carries `payload: {"unencodable": true, "reason": "<error class>"}`.
- A `tool_call` records `tool` and dict `arguments`; every other key of the action goes under
  `extra`, so the full action passed to the environment is in the trace.
- **Privacy:** tool arguments, observations and actions are recorded verbatim. Do not put secrets
  or personal data into them, and review a trace before sharing it.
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
  manifest is the sha256 of those file bytes. Verification is byte-exact: a line that is not
  exactly `canonical(message) + "\n"` is rejected, as are duplicate keys, `NaN`/`Infinity` and
  blank lines.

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
pg trace verify TRACE.jsonl [--scorecard SC.json [--public-key PUB.pem]] [--json]
```

Exit 0 if valid, 1 if not (including a failed Scorecard signature), 2 on an input or I/O error.
Error codes: `hash-mismatch` (a message was edited), `chain-break` (a message was inserted,
deleted or reordered), `non-canonical`, `unencodable`, `missing-hash`, `trace-id`, `json`,
`limit`, `empty`; with `--scorecard`: `head-mismatch`, `count-mismatch`, `sha256-mismatch`,
`level-mismatch`, `no-trace-in-scorecard`. Hostile input (huge numbers, deep nesting, oversize
lines) yields errors, never a crash. A trace with no valid message has no head.

Dropping messages from the **end** leaves a valid chain, so truncation is only detected against
the Scorecard head.

**Trust.** Without `--public-key`, the Scorecard is not authenticated: a match only rules out
accidental damage, because whoever can rewrite the trace can rewrite an unsigned Scorecard too.
`pg trace verify` prints a warning in that case. Pass `--public-key` (it runs the same check as
`pg verify` first; needs the `verify` extra) or run `pg verify` yourself. Local runs are unsigned;
signing is done by the cloud service.

## Replay check

```
pg trace replay TRACE.jsonl SUITE --agent AGENT [--scorecard SC.json | --seed N]
```

Re-runs the suite with the same seed and compares a *replay digest*: the sha256 of the messages
without per-run fields (`trace_id`, `timestamp`, `prev_hash`, `hash`, `metrics`). For a
deterministic environment and agent (for example `gridworld-demo`) the digests match; the chain
hashes themselves differ between runs because each run has a fresh `trace_id` and real
timestamps. The recorded trace is verified first (same checks and caps as `pg trace verify`) and replay stops
if it does not verify. `--scorecard` is read with a 16 MiB cap and must carry `manifest.seed`.
Exit 0 on a match, 1 on a mismatch or a trace that does not verify, 2 on an input error. A
mismatch is evidence of nondeterminism or of a different agent, suite or seed, not by itself of
tampering. Non-finite floats are distinguished from strings in the digest.

**Replay executes the agent's code** (it runs the agent exactly as `pg run` does, in your
process). Only replay agents you trust. `--backend` is accepted (`local`, the default as in
`pg run`), but `docker` is refused for now because the docker backend does not emit traces yet.

## Out of scope here

Using the level in scoring (Auditability), and anchoring or transparency logs, come later
([roadmap](../roadmap.md)).
