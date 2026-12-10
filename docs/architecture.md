# Architecture

## Current (core pipeline; updated 10 Dec 2026 for v0.4.3)

*(Heading previously read "Current (v0.1.x)"; superseded 7 Dec 2026. The core pipeline below is unchanged; later additions are in the pages linked from the [index](index.md).)*

```
suite YAML --> Suite --> Runner --> Agent (adapter) <--> Environment
                           |                                  |
                           +--> Metrics + Judges --> Scoring v1 --> Scorecard (v0 or v1) --> verify
```

| Piece | Where | Role |
|---|---|---|
| `Suite`, `Scenario`, `Agent`, `Environment`, `Metric`, `Judge`, `Backend` | `core.py` | the abstractions everything plugs into |
| `Runner` | `runner.py` | deterministic episode loop; seeds derived from the suite seed; builds the Scorecard on the trusted side |
| Metrics | `metrics.py` | success, safety violations, robustness, latency, compute, cost (user prices only) |
| Judges | `judges.py` | rule judge by default; opt-in LLM judge that can only tighten a verdict and fails closed |
| Backends | `backends/` | `local` (in-process) and `docker` (agent isolated from the runner); a quantum stub |
| Scoring v1 | `scoring/` | four dimensions, hard safety floor, tiers (self-assessed max 1), evidence; recomputed by `pg verify` ([scoring](scoring.md)) |
| Pinned keys | `trust/` | the VEXLARI verification keyset shipped in the package (empty until production); backs `vexlari-verified` |
| Trust layer | `trust/vc.py`, `trust/log.py`, `trust/anchor.py` | verify Scorecard credentials (VC 2.0, vc+jwt) and status lists, transparency-log proofs and OpenTimestamps anchors, offline by default ([trust layer](trust/index.md)) |
| Signing check | `verify.py` | verifies a Scorecard signature (ES256, PS256) |
| Canonical JSON | `jcs.py` | RFC 8785 canonicalisation, the signing input |
| Plugins | `plugins.py` (`Registry`) | adapters, environments, metrics, judges and suites via entry points |
| Schemas | `schema/` | `scorecard.v0`/`v1` and `suite.v0`/`v1` (JSON Schema 2020-12), selected by declared version |

See [concepts](concepts.md) and the [security model](security-model.md).

## Planned
These are design intentions, recorded in ADRs, not shipped features. Names and numbers
marked **[VALIDATE]** are placeholders pending expert review.

### SAI v0.1: a structured message schema
A common schema for the messages between an agent and its environment (observations,
actions, tool calls, results), so traces from different agents are comparable. Conformance
has three levels, Basic, Standard and Full ([ADR-0009](adr/0009-sai-v01-conformance-levels.md)).

### Hash-chained traces
Each trace event commits to the previous one, and the chain head is signed, so editing,
dropping or reordering events is detectable ([ADR-0010](adr/0010-hash-chained-traces.md)).

### Scoring v1, tiers and Scorecard v1 (implemented)
Shipped in `scoring/`; see [Scoring v1](scoring.md). Four dimensions with placeholder weights
**[VALIDATE]** (Capability 30, Safety 35, Reliability 20, Auditability 15), a hard safety
floor that is not configurable off, tiers 0 to 3 where open-source runs are **self-assessed**
and claim at most tier 1, and Scorecard v1 additive to v0. Tier thresholds are placeholders
**[VALIDATE]**. Trace-based Auditability sub-metrics read `manifest.trace` when present.

### Holdout suites and DomainSuite plugins
Holdout suites keep part of a suite's scenarios private to resist overfitting. `DomainSuite`
plugins package domain suites with their outline and validation status.

### Trust layer
Verification and formats ship now ([trust layer](trust/index.md)); issuing credentials,
running the log and daily anchoring are hosted-service work
([ADR-0011](adr/0011-trust-layer.md)).
