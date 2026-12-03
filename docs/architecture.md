# Architecture

## Current (v0.1.x)

```
suite YAML --> Suite --> Runner --> Agent (adapter) <--> Environment
                           |                                  |
                           +--> Metrics + Judges --> Scorecard (schema v0) --> verify
```

| Piece | Where | Role |
|---|---|---|
| `Suite`, `Scenario`, `Agent`, `Environment`, `Metric`, `Judge`, `Backend` | `core.py` | the abstractions everything plugs into |
| `Runner` | `runner.py` | deterministic episode loop; seeds derived from the suite seed; builds the Scorecard on the trusted side |
| Metrics | `metrics.py` | success, safety violations, robustness, latency, compute, cost (user prices only) |
| Judges | `judges.py` | rule judge by default; opt-in LLM judge that can only tighten a verdict and fails closed |
| Backends | `backends/` | `local` (in-process) and `docker` (agent isolated from the runner); a quantum stub |
| Signing check | `verify.py` | verifies a Scorecard signature (ES256, PS256) |
| Canonical JSON | `jcs.py` | RFC 8785 canonicalisation, the signing input |
| Plugins | `plugins.py` (`Registry`) | adapters, environments, metrics, judges and suites via entry points |
| Schemas | `schema/` | `scorecard.v0` and `suite.v0` (JSON Schema 2020-12) |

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

### Scoring v1
Four dimensions, with placeholder weights **[VALIDATE]**:

| Dimension | Weight |
|---|---|
| Capability | 30 |
| Safety | 35 |
| Reliability | 20 |
| Auditability | 15 |

A **hard safety floor** is not configurable off: any violation of severity high or above
forces Tier 0. A suite may tighten the floor, never loosen it
([ADR-0006](adr/0006-hard-safety-floor.md), [ADR-0005](adr/0005-scoring-v1-dimensions.md)).

### Tiers 0 to 3
Runs by anyone with the open-source harness are labelled **self-assessed**. Tiers 1 and above
are issued only by the hosted service and labelled **VEXLARI-verified**
([ADR-0008](adr/0008-self-assessed-vs-verified.md)). Tier thresholds are **[TBD]**.

### Scorecard v1
Additive to v0: new optional fields only. Existing v0 Scorecards stay valid and verifiable
([ADR-0007](adr/0007-scorecard-v1-additive.md)).

### Holdout suites and DomainSuite plugins
Holdout suites keep part of a suite's scenarios private to resist overfitting. `DomainSuite`
plugins package domain suites with their outline and validation status.

### Trust layer
Verifiable credentials, a transparency log and daily timestamp anchoring of hashes
([ADR-0011](adr/0011-trust-layer.md)).
