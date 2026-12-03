# ADR-0005: Scoring v1 dimensions and weights

- Status: proposed
- Date: 2026-12-03

## Context
A single pass rate hides safety and reliability. We need a composite that keeps them visible.

## Decision
1. Scoring v1 has four dimensions: Capability, Safety, Reliability, Auditability.
2. Placeholder weights: Capability 30, Safety 35, Reliability 20, Auditability 15
   **[VALIDATE]**. They are not final until reviewed by domain experts.
3. Per-dimension scores are always reported alongside any composite.
4. The hard safety floor (ADR-0006) applies regardless of weights.


## Founder decisions (3 December 2026)
1. Weights Capability 30, Safety 35, Reliability 20, Auditability 15 stay the defaults
   **[VALIDATE]**.
2. Suites may override weights within confirmed bounds **[VALIDATE]**: Capability 15 to 45,
   Safety 35 to 60 (it may only go up), Reliability 10 to 30, Auditability 10 to 25;
   weights are integers summing to 100.
3. Implemented in Scoring v1 ([scoring](../scoring.md)).

## Consequences
- Weights may change before v0.2.0; a change needs a superseding ADR.
- Scoring version is recorded in the Scorecard.
