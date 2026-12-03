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

## Consequences
- Weights may change before v0.2.0; a change needs a superseding ADR.
- Scoring version is recorded in the Scorecard.
