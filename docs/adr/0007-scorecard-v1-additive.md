# ADR-0007: Scorecard v1 is additive; v0 stays verifiable

- Status: proposed
- Date: 2026-12-03

## Context
Scorecard v0 Scorecards exist and are signed. Breaking them would orphan existing evidence.

## Decision
1. Scorecard v1 only adds optional fields to v0 and carries its own schema version.
2. v0 Scorecards keep validating against the v0 schema and keep verifying (JCS + signature).
3. Verifiers select the schema by the declared version.

## Consequences
- Both schemas ship side by side in `schema/`.
- Removing or changing the meaning of a v0 field requires a new major schema, not v1.
