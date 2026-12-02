# ADR-0001: Scorecard schema v0

- Status: proposed
- Date: 2026-12-02

## Context
The Scorecard is the product's unit of value (North Star: verified Scorecards per week). It must be reproducible, comparable across runs, and signable by the cloud without the OSS core depending on Azure.

## Decision
- JSON Schema 2020-12, `additionalProperties: false`, SemVer'd (`schema_version`).
- A `manifest` with sha256 of agent, suite and env packages, the seed, the container digest and the backend, so a run can be reproduced.
- Measured fields that have no meter (e.g. `energy_kwh`) are `null`, never estimated without a source; `cost.price_source` records where prices came from.
- An optional `signature` block, added only by the cloud: a signature over the RFC 8785 (JCS) canonical JSON of the document minus `signature`, with key id + verify URL. The OSS core can verify but not issue "Verified" scorecards.

## Consequences
Breaking changes before 1.0 bump the minor version. The cloud signing service (Phase 5) must canonicalise exactly as specified.
