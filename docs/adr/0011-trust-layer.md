# ADR-0011: Trust layer: credentials, transparency log, timestamp anchoring

- Status: proposed
- Date: 2026-12-03

## Context
Verifiers need to check results without trusting a screenshot or a database.

## Decision
1. Issued results can be expressed as W3C Verifiable Credentials 2.0, with issuer identity via
   `did:web` **[VALIDATE]**.
2. Issued results are recorded in an append-only transparency log.
3. Log hashes are batched daily and timestamped with OpenTimestamps (anchored to Bitcoin)
   **[VALIDATE]**.
4. Only hashes go on-chain. No agent data, traces or personal data are ever published.

## Consequences
- Provides independent evidence of existence at a time, not of correctness.
- Not a cryptocurrency feature; no tokens are involved.
