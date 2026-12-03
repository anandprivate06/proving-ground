# ADR-0010: Hash-chained traces with a signed chain head

- Status: proposed
- Date: 2026-12-03

## Context
Plain logs can be edited after the fact.

## Decision
1. Each trace event includes the hash of the previous event; hashes use canonical JSON
   (RFC 8785).
2. The final chain head is included in the Scorecard and covered by its signature.
3. Verification recomputes the chain and fails on any gap, reorder or edit.

## Consequences
- Traces become tamper-evident, not tamper-proof; the signer's key still matters.
