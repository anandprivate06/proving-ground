# ADR-0022: Trust layer: Bitcoin anchoring optional and off by default

- Status: Proposed
- Date: 2026-12-04

## Context
[ADR-0011](0011-trust-layer.md) (2026-12-03) decided daily OpenTimestamps anchoring of the tree-head root in Bitcoin. Since then signing, the transparency log and the public STH witness (`pg trust witness`, daily workflow) have been built; together they already let an outsider detect log forks. Anchoring adds a notion of time that no single party controls, but it brings an LGPL optional dependency, operational work and a perception of "blockchain" that some partners dislike.

## Decision
1. The default trust layer is **signing + transparency log + public witness**. This is what customers get with no further setting.
2. **Bitcoin anchoring via OpenTimestamps is optional and off by default.** It stays implemented as the `[anchor]` extra and the verify path in `pg anchor`, and the hosted service can enable it per deployment. Only hashes are anchored; no agent data, traces or personal data go on a public chain (unchanged from ADR-0011).
3. Docs state plainly what each layer proves and what it does not. Without anchoring, the time a log entry was made rests on the log operator and the witnesses.
4. This ADR amends the daily-anchoring part of ADR-0011 and does not delete it; ADR-0011 is marked as partly superseded by a note linking here (status unchanged).
5. No cryptocurrency, token or payment feature is involved.

## Alternatives considered
- Keep anchoring mandatory: stronger timing evidence, more moving parts, and does not suit all customers.
- Remove anchoring: loses independent time evidence for those who want it.
- A different timestamp authority such as RFC 3161: possible later; not evaluated here **[verify]**.

## Consequences
- Simpler default deployment and fewer questions about blockchain.
- Customers who need independent time evidence opt in.
- The anchoring docs and `pg anchor` remain, with the "optional, off by default" status added.
