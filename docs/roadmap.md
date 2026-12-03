# Roadmap

Status is tracked in [STATUS.md](https://github.com/anandprivate06/proving-ground/blob/main/STATUS.md).
Dates are targets, not commitments. Items marked **[VALIDATE]** need expert review before they
are presented as anything more than a draft.

| Stage | Scope |
|---|---|
| R0 | Current harness: core, runner, adapters, metrics, judges, docker backend, starter suites, Scorecard v0, signature verification (v0.1.x) |
| R1 | SAI v0.1 message schema and hash-chained traces |
| R2 | Scoring v1 and tiers; release v0.2.0; target public launch 25 Dec 2026 |
| R3 | Robotics pick-and-place battery **[VALIDATE]** |
| R4 | `DomainSuite` plugin type, domain outlines (finance, education, power, with a quantum sub-test) and holdout suites; v0.3.0 **[VALIDATE]** |
| R5 | Validated domain suites, reviewed by domain experts **[VALIDATE]** |
| R6 | Standards mapping reviewed by qualified people **[VALIDATE]** (see [standards map](standards-map.md)) |
| R7 | Trust layer: W3C Verifiable Credentials 2.0 with `did:web`, an append-only transparency log, daily Bitcoin anchoring of hashes via OpenTimestamps (decided 2026-12-03; part 1, verification and formats, in [trust layer](trust/index.md); issuing by the hosted service) |
| R8 | Ecosystem: third-party suites and adapters, contribution and review process |

## Notes
- R5 to R8 are ordered by intent; their sequence may change.
- Tiers 1 and above exist only through the hosted service; open-source runs are
  self-assessed ([ADR-0008](adr/0008-self-assessed-vs-verified.md)).
- Only hashes are anchored; no agent data is placed on a public ledger.
