# Roadmap

Status is tracked in [STATUS.md](https://github.com/anandprivate06/proving-ground/blob/main/STATUS.md).
Dates are targets, not commitments. Items marked **[VALIDATE]** need expert review before they
are presented as anything more than a draft.

Current release: **v0.4.3** (published 10 Dec 2026). Updated 10 Dec 2026.

| Stage | Scope | Status |
|---|---|---|
| R0 | Harness core | Done (v0.1.x) |
| R1 | SAI v0.1 + hash-chained traces | Done |
| R2 | Scoring v1 + tiers | Done (v0.2.0) |
| R3 | Pick-and-place battery + shift ladder | Done (shift ladder v0.4.0) |
| R3.5 | Adaptation metrics + SAI v0.2 (SAI-WM) + toy world-model agent + humanoid-adaptation suite (v0.4.0) | Done (v0.4.0); a demo, not a validated benchmark |
| R4 | GatedRuntime backend + HardwareBridge interface + pilot playbook | HardwareBridge over ROS 2 and pilot playbook done (v0.4.0; no real-hardware validation claimed); GatedRuntime released in v0.4.1 (experimental; ADR-0021) |
| R5 | First partner pilot (S5 on partner hardware) **[VALIDATE]** | Planned |
| R6 | DomainSuite outlines (finance, education, power) | Stay outline-only |
| R7 | Trust layer | Signing + transparency log + public witness done; Bitcoin anchoring optional, off by default |
| R8 | Ecosystem / standard | Needs a robotics-safety advisor first |

Planned workstreams outside the R-numbering:

- **Real-to-sim** (year-1 product): import a customer's robot and scene into the harness
  ([ADR-0017](adr/0017-real-to-sim-scene-import.md)). First slice shipped in v0.4.0 (scene interface, MJCF/URDF import, mock reconstructor; no real reconstruction tool integrated).
- **India scenario pack** **[VALIDATE]**: scenarios for Indian deployment settings, reviewed by
  local domain experts before any claim. Shipped in v0.4.0 as `india-pack` **[VALIDATE]**; expert review is pending.
- **Sim-to-real loop** (founder addendum, 5 Dec 2026): a system-ID calibration score from real
  actuator logs and a Scorecard diff / re-certification report across policy versions. Design in
  the [gap analysis](sim-to-real-loop.md), [ADR-0023](adr/0023-system-id-calibration-score.md) and
  [ADR-0024](adr/0024-scorecard-diff-recertification-report.md) (Proposed); evidence, not certification.
  Status (10 Dec 2026): `pg sysid` ([system-ID](system-id.md)) and `pg recert` ([re-certification](recert.md))
  are merged on `main` after v0.4.2 and are released in v0.4.3.

Scorecards and tiers are evidence, not legal certification.

## Previous roadmap (superseded 4 Dec 2026)

Kept for history; the table above replaces it.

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

Note (issue #58): stage numbers in this superseded table are the **old** numbering. Its R4
row (`DomainSuite`, domain outlines, holdout suites) was released in v0.3.0; it is not the
current R4 (GatedRuntime, HardwareBridge and pilot playbook) in the table above.

## Notes
- R5 to R8 are ordered by intent; their sequence may change.
- Tiers 1 and above exist only through the hosted service; open-source runs are
  self-assessed ([ADR-0008](adr/0008-self-assessed-vs-verified.md)).
- Only hashes are anchored; no agent data is placed on a public ledger.
