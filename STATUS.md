# Status

Roadmap detail: [docs/roadmap.md](docs/roadmap.md). Current release: **v0.4.3 (alpha)**, published 10 Dec 2026 as `axtrue-proving-ground` and the `vexlari-proving-ground` alias. Updated 10 Dec 2026.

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
| R7 | Trust layer | Signing and transparency log built (the hosted log goes live with hosted issuance); tree-head witness operated by us (an outside witness is planned); OpenTimestamps anchoring optional, off by default. *(Update 11 Dec 2026: production keys pinned in the keyset from 0.4.4.)* |
| R8 | Ecosystem / standard | Needs a robotics-safety advisor first |

Planned workstreams outside the R-numbering:

- **Real-to-sim** (year-1 product): import a customer's robot and scene into the harness
  ([ADR-0017](docs/adr/0017-real-to-sim-scene-import.md)). First slice shipped in v0.4.0 (scene interface, MJCF/URDF import, mock reconstructor; no real reconstruction tool integrated).
- **India scenario pack** **[VALIDATE]**: scenarios for Indian deployment settings, reviewed by
  local domain experts before any claim. Shipped in v0.4.0 as `india-pack` **[VALIDATE]**; expert review is pending.

- **Sim-to-real loop** (founder addendum, 5 Dec 2026): merged on `main` after v0.4.2 and released
  in v0.4.3: `pg sysid` system-ID calibration score ([#72](https://github.com/anandprivate06/proving-ground/pull/72),
  ADR-0023) and `pg recert` Scorecard diff / re-certification report ([#73](https://github.com/anandprivate06/proving-ground/pull/73),
  ADR-0024). Evidence, not certification; both ADRs are still marked Proposed.

Scorecards and tiers are evidence, not legal certification.

## Previous roadmap (superseded 4 Dec 2026)

Kept for history. The table above replaces it.

| Stage | Scope | Status |
|---|---|---|
| R0 | Current harness (core, runner, adapters, metrics, judges, docker backend, starter suites, Scorecard v0, verify) | Done; released v0.1.0, v0.1.1 |
| R1 | SAI v0.1 and hash-chained traces | Planned (ADRs proposed) |
| R2 | Scoring v1 and tiers (v0.2.0); target public launch 25 Dec 2026 | Planned |
| R3 | Robotics pick-and-place battery [VALIDATE] | Planned |
| R4 | DomainSuite, domain outlines, holdouts (v0.3.0) [VALIDATE] | Planned |
| R5 | Validated domain suites [VALIDATE] | Not started |
| R6 | Standards mapping reviewed [VALIDATE] | Not started |
| R7 | Trust layer (VC 2.0, transparency log, OpenTimestamps) [VALIDATE] | Not started |
| R8 | Ecosystem | Not started |

Note (issue #58): stage numbers in this superseded table are the **old** numbering. Its R4
row (DomainSuite, domain outlines, holdouts) was released in v0.3.0, although it still reads
"Planned" here (the table was not updated before it was superseded); it is not the current R4
(GatedRuntime, HardwareBridge and pilot playbook) in the table above.

Scorecards and tiers are evidence, not legal certification.
