# Decisions log

| Date | Decision | Where |
|---|---|---|
| 2026-12-02 | Scorecard schema v0 (draft, JSON Schema 2020-12); signature over RFC 8785 canonical JSON | `schema/`, ADR-0001 |
| 2026-12-02 | The tool-agent-safety suite reuses the requirement model of the existing open-source `harnesscheck` (Apache-2.0, same author) rather than duplicating it | ADR-0002 |
| 2026-12-02 | Founder approvals: GitHub owner = personal account `anandprivate06`; Azure plan approved; region canadacentral; edge = **Cloudflare proxy + WAF in front of Container Apps custom domains** (no Azure Front Door); budget caps dev CAD 60 / prod CAD 250 per month (alerts at 50/80/100%) | cloud ADR-0001, ADR-0005, COST_TABLE |
| 2026-12-02 | Phase 2 core: suite schema v0, deterministic runner, rule judge default / LLM judge opt-in and tighten-only, docker backend isolates the agent from the runner; Scorecard schema unchanged (0.1.0) | ADR-0003 |
| 2026-12-02 | PyPI distribution name `vexlari-proving-ground` (`provingground` is taken by an unrelated project and `proving-ground` normalises to it); import package `provingground` and CLI `pg` unchanged | ADR-0003, `pyproject.toml` |
| 2026-12-04 | Proposed (not decided): Shift ladder | ADR-0012 |
| 2026-12-04 | Proposed (not decided): Adaptation metrics | ADR-0013 |
| 2026-12-04 | Proposed (not decided): SAI v0.2 world-model extension | ADR-0014 |
| 2026-12-04 | Proposed (not decided): WorldModelAgent | ADR-0015 |
| 2026-12-04 | Proposed (not decided): Embodiment manifest | ADR-0016 |
| 2026-12-04 | Proposed (not decided): Real-to-sim import | ADR-0017 |
| 2026-12-04 | Proposed (not decided): Humanoid environments | ADR-0018 |
| 2026-12-04 | Proposed (not decided): External world-model platforms | ADR-0019 |
| 2026-12-04 | Proposed (not decided): HardwareBridge over ROS 2 | ADR-0020 |
| 2026-12-04 | Proposed (not decided): Gated runtime | ADR-0021 |
| 2026-12-04 | Proposed (not decided): Optional anchoring | ADR-0022 |
| 2026-12-04 | Implemented for v0.4.0 (ADR still proposed): domain-shift ladder S0 to S5 (suite v1.1 `shift_ladder`, paired seeds, harness-only `shift_context`, S5 opt-in only); per-level results recorded as evidence, not scored yet [TBD] | ADR-0012, docs/scoring.md |
| 2026-12-04 | Implemented for v0.4.0 (ADR still proposed): SAI v0.2 world-model extension (`world_model`, `escalation_flag`, harness-only `shift_context`) and the SAI-WM conformance level; v0.1 unchanged | ADR-0014, docs/sai/world-model-extension.md |
| 2026-12-05 | Proposed (not decided): System-ID calibration score (actuator log v0, first-order fit with dead time and Coulomb friction, over-wide range flag, separate hashed report; Scorecard 1.1.0 untouched) | ADR-0023 |
| 2026-12-05 | Proposed (not decided): Scorecard diff / re-certification report (comparability rule, per-dimension and per-level deltas, separate report) | ADR-0024 |
| 2026-12-05 | Proposed (not decided): reference robot candidate Microduck; licence check done, mock reference policy until the mesh licence, weights licence and trademark questions are cleared [verify] | ADR-0025 |
| 2026-12-05 | Proposed (not decided): alternative open reference robots; recommend a spike on Booster T1 (Apache-2.0), fallback Berkeley Humanoid Lite, then Unitree G1; open points [verify] | ADR-0026 |
| 2026-12-07 | Proposed (not decided): tool-agent-safety v2 battery as a new built-in suite (v1 unchanged); opt-in tool-sandbox checks; audit-trail completeness as a trace check (`pg trace audit`); all new severities and limits [VALIDATE] | ADR-0027 |
| 2026-12-07 | PyPI distribution renamed to `axtrue-proving-ground`; `vexlari-proving-ground` stays as a code-free alias; import package `provingground` and CLI `pg` unchanged | ADR-0029 |
