# Decisions log

| Date | Decision | Where |
|---|---|---|
| 2026-12-02 | Scorecard schema v0 (draft, JSON Schema 2020-12); signature over RFC 8785 canonical JSON | `schema/`, ADR-0001 |
| 2026-12-02 | The tool-agent-safety suite reuses the requirement model of the existing open-source `harnesscheck` (Apache-2.0, same author) rather than duplicating it | ADR-0002 |
| 2026-12-02 | Founder approvals: GitHub owner = personal account `anandprivate06`; Azure plan approved; region canadacentral; edge = **Cloudflare proxy + WAF in front of Container Apps custom domains** (no Azure Front Door); budget caps dev CAD 60 / prod CAD 250 per month (alerts at 50/80/100%) | cloud ADR-0001, ADR-0005, COST_TABLE |
| 2026-12-02 | Phase 2 core: suite schema v0, deterministic runner, rule judge default / LLM judge opt-in and tighten-only, docker backend isolates the agent from the runner; Scorecard schema unchanged (0.1.0) | ADR-0003 |
| 2026-12-02 | PyPI distribution name `vexlari-proving-ground` (`provingground` is taken by an unrelated project and `proving-ground` normalises to it); import package `provingground` and CLI `pg` unchanged | ADR-0003, `pyproject.toml` |
