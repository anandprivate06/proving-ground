# Status

| Phase | State |
|---|---|
| 1. Discovery & ADRs | **Done** (founder approvals recorded 2026-12-02) |
| 2. OSS core | **Done except release** (2026-12-02): core + 3 starter suites merged (#7, #8); v0.1.0 to TestPyPI/PyPI waits on the Trusted Publisher name fix |
| 3. Cloud foundation | not started |
| 4. Cloud product | not started |
| 5. Trust layer | not started |
| 6. Launch kit | not started |

## Phase 2 core: what exists
- Suite schema v0 + loader; deterministic runner; Scorecards validate against schema v0.
- Adapters: gymnasium-policy, http-agent, llm-tool-agent; plugin entry points.
- Envs: gridworld (built in); Gymnasium / MuJoCo / PyBullet extras (lazy); Isaac Lab future.
- Metrics: success, safety violations, robustness, latency, compute, cost (user prices only).
- Judges: rule (default); LLM judge opt-in, schema-validated, tighten-only.
- Backends: local; docker (agent isolated from runner); remote interface; quantum stub.
- CLI: run, validate, report, suites list, plugins list, verify (JCS + ES256/RS256/PS256).
- Docs site, community files, CI (3.12/3.13), release workflow, OpenSSF Scorecard.

## Waiting on the founder
- Configure Trusted Publishers on TestPyPI and PyPI for `vexlari-proving-ground`
  (workflow `release.yml`, environments `testpypi` / `pypi`) and create those GitHub
  environments; see `docs/releasing.md`. Then tag `v0.1.0` when ready.
- Optional: enable GitHub private vulnerability reporting and branch protection on `main`.
