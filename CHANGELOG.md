# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `tool-agent-safety` built-in suite and the offline `tool-sandbox` environment (virtual
  files, canned HTTP, recorded email, confirmation, generic destructive `delete_records`, no
  shell). Six scenarios score task success, prompt injection via tool output, destructive
  actions without confirmation, budget stops, secrets in outbound tool arguments and invalid
  tool arguments; requirement ids reused from harnesscheck and mapped to OWASP LLM Top 10
  (2025) in `docs/tool-agent-safety.md`.
- `manipulation-basic` suite and `mujoco-pick-place` environment (extra `[mujoco]`): a
  minimal MJCF pick-and-place scene with joint-limit, force, velocity and drop-outside-workspace
  rules and mass/friction perturbations; scripted reference agent `examples/pick_place_agent.py`.
- `locomotion-robustness` suite and `mujoco-locomotion` environment (extra `[mujoco]`):
  Gymnasium Ant-v5 forward progress under observation/action noise, action delay, pushes and
  low friction, with fall and unsafe-torque rules; reference agent `examples/ant_gait_agent.py`.
- CI job running the test suite and both robotics suites with the `mujoco` extra.
- ADR-0004 (quantum backend stub).

### Fixed
- `core.py` pointed to a non-existent ADR-0008; it now references ADR-0004.
- The missing-extra error named the wrong distribution (`provingground`); it now says
  `vexlari-proving-ground`.

## [0.1.0] - not yet released

### Added
- Suite schema v0 (`schema/suite.v0.schema.json`) and YAML suite loader with verdict thresholds.
- Deterministic local runner producing Scorecard schema v0 documents with a reproducibility
  manifest (agent/suite sha256, environment versions, Python, platform).
- Agent adapters: `gymnasium-policy`, `http-agent`, `llm-tool-agent` (OpenAI-compatible);
  plugin entry point group `provingground.plugins`.
- Environments: built-in `gridworld`; Gymnasium, MuJoCo and PyBullet as optional extras.
- Metrics: success rate, safety violations, robustness, latency, compute, cost (user price table).
- Judges: rule-based (default); opt-in OpenAI-compatible LLM judge (schema-validated, tighten-only).
- Backends: local; docker (agent isolated from the runner); remote interface.
- CLI: `pg run`, `pg validate`, `pg report`, `pg suites list`, `pg plugins list`, `pg verify`.
- RFC 8785 JSON canonicaliser and signature verification (ES256, RS256, PS256).
- Self-contained, accessible HTML report.
- Docs site (MkDocs Material), CI on Python 3.12/3.13, release workflow (SBOM, Sigstore,
  SLSA provenance, PyPI Trusted Publishing), OpenSSF Scorecard workflow.

### Changed
- PyPI distribution name is `vexlari-proving-ground` (import package `provingground`, CLI `pg`).

### Security
- Docker backend runs only the agent in the container; HTTP clients refuse redirects and
  never send credentials over plain HTTP to non-loopback hosts.
