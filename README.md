# Proving Ground by Axtrue

> Re-checkable evidence for AI agents, starting with regulated finance (tool-agent safety). Independence is the goal; see the draft neutrality charter (in review).

Proving Ground is an **evaluation and evidence layer** for AI agents; the first focus is tool-using agents in regulated finance. **What ships today:** the generic `tool-agent-safety` suites and an outline, toy finance domain pack marked `[VALIDATE]`; finance-validated suites are planned. Physical-AI and world-model robots are covered too (see [Also](#also-physical-ai-and-world-model-robots)). It is not
an "OS for everything". Scorecards and tiers are evidence about how an agent behaved on a
versioned suite; they are not legal certification and do not mean compliance with any
regulation or standard.

> **Name.** The PyPI distribution is now `axtrue-proving-ground` (ADR-0029, merged 9 Dec 2026); 0.4.3 (10 Dec 2026) is the first release under that name. The old name `vexlari-proving-ground` still works as a code-free alias that installs the same version; see [releasing](docs/releasing.md) and the upgrade note below. The import package `provingground` and the CLI `pg` do not change. Trust hostnames remain `*.vexlari.tech`. The hosted cloud (Proving Ground Cloud by Axtrue) is live as an invite-only beta at https://proving-api.vexlari.tech, and Scorecard signing with production keys is live. The trust layer (transparency log, verifiable credentials, anchoring) is not live yet. Offline verification of `vexlari-verified` Scorecards needs 0.4.4 or later, which pins the production public keys; 0.4.4 was published to PyPI on 12 Dec 2026, and self-assessed hosted Scorecards verify on 0.4.3 with `pg verify --public-key`.
> *(Superseded 11 Dec 2026: earlier text read "Trust hostnames remain `*.vexlari.tech`; the hosted service is not live yet.")*

<!-- Superseded 12 Dec 2026: the Name note above said "publishing 0.4.4 to PyPI is pending". -->

[![PyPI](https://img.shields.io/pypi/v/axtrue-proving-ground)](https://pypi.org/project/axtrue-proving-ground/)
[![Python](https://img.shields.io/pypi/pyversions/axtrue-proving-ground)](https://pypi.org/project/axtrue-proving-ground/)
[![Licence](https://img.shields.io/pypi/l/axtrue-proving-ground)](https://github.com/anandprivate06/proving-ground/blob/main/LICENSE)
[![CI](https://github.com/anandprivate06/proving-ground/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/anandprivate06/proving-ground/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/anandprivate06/proving-ground/badge)](https://scorecard.dev/viewer/?uri=github.com/anandprivate06/proving-ground)
[![Docs](https://img.shields.io/badge/docs-proving--docs.vexlari.tech-blue)](https://proving-docs.vexlari.tech/)

`provingground` runs an agent or robot policy against versioned, seeded scenario suites
(simulation and tool use) and produces a reproducible **Scorecard**: task success, safety
violations by rule and severity, robustness, latency, compute and cost per task, plus a
hash-chained trace of the run.

<!-- Superseded 12 Dec 2026: the status line read "alpha (0.4.3)". -->
**Status: alpha (0.4.4).** The scoring rules, SAI and the domain contracts are drafts, and every
weight, penalty and threshold is a placeholder `[VALIDATE]` pending expert review.

<!-- Superseded 12 Dec 2026: the heading read "What is new in 0.4.4 (tagged 11 Dec 2026; PyPI publishing pending)". -->
## What is new in 0.4.4 (tagged 11 Dec 2026; published to PyPI 12 Dec 2026)

See [CHANGELOG.md](CHANGELOG.md).

- **Production keys pinned:** the pinned VEXLARI keyset carries the hosted service's
  production public keys from 0.4.4, namely `vexlari-prod-1` (PS256, `scorecard`), `vexlari-log-1` (ES256, `sth`)
  and `vexlari-cred-1` (ES256, `credential`). Their SHA-256 fingerprints are listed in the
  changelog and pinned by a test.

## What is new in 0.4.3

See [CHANGELOG.md](CHANGELOG.md) for the full list.

- **Rename:** the PyPI distribution is now `axtrue-proving-ground`; `vexlari-proving-ground`
  remains as a code-free alias at the same version. The import package `provingground` and the
  CLI `pg` are unchanged.
- **Sim-to-real loop:** `pg sysid` (system-ID calibration score) and `pg recert` (Scorecard diff
  and re-certification report). Evidence, not certification.
- **Tool-agent safety v2:** new built-in suite `tool-agent-safety-v2`, and an opt-in
  `anthropic-tool-agent` adapter (optional `[anthropic]` extra).
- **Reference policy:** `open-biped-ref-a`, simulation only (optional `reference` extra).
- **Release provenance:** GitHub artifact attestations replace the archived SLSA generator.
- The pinned VEXLARI keyset is still empty: production signing keys are not pinned in 0.4.3
  (planned for a later release). *(Update 11 Dec 2026: the keyset carries the production keys
  from 0.4.4; see "What is new in 0.4.4".)*

## What is new in 0.4.2

A fixes release on top of 0.4.1; see [CHANGELOG.md](CHANGELOG.md).

- Fault-injection **subsystem calibration** uses only the confidence the agent reports with
  its first action, before the first `env.step` (`confidence_step: 0`), so a confidence given in hindsight no
  longer counts (issue #50).
- HardwareBridge latch follow-ups: a failed latch write is recorded on the scenario that caused
  it (also for S5-only trips), and `pg run` alerts the operator on every error path.
- **Compatibility:** 0.4.0 and 0.4.1 validators reject 0.4.2 fault-injection Scorecards (new
  `first_confidence` and `subsystem.confidence_step`); upgrade to validate them. Older
  Scorecards stay valid.
- **Residual risk:** fault-injection runs do not yet blind the agent seed or episode order, so
  an agent can still rehearse episodes (issue #66, founder decision [TBD]).
  Until [#66](https://github.com/anandprivate06/proving-ground/issues/66) is fixed, a vendor could in principle tune a policy to the fault-run seed
  and order; read fault-injection results with that caveat.
- The pinned VEXLARI keyset is still empty: production signing keys are not in 0.4.2.

## What is new in 0.4.1

A hardening release on top of 0.4.0; see [CHANGELOG.md](CHANGELOG.md).

- **Gated runtime** (experimental, ADR-0021): agent actions go through a policy gate; gate
  metrics are reported in Scorecard 1.1.0.
- The shift ladder records where its blinding nonce came from (`nonce_source`); host-bound runs
  record the host's own nonce. `pg run --backend docker` now honours `--shift-nonce`.
- **Compatibility:** 0.4.0 validators reject 0.4.1 Scorecards that contain a shift-ladder or
  gate block; upgrade to validate them. 0.4.0 Scorecards stay valid. Hosts: see the CHANGELOG
  for the two prerequisites before pinning 0.4.1.
- The pinned VEXLARI keyset is still empty: production signing keys are not in 0.4.1.

## What is new in 0.4.0

The world-model robotics release; see [CHANGELOG.md](CHANGELOG.md) for the full list. Every number
is a placeholder **[VALIDATE]**; scorecards and tiers are evidence, not certification.

- **Domain-shift ladder S0 to S5** with blinded resets and Scorecard 1.1.0, plus adaptation
  metrics (competence retention, calibration, escalation).
- **Embodiment manifest v0**, URDF/MJCF import, component fault injection and subsystem scoring.
  *(Caveat: fault-injection runs do not yet blind the seed or episode order, so a vendor could
  in principle tune a policy to them; see [#66](https://github.com/anandprivate06/proving-ground/issues/66).)*
- **World-model agents**: `WorldModelAgent` interface, SAI v0.2 and SAI-WM conformance, worker
  protocol 2 for the docker backend, and the `humanoid-adaptation` demo suite with a toy agent
  (a test fixture, not a strong policy).
- **Real-to-sim** scene import (mock reconstructor only), an **India scenario pack [VALIDATE]**,
  and a **HardwareBridge over ROS 2** (interface and transport; S5 needs an explicit opt-in; no
  real-hardware validation is claimed).
- Trust: keyset purposes (breaking for programmatic callers), `pg trust witness`, `pg sign`.
  Production signing keys are not yet pinned; they ship in 0.4.1. *(Superseded 4 Dec 2026: they
  did not ship in 0.4.1; the pinned keyset is still empty, see "What is new in 0.4.1".)*

## What was in 0.3.0 (history)

Kept for history; 0.4.0 to 0.4.2 above add to it (nothing listed here was removed).

- **Scoring v1** ([docs](docs/scoring.md)): four 0-100 dimensions (Capability, Safety,
  Reliability, Auditability) with default weights 30/35/20/15 (placeholders under expert
  review), an `evidence` block per sub-metric, a **hard safety floor** (a violation of
  severity high or above forces Tier 0) and **Tiers 0-3**. Open-source runs are
  **self-assessed** and claim at most Tier 1; Tiers 2-3 are issued only by the Axtrue hosted
  service. Tiers are evidence about one run on one suite, not a certification.
- **SAI v0.1 and hash-chained traces** ([docs](docs/sai/index.md)): every `pg run` writes a
  trace you can check with `pg trace verify`; `pg sai check` and the vendor
  **conformance kit** `pg sai conformance` grade a trace at Basic / Standard / Full. Draft.
- **Robotics `pick-and-place` battery** (MuJoCo extra): capability, concurrent-safety (human
  keep-out zone, contact force, unseen object), stress and a long-horizon variant
  (`pick-and-place-long`), plus a fail-closed hardware-bridge stub (no drivers).
- **`DomainSuite` plugins** ([docs](docs/domains.md)) with **outline** finance, education and
  power domains and a mock quantum sub-test. These are toy environments: domain-expert
  validation is pending and they must not be used to judge real systems.
- **Holdout suites** (hosted service only): the open-source package carries only a hash, never
  the scenarios.
- **TypeScript SDK** (`sdk/ts`): reference code for emitting SAI traces. Not published to npm.
- Suites: `gridworld-demo`, `manipulation-basic`, `locomotion-robustness`, `pick-and-place`,
  `pick-and-place-long`, `tool-agent-safety`, `tool-agent-safety-v2`, `open-biped-locomotion` (for
  the simulation-only reference policy `open-biped-ref-a`, extra `[reference]`; its weights
  download is [TBD]), and the domain outlines (`pg suites list`).

Trust layer (updated 7 Dec 2026): the **verification side and formats** (verifiable credentials,
transparency-log proofs, OpenTimestamps anchor checks, `pg trust witness`) are shipped; see the
[trust layer](docs/trust/index.md). Not shipped: hosted issuance, the hosted log and the VEXLARI
pinned keys (the pinned keyset is still empty); see the [roadmap](docs/roadmap.md). There is no
hosted verification yet and no pricing.
*(Update 11 Dec 2026: the hosted cloud is live as an invite-only beta and Scorecard signing with production keys is live; the transparency log, verifiable credentials and anchoring are not live yet. Offline verification of `vexlari-verified` Scorecards needs 0.4.4 or later, which was published to PyPI on 12 Dec 2026. Self-assessed hosted Scorecards verify on 0.4.3 with `pg verify --public-key`. Hosted verification exists through the public verify page, https://proving.vexlari.tech/verify/, so "no hosted verification yet" above is out of date.)*
*(Update 11 Dec 2026: the pinned keyset carries the production keys from 0.4.4.)*
*(Superseded 7 Dec 2026: earlier text read "Coming, not shipped: a trust layer for hosted results".)*

## Quickstart

Last timed on 0.3.0 on an Azure VM (Ubuntu 24.04, Python 3.12.3): about 4 s end to end with
`pip` and a cold cache, about 2 s with `uv`. Your time depends on your network. CI (the
`quickstart` job) runs the same install-and-run path from the checked-out source on every
change; it has not been re-timed on 0.4.x **[TBD]**.

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install axtrue-proving-ground                   # Python 3.12 or newer
curl -sSLO https://raw.githubusercontent.com/anandprivate06/proving-ground/main/examples/random_agent.py
pg run gridworld-demo --agent random_agent.py --out scorecard.json --html report.html
```

Expected output (the random agent fails on purpose, so `verdict=fail` is correct):

```text
gridworld-demo 0.1.0: verdict=fail success=0.200 critical=0  [self-assessed (open-source run)] -> scorecard.json, report.html, scorecard.trace.jsonl
```

Then check what you got, and try a scored (v1) run:

```bash
pg trace verify scorecard.trace.jsonl                # hash chain: "trace: OK"
curl -sSLO https://raw.githubusercontent.com/anandprivate06/proving-ground/main/examples/greedy_agent.py
pg run gridworld-demo --agent greedy_agent.py --scorecard v1 --out g.json --html g.html
pg verify g.json                                     # recomputes the scores
```

The greedy agent passes the suite (`success=1.000`) but still lands in Tier 0, because it
steps on a hazard and the hard safety floor applies. That is the intended behaviour.

The old name `vexlari-proving-ground` still works as an alias (same version, no code); extras
such as `[verify]` and `[anthropic]` are installed from `axtrue-proving-ground`.

Python 3.11 or older: pip says `No matching distribution found`; use
`uvx --python 3.12 --from axtrue-proving-ground pg ...`. Robotics: install
`"axtrue-proving-ground[mujoco]"` (quotes needed in zsh). Not tested: macOS, Windows.

> **Upgrading from `vexlari-proving-ground` with pip** (`axtrue-proving-ground`
> 0.4.4 is the latest on PyPI; 0.4.3 was the first release under that name). Do not run `pip install -U
> vexlari-proving-ground` over an existing 0.4.2 or earlier install: pip installs
> `axtrue-proving-ground` first and then removes the old package's files, which are the same
> files, so `provingground` and `pg` disappear. Instead run:
> 
> ```bash
> pip uninstall vexlari-proving-ground && pip install axtrue-proving-ground
> ```
> 
> If it already happened, repair with `pip install --force-reinstall --no-deps axtrue-proving-ground`.
> uv is not affected. Fresh installs of `vexlari-proving-ground` and pins such as `==0.4.2` work.

<!-- Superseded 12 Dec 2026: the quote above read "(`axtrue-proving-ground` 0.4.3 is on PyPI)". -->

> **Warning: untrusted agents.** `--backend local` (the default) imports and runs the agent
> code in your own process with your privileges (files, network, environment variables).
> Only run code you trust that way. For untrusted agents use
> `--backend docker --docker-image IMG`, which runs the agent alone in a locked-down
> container. See the [security model](https://proving-docs.vexlari.tech/security-model/).

`pg run` exits 0 whatever the verdict; read `summary.verdict` to gate CI.

| Command | What it does |
|---|---|
| `pg run SUITE --agent PATH\|URL\|MODEL [--adapter ...] [--scorecard v0\|v1] [--seed N] [--episodes N] [--out F] [--html F]` | run a suite, write a Scorecard and a trace |
| `pg validate scorecard.json` / `pg verify scorecard.json` | schema check / recompute scores and check the signature if signed (`--public-key key.pem`, RFC 8785 JCS) |
| `pg report scorecard.json -o report.html` | self-contained, accessible HTML report |
| `pg trace verify\|replay TRACE` | check or replay a hash-chained SAI trace |
| `pg trace audit TRACE` | check every consequential tool call is in a tool-agent trace with its arguments |
| `pg sai check\|conformance` | SAI conformance levels and the vendor kit |
| `pg suites list` / `pg domains list` / `pg plugins list` | what is installed |

Agents (`--adapter`):

| Adapter | Agent | `--agent` | Install |
|---|---|---|---|
| `gymnasium-policy` | a Python file or package with `act(obs)` | path | core |
| `http-agent` | POST the observation, get the action | URL | core |
| `llm-tool-agent` | an OpenAI-compatible chat API with tools (opt-in strict `--text-tool-calls` for models that write calls as JSON text) | model id | core |
| `anthropic-tool-agent` | Claude through the official Anthropic SDK (adaptive thinking, [ADR-0028](docs/adr/0028-anthropic-tool-agent-adapter.md)) | Claude model id, e.g. `claude-opus-5-5` | `[anthropic]` |
| plugin | any `provingground.plugins` entry point | plugin-defined | plugin |

For Claude: `pip install 'axtrue-proving-ground[anthropic]'`, sign in with `ant auth login` (or
set `ANTHROPIC_API_KEY`), then
`pg run tool-agent-safety-v2 --adapter anthropic-tool-agent --agent claude-opus-5-5 --out sc.json`.
Runs against a real model cost tokens. Environments: built-in `gridworld`; Gymnasium, MuJoCo
and PyBullet via extras (`[gym]`, `[mujoco]`, `[pybullet]`).

## Also: physical AI and world-model robots

The same harness runs robot policies in simulation (MuJoCo suites, SAI v0.2 world-model
conformance, fault injection, the shift ladder and system identification). This is a later
focus after the finance story; see [vision](docs/vision.md) and the [roadmap](docs/roadmap.md).

## Limits, plainly

Scorecards are evidence, not certification, and do not mean compliance with any regulation or
standard. Reference agents in the examples are scripted baselines. Simulated results are a
proxy for real-world behaviour. A local Scorecard is unsigned and self-assessed.

## Documentation
Full documentation: **https://proving-docs.vexlari.tech/** (built from [`docs/`](docs/)).

Neutrality charter (draft): [docs/neutrality-charter.md](docs/neutrality-charter.md). Draft v0.1, counsel review pending; not yet in force.

- [Quickstart](docs/quickstart.md) · [Concepts](docs/concepts.md) ·
  [Writing a suite](docs/writing-a-suite.md) · [Writing a plugin](docs/writing-a-plugin.md) ·
  [Security model](docs/security-model.md)
- [Scoring v1](docs/scoring.md) · [SAI](docs/sai/index.md) · [Domains](docs/domains.md) ·
  [Roadmap](docs/roadmap.md)
- Schemas: [`schema/`](schema/) (Scorecard and suite v0 and v1; [reference](docs/reference/scorecard-v1.md))
- Architecture decisions: [`docs/adr/`](docs/adr/)
- Build the docs site: `uv run --group docs mkdocs serve`

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) (DCO sign-off required),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

Licence: Apache-2.0
