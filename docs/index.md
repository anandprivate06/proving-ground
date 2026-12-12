# Proving Ground by Axtrue

> Re-checkable evidence for AI agents, starting with regulated finance (tool-agent safety). Independence is the goal; see the draft neutrality charter (in review).

Proving Ground is an **evaluation and evidence layer** for AI agents, starting with regulated finance. **What ships today:** the generic `tool-agent-safety` suites and an outline, toy finance domain pack marked `[VALIDATE]`; finance-validated suites are planned. Physical-AI and world-model robots come later. It is not
an "OS for everything". Scorecards and tiers are evidence about how an agent behaved on a
versioned suite; they are not legal certification and do not mean compliance with any
regulation or standard. Trust hostnames remain `*.vexlari.tech`. The hosted cloud (Proving Ground Cloud by Axtrue) is live as an invite-only beta at https://proving-api.vexlari.tech, and Scorecard signing with production keys is live. The trust layer (transparency log, verifiable credentials, anchoring) is not live yet. Offline verification of `vexlari-verified` Scorecards needs 0.4.4 or later, which pins the production public keys; 0.4.4 was published to PyPI on 12 Dec 2026, and self-assessed hosted Scorecards verify on 0.4.3 with `pg verify --public-key`. *(Superseded 11 Dec 2026: earlier text read "the hosted service is not live yet".)* *(Superseded 11 Dec 2026, second review: an earlier version of this note said that offline verification of all production-signed Scorecards needs 0.4.4; that is true only of `vexlari-verified` Scorecards.)* The PyPI package is renamed to `axtrue-proving-ground` (first release under that name: 0.4.3, 10 Dec 2026; `vexlari-proving-ground` remains as an alias); see [releasing](releasing.md).

<!-- Superseded 12 Dec 2026: the paragraph above said "publishing 0.4.4 to PyPI is pending" (and, on 11 Dec, that 0.4.3 was the latest release). -->

Proving Ground runs an agent or robot policy against **versioned, seeded scenario suites** and
writes a reproducible **Scorecard**: task success, safety violations by rule and severity,
robustness under perturbations, latency, compute and (with your own price table) cost.

- **Reproducible**: every episode seed is derived from the suite seed; the Scorecard manifest
  records sha256 hashes of the agent and suite, environment versions, Python and platform.
- **Pluggable**: agents (`gymnasium-policy`, `http-agent`, `llm-tool-agent`), environments,
  metrics, judges, suites and domains can all come from plugins.
- **Honest numbers**: measured fields with no meter (energy) are `null`; cost needs a
  user-supplied price table with a source. Nothing is estimated silently.
- **Sandboxable**: the docker backend runs the agent alone in a locked-down container while
  the trusted runner builds the Scorecard on the host.

- **Scored**: [Scoring v1](scoring.md) gives four dimension scores (defaults 30/35/20/15,
  placeholders under expert review), a hard safety floor and Tiers 0-3. Open-source runs are
  self-assessed and claim at most Tier 1; Tiers 2-3 are issued only by the Axtrue hosted
  service.
- **Traceable**: every run writes a hash-chained [SAI trace](sai/traces.md) that
  `pg trace verify` checks; the [conformance kit](sai/conformance-kit.md) grades a vendor's
  traces.
- **Extensible**: [domain packages](domains.md) add field-specific suites. The finance,
  education and power domains are outlines pending domain-expert validation.

Start with the [Quickstart](quickstart.md), then read [Concepts](concepts.md).

Trust layer (updated 7 Dec 2026): the **verification side and formats** (verifiable credentials,
transparency-log proofs, OpenTimestamps anchor checks, `pg trust witness`) are shipped; see the
[trust layer](trust/index.md). Not shipped: hosted issuance, the hosted log and the VEXLARI pinned
keys (the pinned keyset is still empty); see the [roadmap](roadmap.md).
*(Superseded 7 Dec 2026: earlier text read "Coming, not shipped: a trust layer for hosted results".)*

<!-- Superseded 12 Dec 2026: status read "alpha (v0.4.3)". -->
Status: **alpha (v0.4.4)**. Scoring, SAI and the domain contracts are drafts and may change
before 1.0; all thresholds are placeholders pending expert review.
