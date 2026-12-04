# ADR-0012: Domain-shift ladder S0 to S5, shift context owned by the harness

- Status: Proposed
- Date: 2026-12-04

## Context
The product question is how much an agent keeps when conditions move from simulation toward the real world. Today a suite runs one fixed condition, so the score cannot say how much competence is lost under change. If the agent could see the shift setting it could special-case it, so the setting must not be visible to it.

## Decision
1. Define an ordered ladder of shift levels, S0 to S5. Working definition, to be fixed in the suite spec: S0 nominal (no shift); S1 observation noise and latency; S2 physics parameter perturbation (mass, friction, damping); S3 scene and object changes; S4 embodiment or actuator changes (see [ADR-0016](0016-embodiment-manifest-and-fault-injection.md)); S5 the same suite on partner-owned hardware through a [HardwareBridge](0020-hardware-bridge-over-ros2.md). The exact contents of S1 to S4 are **[TBD]** pending validation.
2. The harness owns the **shift context** (level, seed and the perturbation parameters). It applies shifts inside the environment and never sends the level or parameters to the agent, in the observation, in SAI messages or in the agent's environment variables. It records them in the Scorecard manifest and the trace so a result can be reproduced.
3. A suite declares which levels it supports; a run reports the level it ran at. Results at different levels are never averaged into one number silently.
4. Shift sampling is seeded and deterministic, like the rest of the runner.
5. S5 results are labelled as run on external hardware and are self-assessed unless a pinned key signs them ([ADR-0008](0008-self-assessed-vs-verified.md)).

## Alternatives considered
- Tell the agent the shift level: easier to build, but it makes the score a measure of an agent that knows it is being tested, and invites overfitting.
- A single randomised "robustness" setting (what the existing stress scenarios do): cannot say how competence changes with shift size.
- Continuous shift magnitude instead of discrete levels: more precise, but harder to compare across suites and to explain. Levels can later map to magnitudes.

## Consequences
- Gives an ordered axis for the adaptation metrics in [ADR-0013](0013-adaptation-metric-family.md).
- Hidden context means agents that adapt online (for example world-model agents) are rewarded, and those that memorise settings are not.
- Cost: every environment must implement shifts deterministically, and S4 and S5 depend on later work.
- Hiding the level does not stop an agent from inferring it from observations; that is intended, and is what adaptation means.

## Implementation notes (v0.4.0, added 2026-12-04)
The ladder is implemented in `provingground.shift`, suite schema v1.1 (`shift_ladder`) and the
runner. The text above is kept unchanged; where the implementation differs, these notes say
so. The ADR status stays Proposed until the founder decides it.

- **Level definitions.** The working definition in Decision 1 is superseded by the definitions
  in the v0.4 brief, which the code (`ShiftLevel`) and [Scoring v1, "Domain-shift
  ladder"](../scoring.md#domain-shift-ladder) use: S0 nominal simulation; S1 parameter
  randomisation (friction, mass, lighting); S2 sensor realism (noise, blur, dropout,
  latency); S3 dynamics mismatch (actuator lag, compliance, unmodelled contact); S4 held-out
  simulated world; S5 real or partner hardware through the hardware bridge (optional). Which
  perturbation belongs at which level is still the suite author's call and is not checked;
  validated per-domain contents remain [TBD].
- **Shift context.** The harness writes `shift_context` (level, perturbation ids and any
  sampled parameter values) into `results[].shift_levels` and into the SAI trace
  (`episode_start` event and `judge` payloads). The perturbation parameters are in the suite
  (covered by `suite_hash`); the levels run and the run nonce are in `manifest.shift_ladder`.
  Nothing is sent to the agent: leakage tests search the canonical JSON of everything the
  agent receives (observations, reset seeds, the in-process, `gymnasium-policy`,
  `http-agent`, `llm-tool-agent` and worker payloads), the step info dict and judge
  transcripts, and compare the agent's inputs with the same environment built directly. The
  worker's environment variables carry no shift data.
- **Where hiding is enforced.** Hiding the level is enforced only across a process boundary:
  the docker backend (worker protocol) and `http-agent` (and `llm-tool-agent`). In-process
  agents (`gymnasium-policy` files and plugin adapters) share the runner's Python process and
  could read the harness state directly; the tests show nothing is *passed* to them, not that
  they cannot look. Run untrusted agents with the docker backend or over HTTP.
- **Determinism and blinding.** Environment seeds are paired: episode `i` of every level uses
  the seed of nominal episode `i`. The agent, however, is reset with a seed derived from a
  per-run secret nonce (not in the suite), unique per level and episode, and the episodes of
  all levels run in a nonce-permuted order. (An earlier draft of this implementation reused
  the nominal seeds for the agent in a fixed level order, which let a counting agent infer
  its level; adversarial tests now hold such agents to chance.) The nonce is recorded in the
  manifest after the run, so a run is reproducible with it (`pg run --shift-nonce`,
  `pg trace replay --scorecard`). Sampled parameters (`$sample`) are drawn from a seed
  derived from the suite seed, scenario, level and episode and recorded per episode. Every
  ladder episode gets a freshly built environment, so construction time does not depend on
  the level (a previous draft rebuilt only levels with sampled parameters, which a timing
  agent could detect; a timing-adversary test now covers this). Other timing channels (for
  example a perturbation that makes `step` slower) remain and are inherent to the shift.
- **Scoring v1 is unaffected (founder decision, option a).** The nominal and perturbed
  episodes of every scenario run first, in order, exactly as without a ladder, and alone
  feed Scoring v1; the ladder, S0 included, then runs as additional episodes (cost:
  `episodes × levels` more per ladder scenario). A test checks that a stateful,
  seed-dependent agent gets the same Scoring v1 result with and without a ladder, for any
  nonce. Stored level outcomes are ordered by episode index.
- **S5.** Runs only with an explicit operator opt-in (`pg run --shift-hardware`, local
  backend) and only on a hardware bridge environment; a bridge on S0 to S4 is refused, and
  `pg validate` rejects an S5 that ran without the opt-in. Otherwise S5 is recorded as
  `status: skipped`. `pg trace replay` refuses to replay a run that drove hardware.
  Open-source runs stay self-assessed.
- **Scorecard.** Ladder runs write Scorecard v1.1 (`schema/scorecard.v1.1.schema.json`, shared
  with the embodiment block of ADR-0016; a run writes 1.1.0 when it has a ladder or an
  embodiment); other runs keep writing Scorecard v1 unchanged.
- **Scoring.** Per-level results are recorded as evidence and recomputed by `pg validate`; they
  are never averaged into Scoring v1, the verdict, tiers or the hard safety floor. How they
  are scored is [ADR-0013](0013-adaptation-metric-family.md) work, [TBD].

## Amendment (2026-12-04): nonce source (issue #55)
A supplied nonce (`pg run --shift-nonce`) lets whoever chose it precompute the blinded seeds
and the run order, so a ladder Scorecard made with one only looks blinded. Decision:

- `manifest.shift_ladder.nonce_source` records `generated` (drawn by the run), `supplied`
  (passed in by whoever started the run) or `host` (drawn by the host of a host-bound run).
  It is an **optional, additive** property of Scorecard **1.1.0**, with no `schema_version`
  bump, following the precedent of the optional `gate` blocks (ADR-0021): every existing 1.1.0
  Scorecard (0.4.0 and earlier, verified ones included, which do not record the source) stays
  valid, and an absent value means unknown. A validator from 0.4.0 or earlier rejects a
  Scorecard that has the new property (`additionalProperties: false`), as it already does for
  the gate blocks.
- **Host-bound runs.** The hosted service already draws its own per-run nonce
  (`secrets.token_hex(16)`) and passes it as `shift_nonce`, then checks the recorded nonce
  against its job spec. So `Runner(host_bound=True)` accepts a `shift_nonce` and records
  `host` (it draws one itself if none is given). `host_bound=True` is the host's attestation
  that the nonce is its own fresh secret: the host must never forward a user-chosen nonce,
  and the open-source CLI never sets the flag. Chosen over a post-run "stamp" API because the
  source is then fixed when the run starts and covered by the signature, with no separate
  mutation step to misuse; the cloud change is one keyword argument.
- `pg validate` (and therefore `pg verify`, `pg report`) rejects a `vexlari-verified` ladder
  Scorecard that records a source other than `host`. It prints a note for `supplied`, for an
  absent source (unknown), and for `generated` or `host` on a Scorecard that is not verified
  (self-reported).
- `deterministic_view` drops `nonce_source`, so a reproduction (`supplied`) of a `generated`
  run compares equal.
- **Before any pin bump in the hosted service:** its holdout rebuild allow-list of
  `manifest.shift_ladder` keys must gain `nonce_source` (the rebuild fails closed on unknown
  ladder fields), and its ladder jobs must pass `host_bound=True`.

## Proposal (not decided, 2026-12-04): rule for the next additive schema change
0.4.1 added optional Scorecard 1.1.0 properties (`gate`, `nonce_source`) without a
`schema_version` bump, so 0.4.0 validators (`additionalProperties: false`) reject 0.4.1
Scorecards that carry them. Before the next additive change, adopt one of:

1. **Readers ignore unknown optional properties.** Schemas allow additional properties in
   designated extension points (or validators strip unknown optional keys before checking),
   and the meaning of known fields never changes. Old validators keep accepting new
   Scorecards; signatures still cover the whole document.
2. **Every additive property gets a minor bump** (1.2.0, 1.3.0, ...), each shipped as its own
   schema file. Old validators reject new Scorecards with a clear "unknown schema_version"
   instead of an opaque additional-property error, and the version says what a reader must
   understand.

Status: proposed, for a founder decision; until then the 1.1.0 precedent (ADR-0021, this
amendment) stands.

