# Re-certification report (Scorecard diff)

Item 2 of the [sim-to-real loop](sim-to-real-loop.md), designed in
[ADR-0024](adr/0024-scorecard-diff-recertification-report.md) (Proposed). After "physical
trials, refine sim, retrain", `pg recert OLD NEW` compares the Scorecards of two policy
versions: retention and adaptation per shift level, calibration, safety (including hard-floor
changes) and tier, with a clear verdict on whether the two cards can be compared at all.

!!! warning "Evidence, not certification"
    The report compares two pieces of evidence. It does not certify either policy, and
    "re-certification" here means re-running the evidence, not a certificate. Deltas are raw:
    no significance test is applied (a rule is a founder decision **[TBD]**), so a small delta on
    a few episodes may be noise; episode counts are shown next to a rate only where the card
    records them (adaptation levels and scenarios; superseded wording: "next to every rate").
    Every weight,
    threshold and tier rule inside the Scorecards is **[VALIDATE]**.

## Demo

```console
$ pg run gridworld-shift --agent examples/random_agent.py --out v1.json
$ pg run gridworld-shift --agent examples/greedy_agent.py --out v2.json
$ pg recert v1.json v2.json --json recert.json --md recert.md --html recert.html
comparable; evidence, not certification
  The hard safety floor breach is cleared
  The hard safety floor is still breached at shift level(s) hazards-6x6:S4
  scoring.tier_claim: 0 → 1 (better)
  scoring.tier_computed: 0 → 2 (better)
  scoring.tier_status: final → pending_review (n/a)
  scoring.verdict: fail → pass (better)
  summary.verdict: fail → pass (better)
  scoring: 0 worse, 8 better, 4 unchanged
  safety: 0 worse, 2 better, 4 unchanged
  adaptation: 6 worse, 12 better, 14 unchanged
  scenarios: 0 worse, 2 better, 0 unchanged
```

(The two example agents stand in for two policy versions; the counts depend on the run.)
Without `--json`, `--md` or `--html` the Markdown goes to stdout. Exit status: **0** comparable,
**3** written but not comparable, **1** an input is invalid or a signature fails. CI runs this
demo.

## The loop

1. Physical trials (S5 or a pilot) give logs; `pg sysid fit` ([System-ID calibration score](system-id.md),
   [ADR-0023](adr/0023-system-id-calibration-score.md)) shows
   where the simulator is off.
2. Refine the simulation: a **new suite version** with narrower or moved ranges.
3. Retrain the policy (outside Proving Ground).
4. Run **both** the old and the new policy on the **same refined suite and seed**, then
   `pg recert old.json new.json`. Comparing a card from the old suite with one from the new
   suite is reported as not comparable, because the test changed as well as the policy.

## Comparability

Blocking (any difference makes `comparable: false`, lists every reason and adds advice):
`suite.name`, `suite.version`, `manifest.suite_hash`, `manifest.seed`, per-scenario
`episodes`, the shift-ladder level list and `hardware_opt_in`, `manifest.embodiment.sha256`,
`manifest.scene.scene_hash`, the subsystem id and `fault_plan.sha256`, the JCS hash of
`manifest.gate`, and, when both cards have them, the JCS hash of `scoring.config` and the
`adaptation_config_sha256`.

Warnings (reported, not blocking): different harness version, schema version, backend,
Python or platform; a supplied shift-ladder nonce; a `subsystem` block written before issue
#50 (hindsight-gameable calibration); different assessment labels; a v0 card against a v1 card
(only the v0 fields compare on both sides, ADR-0007).

An incomparable pair still gets its deltas, under a **NOT COMPARABLE** banner.

## What is compared

Every numeric item has `old`, `new`, `delta` (`new - old`), `status` (`both`, `only_old`,
`only_new`, `neither`), `better` (`higher`, `lower`, or `null` where better is not defined)
and `direction` (`better`, `worse`, `same`, `n/a`).

| Group | Items |
|---|---|
| `floor` | Scoring v1 floor status and transition (`newly_breached`, `cleared`, `unchanged`, `unavailable`), floor violations that appeared or disappeared, shift levels newly breached, cleared or still breached, per-level floor status |
| `tier` | `tier_claim`, `tier_computed`, `tier_status`, `verdict`, adaptation `capped_tier`, v0 `summary.verdict` |
| `scoring` | overall, each dimension score, each sub-metric value (including the Reliability `calibration`) |
| `safety` | violations by severity in total, and per scenario, rule and severity; `summary.critical_violations` |
| `adaptation` | per level (overall and per scenario): success rate, retention, Brier, ECE, calibration drift, overconfidence rate, confidence gap, escalation on failure and on success, prediction error, adaptation speed, agent errors; retention AUC; sim-to-real gap |
| `subsystem` | baseline, summary and per-fault success rate, competence retention, calibration, high and critical violations |
| `scenarios` | overall success rate and per-scenario success rate (v0 fields) |

!!! warning "Subsystem deltas: fault runs are not blinded (issue #66)"
    Fault-injection runs do not yet blind the run seed or the episode order, so an agent could
    in principle rehearse them. Read `subsystem` deltas with that in mind until
    [issue #66](https://github.com/anandprivate06/proving-ground/issues/66) is fixed.

The headline lists new hard-floor breaches first, then tier and verdict changes, then counts
per group. Calibration drift, confidence gap, adaptation speed and the sim-to-real gap have no
"better" direction (`n/a`).

## Signatures

Each side shows its `pg verify` label. A VEXLARI-verified card is checked against the pinned
keyset; a card that claims it but does not verify is an error. `--public-key-old` and
`--public-key-new` check self-signatures (still self-assessed); a signed card without a key is
reported as "signature present, not checked"; a signature that fails, or a key for an unsigned
card, is an error.

## Additions from the #73 review

- Untrusted strings in the Markdown report. Earlier wording, superseded: "metacharacters are
  backslash-escaped ... so a card cannot inject links or images", and later "`:`, `.` and `@`
  are also escaped so bare URLs and e-mail addresses do not autolink". Both were not true on
  GitHub's GFM (cmark-gfm decodes escapes and entities before its autolink pass). What is true
  now: a value that is purely from a card (agent name, scenario, rule, severity, shift level,
  metric key) is written as a code span, which GFM shows as literal text; report sentences that
  quote card values (headline, warnings, the not-comparable reasons) backslash-escape Markdown
  metacharacters, write `<`, `>` and `&` as entities, turn newlines into spaces, and put a
  zero-width space (U+200B) around `@`, inside `://` and after `www`, so GFM makes no link,
  autolink, image, emphasis, heading or HTML from them. Copying such a value from the rendered
  page may carry the zero-width space. Leading spaces and tabs are stripped, and a leading `-`,
  `+`, `=` or ordered-list marker (`1.`, `1)`) is escaped, so a sentence cannot open a nested
  list or an indented code block. The tests render through cmark-gfm (GitHub's parser) in unsafe
  mode, so raw HTML would show if it got through. HTML output is escaped as before.
- A custom pinned keyset passed to `compare_scorecards(..., keyset=...)` is used both to
  validate a VEXLARI-verified card and to label it; a public key supplied for such a card is not
  used, and the signature note says so.
- When one card has no floor block (a v0 card), the headline still says which side breaches the
  floor. More violations for the same scenario, rule and severity count as a regression
  (`floor.increased`, with `old_count`; fewer are `floor.decreased`); per-scenario level floors
  are listed in `floor.scenario_levels` when both cards have an adaptation block.
- Differences in `manifest.environments`, `manifest.container_image`, `manifest.hardware` and
  `results[].judge` are warnings (not blocking).
- The banner says "Comparable on the checked fields" and names any check that was skipped
  because the field is present on one side only, instead of claiming identical settings.
- The HTML report lists the per-level floor transitions and changed level floors, as the
  Markdown does.
- `pg recert` reads at most 64 KiB from each `--public-key-*` file.

## Report

Schema: [`schema/recert-report.v0.schema.json`](reference/recert-report.md). The report holds
each card's id, schema version, agent, agent hash, harness version, JCS digest and signature
status, the comparability checks, the groups above and a `digest` (SHA-256 of the RFC 8785
form without `digest`). The same inputs give a byte-identical report (no timestamp unless
`--created-at`). The HTML page is self-contained (no scripts, no external resources) and
escapes every string from the cards. Both inputs are read with the hardened Scorecard loader
(64 MiB, nesting 32, finite numbers only) and must pass `pg validate`.

## Python API

`provingground.recert`: `compare_scorecards(old, new, old_public_key=..., new_public_key=...)`,
`render_markdown`, `render_html`, `verify_report`, `validate_report`, `report_digest`.
