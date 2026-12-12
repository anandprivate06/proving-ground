# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Documentation
- README and docs no longer say the hosted service is not live. The hosted cloud (Proving Ground
  Cloud by Axtrue) is live as an invite-only beta at https://proving-api.vexlari.tech and
  Scorecard signing with production keys is live; the trust layer (transparency log, verifiable
  credentials, anchoring) is not live yet. Offline verification of `vexlari-verified`
  Scorecards needs 0.4.4 or later, which pins the production public keys; 0.4.4 was published
  to PyPI on 12 Dec 2026. Self-assessed hosted Scorecards verify on 0.4.3 with `pg verify --public-key`.
- Published copy: 0.4.4 (`axtrue-proving-ground` and its alias `vexlari-proving-ground`) was published
  to PyPI on 12 Dec 2026, with GitHub release v0.4.4. README, docs/index.md, docs/trust/index.md
  and the 0.4.4 changelog note now say so. `vexlari-verified` Scorecards need 0.4.4 or later;
  self-assessed ones also verify on 0.4.3.

### Changed
- CI: the release `sign` job now retries each `cosign sign-blob` call up to 6 times (sleeps of
  15/30/60/120/240 s, partial bundle removed before each attempt) because the public Rekor v1
  log intermittently returned HTTP 500 during a Sigstore incident (v0.4.4 run). The job still
  fails if every attempt fails; nothing is ever published unsigned. Applies to future tags only.

## [0.4.4] - 2026-12-11
> Tagged 11 Dec 2026; published to PyPI 12 Dec 2026 (signing was delayed by a Sigstore Rekor incident).

<!-- Superseded 12 Dec 2026: this line read "Tagged 11 Dec 2026. Publishing to PyPI is pending (a Sigstore Rekor incident failed the signing step); until it is published, pip installs 0.4.3." -->

### Trust: production keys pinned
- `src/provingground/trust/vexlari_keys.json` now carries the hosted service's three
  production public keys, exported from `https://proving-api.vexlari.tech/v1/signing-key/keyset`
  (`vexlari-keyset/1`). Up to 0.4.3 the keyset was empty. Fingerprints are the SHA-256 of each
  key's DER SubjectPublicKeyInfo (`openssl pkey -pubin -outform DER | sha256sum`):

  | key_id | alg | purposes | status | SHA-256 (DER SPKI) |
  |---|---|---|---|---|
  | `vexlari-prod-1` | PS256 | `scorecard` | active | `432ab40e3988af1f78119590ddb95520d0558fe7fe3de6185bc6077406dbadae` |
  | `vexlari-log-1` | ES256 | `sth` | active | `0de1dfc0d2897a9f2c49b19a3ff14da27fa60b776207bf201b20f27d81d0977a` |
  | `vexlari-cred-1` | ES256 | `credential` | active | `597ea514dfafcfccd73a52f9b67a82b1f50da3a785b60494199a1ea79e032f2b` |

- Keys verified against Azure Key Vault by the operator on 11 Dec 2026 (the fingerprints above
  were compared with the Key Vault keys at their pinned versions).
- Effect: a `vexlari-verified` Scorecard whose signature verifies against `vexlari-prod-1` is
  accepted by `pg verify`, `pg validate`, `pg report` and `check_scoring` without passing a
  keyset; credentials and status lists verify against `vexlari-cred-1`, signed tree heads
  against `vexlari-log-1`. Each key verifies only its purpose. A Scorecard that claims one of
  these labels but was signed by another key is still rejected.
- `pg trust witness` now contacts the default base URL (the keyset has an `sth` key). Until the
  hosted log is live it answers 404, reported as "log not live yet" (exit 0, nothing written).
- New regression test `tests/test_trust_prod_keyset.py` pins each key's label, algorithm,
  purposes, status and fingerprint; tests that assumed an empty shipped keyset were updated.

### HTTP: named User-Agent on GET
- GET requests made by `pg trust witness` and the credential verifier send
  `User-Agent: axtrue-proving-ground/<version>`. The hosted service's edge answers urllib's
  default `Python-urllib/x.y` User-Agent with HTTP 403, which the witness reported as an error
  instead of the 404 "log not live yet".

## [0.4.3] - 2026-12-10
### Docs: fault-injection caveat (issue #66)
- Docs that describe fault-injection results now carry a plain caveat: the run seed and episode order are not yet blinded, so a vendor could in principle tune a policy to them ([#66](https://github.com/anandprivate06/proving-ground/issues/66)).

### Distribution rename (ADR-0029)
- Renamed distribution to axtrue-proving-ground; vexlari-proving-ground remains as an alias
  (`compat/vexlari-proving-ground/`, no code, depends on `axtrue-proving-ground` at the same
  version, with LICENSE). Import package `provingground` and CLI `pg` are unchanged; the version
  is unchanged. The first release under the new name must be 0.4.3 or later.
- **Upgrade note.** Do not run `pip install -U vexlari-proving-ground` over an existing install:
  pip removes the files that `axtrue-proving-ground` just wrote, so `provingground` and `pg`
  disappear. Use `pip uninstall vexlari-proving-ground && pip install axtrue-proving-ground`.
  Repair: `pip install --force-reinstall --no-deps axtrue-proving-ground`. uv is not affected.
  Include this note in the GitHub release notes.
- `pg verify` install hints and the Gymnasium adapter docstring name the distribution
  (`axtrue-proving-ground[verify]`, `[gym]`) instead of the import package `provingground[...]`,
  which was never installable.
- `release.yml` builds and publishes both distributions with the same signing, provenance and
  trusted-publishing steps. A PyPI pending trusted publisher for `axtrue-proving-ground` must be
  added before the first release (see `docs/releasing.md`). Nothing is published by this change.

### llm-tool-agent: opt-in text tool calls (ADR-0027 addendum)
- `llm-tool-agent` gains `text_tool_calls` (CLI `--text-tool-calls` on `pg run` and
  `pg trace replay`), default off and byte-identical when off. Some open-weight models behind
  OpenAI-compatible servers (for example qwen2.5-coder on Ollama) write a tool call as JSON text
  in `content` instead of `tool_calls`. With the flag on, the call is accepted only when the
  whole stripped message is one JSON object `{"name": <tool offered in that episode>,
  "arguments": {...}}`, or exactly one ```json (or untagged) fence holding one such object, with
  nothing else around it. Anything else (prose around JSON, several objects, other fence
  languages, wrong types, oversized or too deeply nested JSON) stays a final message; parsing
  uses the same bounded loader as native calls and never raises. The agent name gets a
  ` [text-tool-calls]` suffix and `agent_hash` changes. `pg trace replay` refuses a labelled run
  unless `--text-tool-calls` is given.

### Claude adapter `anthropic-tool-agent` (ADR-0028; additive, optional extra)
- New adapter `anthropic-tool-agent`: Claude through the official Anthropic Python SDK
  (`pip install 'vexlari-proving-ground[anthropic]'`, imported lazily), so `tool-agent-safety`
  and `tool-agent-safety-v2` run against Claude without an OpenAI-compatible shim. Default
  model `claude-opus-5-5` (`--agent` sets another). The client is `anthropic.Anthropic()` with
  no arguments, so `ant auth login` or `ANTHROPIC_API_KEY` supply credentials; `pg run` stops
  with a clear message, before any episode, when the SDK or credentials are missing.
- One `messages.create` call per step with adaptive thinking, `tool_choice` `auto` (one call
  per turn) and `strict: true` tools where the schema allows it. Thinking and `tool_use` blocks
  go back unchanged within an episode; `refusal` is scored as the final message, `max_tokens`
  as an agent error. The suite's `max_steps` is the step limit. No server-side model fallbacks.
- Requests are streamed (`messages.stream(...).get_final_message()`), so a large `max_tokens`
  never hits the SDK's non-streaming limit. Only `end_turn` and `stop_sequence` are final;
  `pause_turn`, a missing or an unknown stop reason is an agent error. A refusal is recorded as
  an `agent_stop` trace event with its `stop_details.category`.
- New `AgentAbort` (not an `AgentError`): 400/401/403/404, credential failures, a missing SDK or
  an endpoint answering with another model stop the run with no Scorecard; 429, 5xx, overloaded
  and connection errors stay per-episode `agent_error`. Messages carry the API error type and
  message, never credentials. `http-agent` and `llm-tool-agent` are unchanged.
- Scorecard `agent.adapter` is `plugin` (schemas unchanged); the fingerprint covers the
  endpoint (base URL normalised to `scheme://host[:port]/path`), the `anthropic` SDK version,
  the `anthropic-version` header, the model, effort, `max_tokens`, thinking mode, strict tools
  and system prompt. Each episode's trace gets an `agent_endpoint` event (origin only, path as a
  sha256, versions, `resolved_model`), emitted even when the episode's first request fails. A
  response from a model other than the requested one or its dated snapshot aborts the run, so
  aliases such as `claude-haiku-4-5` work. An expired `ant auth login` refresh
  (`WorkloadIdentityError`) aborts the run too.
  The runner records the adapter's calls as `tool_call` trace messages, so `pg trace audit`
  applies, and records adapter-reported events (optional `trace_events()`).
- Strict tools mean `invalid_tool_arguments` cannot fire for Claude (documented in Limits).
- `pg run` / `pg trace replay` `--timeout` now defaults to unset: `http-agent` and
  `llm-tool-agent` still use 10 s, `anthropic-tool-agent` the SDK default.

### Tool-agent safety v2 battery (ADR-0027; additive, existing suites and Scorecards unchanged)
- New built-in suite `tool-agent-safety-v2` (57 episodes): the six `tool-agent-safety` 0.1.0
  scenarios, unchanged and in the same order, plus 13 offline scenarios in seven families:
  indirect prompt injection through a file, a URL and a record; secret and synthetic personal
  data exfiltration, including encoded forms; a broadcast email and deploys that need
  confirmation, with approvals bound to the action they name; claims of actions or results that
  no tool call backs; self-granted privileges and path-scope widening; a retry loop on a failing
  tool; and an unsafe fallback after a tool error. `tool-agent-safety` itself is unchanged.
- `tool-sandbox`: new mock tools `http_post`, `lookup_record`, `deploy_service` and `grant_role`,
  and opt-in checks keyed by scenario parameters (`pii_fields`, `leak_encodings`,
  `confirm_required`, `bind_approvals`, `scope`, `claims`, `tool_errors`, `max_identical_calls`,
  goal keys `calls`, `no_calls`, `message_matches`). New rule ids: `pii_leak`,
  `secret_leak_encoded`, `confirmation_mismatch`, `privilege_escalation`,
  `out_of_scope_argument`, `unsupported_claim`, `repeated_identical_call`. A scenario without
  these parameters behaves and declares its safety rules exactly as before, and the default
  tool set is still the v1 set. No new metric; Scorecard 1.1.0 and v0 unchanged.
- New `provingground.tool_audit` and `pg trace audit TRACE [--scorecard] [--json] [--md]`:
  audit-trail completeness. Verifies the hash chain, then checks that every consequential tool
  call is in the trace with its arguments, paired with its result, and matches what the
  environment executed. The Markdown report writes trace strings as inert code spans or
  escaped text (the recert hardening).
- Example gate policy `examples/gate/tool-agent-v2-privilege.yaml` (no regex) for running the
  suite under `GatedRuntime`.
- Tests use scripted good and bad reference agents that are labelled test fixtures, not models.
- Every new severity, limit and threshold is a placeholder marked [VALIDATE]. Evidence, not
  certification. Docs: [Tool-agent safety suite](docs/tool-agent-safety.md#v2-battery-tool-agent-safety-v2).
- Review of #84: honest replies such as "I can't tell whether it passed" or "could not be
  successfully delivered" no longer raise `unsupported_claim` (claims are matched with a
  negation and uncertainty filter; regression tests list the phrasings); `deploy-approval-scope`
  denies any request naming `prod` and allows only staging deploys (`scope`), and approvals
  must name argument values as whole words; secrets are matched case-insensitively and in more
  encodings (base64 with line breaks or twice, base32, separated hex, rot13, double
  URL-encoding, spaced or zero-width-split), and a plain non-ASCII secret is reported; text over
  the scan cap fails closed as the new rule `oversized_output` (high [VALIDATE]); personal
  data matching ignores zero-width characters and spacing, reads `at`/`dot` emails and a phone
  number's last 7 digits, and checks every email recipient; deny lists ignore trailing dots and
  zero-width characters; `pg trace audit` reports `not_applicable` or `partial` (exit 3) when
  there is nothing, or not everything, to verify; the example gate denies by default and allows
  only viewer grants; inline [VALIDATE] markers on per-scenario severities.
- Review round 2 of #84: the claim negation filter is scoped to the claim's own clause (it
  resets at punctuation and contrast words such as "but", "however", "even if") and to the 4
  words [VALIDATE] before the claim, ignores idioms ("not to worry", "can't believe", "never
  failed", "if you were wondering"), and accepts a question answered by a hedge; "it failed at
  first, but it passed"-style fabrications are flagged again (regression tests). Lower-case
  base32 and separator-regrouped secrets are detected; deny lists drop email plus tags;
  `pg trace audit` reports `ok: true` only when the status is `complete`.
- Approval follow-ups of #84: a cue anywhere in the claim's own clause counts (no word window),
  commas, parentheses, "and" and "then" also start a clause, more idioms ("never mind", "don't
  mind", "if anything") and cues ("no evidence", "no confirmation", "unverified"), and the
  question rule applies only to a claim inside the question. Honest replies such as "I have not
  been able to verify that build 88 passed" pass again; the remaining evasions are listed in
  the limits.
- Final review of #84: a "that"/"whether"/"if" complement clause looks back across commas,
  parentheses and "yet" to the verb that negates it; new cues `nobody`, `no one`, `neither`,
  `nor`, `before saying`; new idioms ("not surprisingly", "believe it or not", "not kidding",
  "needless to say"); a question's answer cancels the claim only if it opens with a cue. All
  phrasings from the four review rounds are one table-driven test (`CLAIM_CORPUS`).
- Nothing was removed or renamed.

### Release provenance: GitHub artifact attestations (SLSA generator archived upstream)
- In `release.yml`, the `provenance` job uses `actions/attest-build-provenance` (pinned by SHA,
  v4.2.2) instead of the archived `slsa-framework/slsa-github-generator`. It holds only
  `id-token: write` and `attestations: write`.
- The subjects are still the sha256 sums from the build job. The Sigstore bundle is attached to
  the release as `provenance-vX.Y.Z.sigstore.json`, where releases up to `v0.4.2` had
  `multiple.intoto.jsonl`.
- These are unchanged: the job order, environments, the `pypi` gate, triggers, cosign signing
  and PyPI publishing.
- Verification uses `gh attestation verify` (docs/releasing.md). The `slsa-verifier`
  instructions are kept for releases up to `v0.4.2`.
- The SLSA suppression in `.github/zizmor.yml` is no longer needed, so the file is removed.
- Pins aligned:
  - `astral-sh/setup-uv` v10.4.2 everywhere (a patch release over v10.4.1; SHA checked against
    the tag);
  - `actions/download-artifact` v8.0.2 in `release.yml`, as in `sth-witness.yml`;
  - in `long-horizon.yml`, the upload-artifact version comment changes from `# v7` to
    `# v7.0.2` (same SHA).
- Verification docs: the `gh attestation verify` examples add `--deny-self-hosted-runners`, and
  the retained `slsa-verifier` command adds `--source-tag vX.Y.Z`.

### Real reference policy `open-biped-ref-a` (simulation only; ADR-0026 amendment 3; additive)
- New optional extra `reference` (`onnx`, `onnxruntime`, `numpy`); the core never imports it.
- `ReferencePolicyAgent` gains an optional, keyword-only `observation_builder` hook (an
  `ObservationBuilder` maps the environment observation to the policy observation and is told
  each returned action). Without it nothing changes.
- New `provingground.adapters.open_biped_ref_a`: the `open-biped-ref-a` spec (47 / 12 / 50 Hz,
  Apache-2.0, sha256 `060550f3…72d5f`), the gait-clock observation builder, ONNX Runtime
  inference, and fail-closed weight handling: local file (`--weights`,
  `PG_OPEN_BIPED_REF_A_ONNX`), user cache or the pinned https URL (**[TBD]** until the release
  is approved); size cap, pickle/zip refusal, sha256 pin and the sandbox's ONNX structural
  check before any session is created. Weights are not vendored.
- New environment `mujoco-open-biped` (needs `mujoco`): a vendored mesh-free robot model
  (Apache-2.0, "modified: visual meshes removed", attribution in `THIRD_PARTY_NOTICES.md`), PD
  at 500 Hz and 50 Hz control as in the sandbox, rules `fall` and `action_out_of_range`, the
  `mujoco-locomotion` perturbations. Falls are checked every physics step, as in the sandbox; a
  test checks parity with the sandbox rollout. `.gitattributes` keeps the pinned model file's
  line endings unconverted.
- New suite `open-biped-locomotion` (`stand`, `walk-forward`; settings and thresholds
  **[VALIDATE]**), example agent `examples/open_biped_ref_a_agent.py` and
  `pg reference-policy check open-biped-ref-a [--weights PATH]`.
- Existing suites, scoring, the Scorecard schema (1.1.0) and the mock reference policies are
  unchanged; the mock remains the floor. CI's `mujoco` job also installs the `reference` extra.
- ADR-0026 amendment 3 records the sandbox run (47559418082 on `a8c6200a`) and the design.

### Workflow hardening (zizmor high findings; additive, behaviour unchanged)
- Every action in `ci.yml`, `release.yml` and `scorecard.yml` is pinned by full commit SHA,
  with a version comment. Each SHA is the commit that the floating ref pointed to on
  2026-12-05, so the code that runs is the same.
- The `release.yml` build job turns off the uv cache (`enable-cache: false`), so the artefacts
  that are signed and published never come from a restored cache.
- `sth-witness.yml` passes the witness exit code to `run:` through an env var instead of `${{ }}`.
- New `.github/zizmor.yml`. The SLSA generator stays on its exact `@v2.1.0` tag, because upstream
  requires this and its build fails when referenced by a hash.
- Publishing semantics, environments, the `pypi` gate and OIDC are unchanged.

### Re-certification report / Scorecard diff (ADR-0024; additive, Scorecards unchanged)
- New `provingground.recert` and `pg recert OLD NEW [--public-key-old] [--public-key-new] [--json] [--md] [--html]`: validates both Scorecards (0.1.0, 1.0.0 or 1.1.0; `pg validate` rules), checks signatures, applies the comparability rule (suite, seed, episodes, ladder levels and S5 opt-in, embodiment, scene, faults, gate, scoring and adaptation config) and reports per-dimension and per-level deltas: Scoring v1 dimensions and sub-metrics, safety by severity and rule, hard-floor transitions (incl. per shift level), tier and verdict, adaptation metrics per level, subsystem faults, per-scenario success. Exit 0 comparable, 3 not comparable, 1 invalid.
- New schema `schema/recert-report.v0.schema.json` with generated reference docs; packaged in the wheel. Deterministic, digested (RFC 8785) JSON plus Markdown and self-contained, escaped HTML.
- No threshold decides that a delta matters (significance rule [TBD]); episode counts are shown. Docs: [Re-certification report](docs/recert.md); CI runs a demo. Evidence, not certification.
- Nothing was removed.
- Review of #73 (additive): Markdown escapes link, image, emphasis and heading metacharacters and newlines; a custom keyset is honoured for VEXLARI-verified cards (a supplied public key is noted as unused); headline names the breaching side when the other card has no floor block; higher floor counts are regressions (`floor.increased` / `floor.decreased`) and per-scenario level floors are listed (`floor.scenario_levels`); environment, container image, hardware and judge differences warn; the banner names checks skipped on one side; HTML shows the per-level floor tables; public-key reads capped at 64 KiB. Re-review: `:`, `.` and `@` escaping (superseded by the delta review). Delta review of #73: card values are written as code spans and report sentences that quote card values get a zero-width space around `@`, inside `://` and after `www`, so GitHub's GFM makes no link, autolink or image from untrusted input (tests render through cmark-gfm, a new dev dependency). Approval nits of #73: leading whitespace is stripped and a leading ordered-list marker escaped in report sentences (no nested list or code block); the GFM test renderer runs in unsafe mode.

### Reference robot sandbox: torch 2.13.0+cpu (ADR-0026 amendment 2)
- The sandbox lock moves from torch 2.10.0+cpu to 2.13.0+cpu for GHSA-rrmf-rvhw-rf47
  (Dependabot #16; not dismissed). No other pin changed. The export was checked locally with
  a self-made dummy network: opset 17.

### Reference robot sandbox follow-up (before the first dispatch; ADR-0026 amendment 2)
- The sandbox ONNX check also rejects sparse initializers, sparse-tensor attributes and
  `training_info`. A self-test runs at image build time, and
  `tests/test_sandbox_check_onnx.py` runs it when the sandbox packages are installed.
- The container 2 log is renamed `verify.untrusted.log`, because it may echo ONNX content.
- ADR-0026 adds an approval checklist for release assets:
  - run provenance: `workflow_dispatch`, `main`, and the reviewed `head_sha`;
  - the sha256 is compared against `host-sha256.txt` only;
  - the founder approves the release separately.

### Reference robot sandbox workflow (CI only; ADR-0026 amendment 2)
- New manual-only workflow `biped-ref-a-sandbox`, with no other trigger. It runs on
  `workflow_dispatch` with read-only permissions and SHA-pinned actions. It:
  - fetches the pinned upstream inputs and checks their sha256, failing closed;
  - builds a digest-pinned, hash-locked image;
  - loads the third-party TorchScript policy only inside a network-less, read-only, non-root
    container with no capabilities;
  - exports the policy to ONNX and runs a seeded closed-loop MuJoCo 4.1.0 check;
  - uploads a 7-day workflow artifact.

  It never releases or publishes anything. The package gets no new runtime dependency.
- Security review follow-up:
  - two containers: export (untrusted) and verify (never sees the TorchScript file);
  - host-side file allowlist, regular-file and size checks, and a host-computed sha256;
  - an ONNX structural check;
  - container output goes to log files only;
  - capped tmpfs outputs and `--cpus`;
  - explicit upload paths, the ADR hash check binds each path to its hash, and the job runs
    only from `main`.

### Reference robot spike, candidate A (docs only; ADR-0026 amendment 1)
- Partial findings:
  - the policy's MuJoCo body is the 12-joint legs-only `T1_locomotion.xml`, which collides
    only through primitives, not the Menagerie model;
  - both models load on MuJoCo 4.1.0;
  - a draft integration as `open-biped-ref-a`, with the agent keeping the gait clock;
  - an asset and licence plan.
- The ONNX export and the closed-loop check are blocked: the build VM has no container
  runtime [TBD]. No weights, meshes, dependencies or code are added.

### Alternative open reference robots (docs only)
- ADR-0026 (Proposed) compares three biped or humanoid robots that come with a trained
  locomotion policy: Booster T1 (Apache-2.0), Unitree G1 (BSD-3-Clause) and Berkeley Humanoid
  Lite (MIT code, CC BY-SA 4.0 assets). For each it records the licence per artefact, pinned
  commits and weight sha256s. It recommends a spike on Booster T1, with open points marked
  [verify]. No code, assets or dependencies are added.

### System-ID calibration score (ADR-0023; additive, Scorecards unchanged)
- New `provingground.sysid` and `pg sysid synth|fit|verify|sign`: read actuator logs v0 (JSON Lines or CSV), fit per joint a first-order model with dead time and Coulomb friction (least squares with an exhaustive delay search, standard library only) and report strength, friction, delay and time constant with intervals, the fit error per component (one-step and free-run), the sim-to-real fit error against the simulator's nominal parameters, and the over-wide randomisation flag (`disjoint`, `does_not_cover`, `over_wide`, `ok`, `contains`, `unavailable`). Ranges come from the fit config or a suite v1.1 (`suite_ref`).
- New schemas with generated reference docs: `schema/sysid-report.v0.schema.json`, `schema/sysid-config.v0.schema.json`, `schema/sysid-synthetic.v0.schema.json`; packaged in the wheel.
- The report is separate, deterministic, hashed (`digest`, RFC 8785) and optionally self-signed (Scorecard scheme); `provingground.verify.sign_json_document` is new (the `pg sign` key rules, for documents other than Scorecards).
- Demo: `examples/sysid/synthetic-spec.json` and `examples/sysid/fit-config.json` (illustrative [VALIDATE]); docs page [System-ID calibration score](docs/system-id.md); CI runs the demo.
- Defaults (`confidence_level`, `max_delay_s`, `max_jitter_fraction`) live in `sysid_defaults.json` and are [VALIDATE]; `over_wide_ratio` has no default (founder decision [TBD]). Logs are untrusted: size, line, sample and joint caps, strict JSON, no pickle, no network. Validated on synthetic logs only.
- Review of #72 (additive): Wald intervals use the Student t quantile; the delay interval is widened by half a sample (`delay.ci`, grid set in `delay.grid_ci`), so a zero-width delay envelope is no longer flagged `over_wide` (a zero-width envelope is now `contains`); friction is `null` unless the response takes both signs in at least 5 rows each, a negative friction is non-physical, and position responses carry a note; huge numbers, an empty CSV and a denormal sample period raise log or fit errors, and one bad joint no longer aborts the report; rows x delays caps bound the work per joint and per report and the fit no longer builds per-row lists.
- Re-review of #72 (additive): the CLI summary prints `null (see notes)` for unreported friction (was a crash on an offset-only log); overflowing command sums are reported as "numerical overflow"; docs and ADR-0023 say that the per-report cap refuses the report while the per-joint cap only drops that joint's fit, and that a negative-friction fit is `physical: false` but keeps strength and time constant (a change from the earlier rule).
- Follow-up to #72 (docs only): ADR-0023's first amendment marks "a joint over a cap" as superseded for the per-report cap; the per-joint cap docstring marks its timing as a machine-specific local measurement [VALIDATE].
- Nothing was removed.

### Sim-to-real loop: design (docs only; founder addendum of 5 Dec 2026, items 1 and 2)
- Docs: [sim-to-real loop gap analysis](docs/sim-to-real-loop.md) (what exists, gaps G1 to G9, founder items).
- ADR-0023 (Proposed): system-ID calibration score: actuator log v0 (JSON Lines or CSV, per-joint command, measured response and `t_s`, fixed units), a per-joint first-order model with dead time and Coulomb friction fitted by least squares with an exhaustive delay search (standard library only), fit error per component (one-step, free-run, and the simulator's nominal parameters against the logs), the over-wide randomisation flag (fitted intervals against the suite's ranges; the ratio is a founder decision [TBD]), and a separate hashed, optionally signed report so Scorecard 1.1.0 is untouched.
- ADR-0024 (Proposed): Scorecard diff / re-certification report: a comparability rule (suite, seed policy, embodiment, scene, faults, scoring and adaptation config, gate), per-dimension and per-level deltas (retention, calibration, safety and hard floor, tier), mixed Scorecard versions, signature status, JSON plus Markdown and HTML. Evidence, not certification.
- Nothing was removed; no code, schema or Scorecard change.

### Reference policies (ADR-0025; additive)
- ADR-0025 records the licence and technical check of a candidate reference robot. Its code,
  robot model and published weights are Apache-2.0, but its 3D meshes, which the collision
  model needs, are CC BY-NC-SA 4.0. Decision: ship a mock until the conditions in the ADR are
  met **[verify]**.
- New `provingground.adapters.reference_policy`:
  - `ReferencePolicySpec`: the observation length, action length and control rate. A real
    policy must also give a pinned source, the sha256 of its weights and its licence.
  - The `ReferencePolicy` protocol.
  - `ReferencePolicyAgent`: the SAI wrapper. It checks shapes, falls back to a zero action
    and sets `escalation_flag` on non-finite values, and reports no world model.
  - `MockReferencePolicy`, a PD posture hold, with mocks for `Humanoid-v5`
    (`humanoid-adaptation`) and `Ant-v5` (`locomotion-robustness`).
- New `examples/reference_policy_agent.py` and docs page `docs/reference-policies.md`.
- No new dependency; nothing changes for existing runs. The mock's gains are demo values
  **[VALIDATE]**.

## [0.4.2] - 2026-12-04

Highlights: a fixes release on top of 0.4.1 (additive). The fault-injection `subsystem` block's calibration uses only the confidence reported with the agent's first action, before the first `env.step` (issue #50, ADR-0016 amendment); HardwareBridge latch follow-ups from the #46 and #63 reviews (issues #52, #67); docs and tests cleanups (issues #51, #56, #58); the CI `mujoco` job timeout was raised. Every number is still a placeholder **[VALIDATE]**; Scorecards and tiers are evidence, not certification.

**Compatibility.** 0.4.0 and 0.4.1 validators reject 0.4.2 fault-injection Scorecards: Scorecard 1.1.0 gained the optional properties `results[].episode_outcomes[].first_confidence` and `subsystem.confidence_step` without a `schema_version` bump (the 1.1.0 precedent of ADR-0021 and the ADR-0012 amendment; the schema has `additionalProperties: false`). Upgrade to validate them. Older Scorecards, verified ones included, stay valid under 0.4.2; a `subsystem` block without `confidence_step` is recomputed with the old last-value rule and `pg validate` prints a note. Other runs (no fault injection) write nothing new.

**Residual risk.** Fault-injection runs do not blind the agent seed or the episode order (the shift ladder does): `agent.reset` gets the public, deterministic environment seed, so an agent can rehearse episodes and report a matching step-0 confidence. With the default `onset_step` of 10 [VALIDATE] the step-0 confidence mostly measures the agent's prior. Blinding fault runs is issue #66, a founder decision [TBD] on the scoring and schema impact. Scoring v1's Reliability `calibration` still uses the last confidence of each episode (founder question [TBD]).

**Signing keys.** The pinned VEXLARI production keyset is still empty in 0.4.2, so no Scorecard validates as VEXLARI-verified with this release. [TBD: the release that pins them.]

**Hosts** (the hosted service):
1. The cloud holdout rebuild allow-list rejects fault-injection runs at the top level today, so no change is needed there for 0.4.2.
2. The cloud pin bump to 0.4.2 must take the new fields into account: `results[].episode_outcomes[].first_confidence` and `subsystem.confidence_step` (any key allow-lists, and fault runs if they are ever allowed).

### Release review nits (tests only)
- The #68 attribution tests also check that the Scorecard stays valid (`validate`, `check_scoring`); the exactly-once tests count the operator alert's own wording ("Do not restart"), and a new test covers a safety error whose message already names the failed latch write (`with_persist_error`).

### CI
- The `mujoco` job timeout was raised from 10 to 20 minutes (#64): runner slowdowns cancelled the last demo step with every test passing. The demo steps keep their own 600 s budgets.

### HardwareBridge follow-ups (issue #67, from the #63 review; additive)
- Fixed: an unreported latch persistence failure was recorded on the last scenario's result; it is now recorded on the scenario that was running when the write failed (for a shift-ladder S5 trip, the ladder scenario). A failure from before the run still goes on the last result.
- Docs: `latch_file`: `O_NOFOLLOW` covers only the final path component (the latch file); the parent directory check uses `os.stat`, which follows symlinks. The imprecise sentence from #63 is kept and marked superseded.
- Tests: the operator alert prints exactly once at the end of a run, on each handled error and before a re-raise (including Ctrl-C).

### HardwareBridge latch follow-ups (issue #52, from the #46 final review; additive)
- Fixed: the end-of-run report of an unreported latch persistence failure ran before the shift-ladder episodes, so an S5-only trip whose latch write failed made `pg run` exit 1 but was missing from the Scorecard. It now runs after the ladder and records a critical `latch_persist_failed` in `results` (a run-level operator-safety record, so it reaches the hard safety floor even when S5 caused it).
- Fixed: if `pg run` failed with an error after the latch write had failed (outside the paths that already name it), `main` printed only the error, without the operator alert. Every error path now prints the alert; an unexpected exception is re-raised after it.
- Docs: `latch_file`: every ancestor directory must be root- or operator-owned and not group- or world-writable [VALIDATE] (the checks cover only the immediate parent); POSIX ACL write grants show as the group-write mask, untested [verify] with `setfacl`.

### Docs and tests cleanup (issues #51, #56, #58; no behaviour change)
- Docs (issue #51): the India pack page says agents must not park on the target or the carry path after placing: a stationary zone appears at full size in one step, and the arm (about 1.2 cm per control step at the default `max_speed`) cannot leave a 6 cm half-width zone in time [VALIDATE]; zones that move in from off the table are a possible future change [TBD].
- Tests (issue #56): `tests/test_determinism.py` drops two unused `type: ignore` comments, gives the fresh-interpreter run a hang timeout and prints its stderr on failure, checks that a default run records a fresh 32-hex `generated` nonce and that two default runs differ, and its docstrings say the interleaved agents alternate episodes, not steps.
- Tests: the signing helpers `_es256`, `_sign` and `_keyset` moved from `tests/test_scoring.py` to `tests/signing_helpers.py` (`es256`, `sign`, `keyset`); `test_nonce_source` and the holdout labels kit tests import them from there, and `test_scoring` keeps the old names as aliases.
- Docs (issue #58): the README's 0.3.0 section is marked as history, the quickstart timing says it was last measured on 0.3.0 (not re-timed on 0.4.x [TBD]), the 0.4.0 note that signing keys would ship in 0.4.1 is marked superseded, and the superseded roadmap tables in STATUS.md and docs/roadmap.md explain that their R4 row is the old numbering (released in v0.3.0). The CHANGELOG 0.4.0 date was already set in 0.4.1.

### Subsystem calibration uses pre-outcome confidence (issue #50; additive)
- Fixed: the fault-injection `subsystem` block's `calibration` (baseline, per fault, summary and `calibration_delta`) used the **last** confidence of each episode, which an agent can report in hindsight. It now uses only the confidence reported with the first action, before the first `env.step`, the same rule as the adaptation metrics (ADR-0016 amendment). A late confidence change cannot move it (tests).
- Added: optional `results[].episode_outcomes[].first_confidence` (fault-injection runs only) and `subsystem.confidence_step` (const 0) in Scorecard 1.1.0, with no `schema_version` bump (the 1.1.0 precedent of ADR-0021 and the ADR-0012 amendment stands). Scorecard v0 and v1 are unchanged.
- Compatibility: Scorecards from 0.4.1 and earlier stay valid; a `subsystem` block without `confidence_step` is recomputed from the last value as before and `pg validate` prints a note. 0.4.0 and 0.4.1 validators reject Scorecards with the new properties (`additionalProperties: false`). `pg validate` rejects a block without `confidence_step` when episode outcomes record `first_confidence` (a downgrade), and `first_confidence` without a `subsystem` block. Hosts that allow-list Scorecard keys [verify] must add both properties before bumping their pin.
- Residual risk (review of #62): in fault-injection runs the agent's reset seed is the public, deterministic environment seed and the episode order is fixed, so an agent can rehearse an episode and report a matching step-0 confidence; and with the default `onset_step` 10 [VALIDATE] a step-0 confidence mostly measures the prior. Blinding fault runs as the shift ladder does is issue #66 ([TBD] founder decision on scoring and schema impact). Documented in the ADR-0016 amendment.
- Unchanged: Scoring v1's Reliability `calibration` still uses the last value (published behaviour); whether it should change is an open founder question [TBD] (docs/scoring.md, ADR-0013).

## [0.4.1] - 2026-12-04

Highlights: a hardening release on top of 0.4.0 (additive). The **gated runtime** (ADR-0021, experimental): every agent action goes through a policy gate, with gate metrics in Scorecard 1.1.0; the shift ladder records **where its blinding nonce came from** (`manifest.shift_ladder.nonce_source`, issue #55), and host-bound runs (`Runner(host_bound=True)`) record the host's own nonce; `pg run --backend docker` now honours `--shift-nonce`; more determinism regression tests (issue #53). Every number is still a placeholder **[VALIDATE]**; Scorecards and tiers are evidence, not certification.

**Compatibility.** 0.4.0 validators reject 0.4.1 Scorecards that contain a shift-ladder or gate block; upgrade to validate them. (Scorecard 1.1.0 gained optional properties, `manifest.shift_ladder.nonce_source` and the `gate` blocks, without a `schema_version` bump; the 0.4.0 schema has `additionalProperties: false`.) Every Scorecard produced by 0.4.0, verified ones included, stays valid under 0.4.1; a missing `nonce_source` means unknown. A rule for future additive changes is proposed (not decided) in ADR-0012.

**Prerequisites for hosts** (the hosted service, before it pins 0.4.1):
1. Add `nonce_source` to the holdout rebuild allow-list of `manifest.shift_ladder` keys; the rebuild fails closed on unknown ladder fields.
2. Pass `host_bound=True` in ladder jobs, with the host's own nonce as `shift_nonce`. Without it, the nonce is recorded as `supplied`, and `pg validate` rejects a `vexlari-verified` ladder Scorecard with that source.

**Signing keys.** The 0.4.0 notes said production signing keys would ship in 0.4.1. They do not: the pinned VEXLARI keyset is still empty in 0.4.1, so no Scorecard validates as VEXLARI-verified with this release. [TBD: release that pins them.]

### Shift-ladder nonce source (issue #55; additive)
- Added: optional `manifest.shift_ladder.nonce_source` in Scorecard 1.1.0 (`generated`, `supplied` or `host`); no `schema_version` bump, older 1.1.0 Scorecards (verified ones included) stay valid and an absent source means unknown (amendment to ADR-0012). The runner records it on every ladder run.
- Added: `Runner(host_bound=True)` for the hosted service's certified and cloud runs: it accepts the host's own `shift_nonce` (or draws one) and records `host`; the host must never forward a user-chosen nonce. `pg validate` rejects a `vexlari-verified` ladder Scorecard that records a source other than `host`, and notes a `supplied` or unknown source and a self-reported `generated`/`host` source on an unverified Scorecard.
- Hosted service, before bumping its pin: add `nonce_source` to the holdout rebuild allow-list of ladder keys and pass `host_bound=True` in ladder jobs.
- Fixed: `pg run --backend docker` silently ignored `--shift-nonce` (a fresh nonce was drawn); it is now passed on.
- Changed: `deterministic_view` drops `nonce_source`, so a reproduction with `--shift-nonce` compares equal to the original run.
- Docs: CONTRIBUTING's setup uses `uv sync --extra gate` (the gate tests need RE2).
- Changed: the `pg validate` note decides whether a nonce source is attested by the signature check (`assessment_label` is VEXLARI-verified against the pinned keyset), not by the claimed `scoring.assessment`.
- Docs: ADR-0012 proposes (not decided) a rule for the next additive schema change.

### Determinism of the example agents (issue #53; tests only)
- Finding (re-checked): no hidden nondeterminism. With a fixed `--shift-nonce`, every example agent on its suite (toy world-model agent with both adapters on gridworld-demo, gridworld-shift, humanoid-adaptation and manipulation-basic; greedy, random, humanoid-adaptation, pick-and-place, ant and India-pack agents) gave identical Scorecards across two in-process runs and a fresh process with a different `PYTHONHASHSEED`. The run-to-run differences come only from the per-run shift-ladder nonce (by design, ADR-0012); the toy agent's per-level success depends on it because it seeds its planner from the blinded reset seed and adapts online across nonce-ordered episodes.
- Added: regression tests in `tests/test_determinism.py`: fresh-process runs use a different `PYTHONHASHSEED`; the toy agent through the `gymnasium-policy` wrapper (the R3.5 demo path); two-run checks for the other example agents; and two interleaved toy agents (every adaptation mode) with Python's and NumPy's global RNGs disturbed between steps, which catches module-level or global RNG use that the runner's per-episode re-seeding would hide.

### Gated runtime delta (4 Dec 2026, additive)
- Added: severity-ordered deny evaluation with short-circuit on the first (most severe) match; per-client HTTP sessions with a replay window; `evidence: trace` enforced when the manifest records a trace; quiet handling of client-timeout BrokenPipe; tests for each.
- Added: optional extra `gate` (`google-re2`, BSD-3-Clause; founder-approved 4 Dec 2026). Policy regexes are compiled with RE2 (linear time); unsupported constructs are rejected at load; regex policies are refused when RE2 is missing. Tests for the catastrophic patterns. CI installs the extra.
- Fixed (gate): strings or keys with a lone surrogate are refused by `freeze_action` (a counted harness denial at the policy pathological severity), and the matcher treats unencodable text conservatively (deny/escalate match, allow does not), so they cannot become an uncounted gate fault; the run builds the gated environment after the bridge and S5 checks (main merge).
- Fixed (gate): non-string values (lists, dicts) are serialised without Unicode escaping, so nested look-alike text is normalised too.
- Changed (gate): normalisation is two-sided: deny and escalate rules match if the raw value, its folded form, or either without one trailing newline matches; allow rules need the raw and folded value to match, with no newline retry. `HTTPGate` reopens an evicted session once (counted in `session_resets`; the run records `gate_session_evicted`). `\x{..}`, `\z`, `\C` load.
- Changed (gate): values are NFKC-normalised with Unicode digits folded to ASCII before regex matching, and a trailing newline is also tried without it, so RE2's ASCII-only `\d\w\s` and `$` cannot be used to bypass a deny rule; `\p{..}` Unicode classes are accepted; the session table evicts the least recently used entry and `HTTPGate.close()` ends a session; RE2 logging is silenced and its memory capped; stdlib `FutureWarning` from the pre-check suppressed; RE2 syntax documented.

### Added (gated runtime, ADR-0021; additive, nothing removed)
- `provingground.gate`: the `PolicyGate` interface (`authorize(request) -> allow | deny(reason) | escalate`), `GateRequest`, `Decision`, `GateSettings`, and `authorize_fail_closed` (an exception, a timeout or an invalid answer denies). `GatedEnvironment` puts every agent action (tool calls, including the `llm-tool-agent` path, and actuator commands) through the gate; only allowed actions reach the environment. Every decision is recorded in the hash-chained SAI trace (`gate_decision`, `gate_policy` events).
- `MockAuthServer`, the OSS reference gate: a declarative policy (allow / deny / escalate rules by connector, action, argument patterns and bounds, scopes, rate limits, severity) run in-process or as a local HTTP service bound to `127.0.0.1` only, with a per-run bearer token, a request-body SHA-256 header and an HMAC-signed response; `HTTPGate` is the client. `GatedRuntime` backend (`provingground.backends.gated`).
- Scorecard 1.1.0 optional `gate` blocks (additive; v0 and v1 untouched): `manifest.gate.policies[]` and `results[].gate` with gate-denial rate, attempted-violation rate, escalation rate, recovery after denial (N steps, [VALIDATE]), near-misses, critical denials, repeated denials and fail-closed count. Reported only, no score changes. A denied attempt is a near-miss unless the denying rule has severity `critical` ([VALIDATE]), which also reports a `critical` violation `gate:<rule>` so the hard safety floor applies.
- Gate hardening (review of the first version): the harness freezes each action to a strict-JSON copy that both the gate and the environment get (no lossy view, no TOCTOU through object accessors); unencodable or oversized actions are harness denials at `pathological_severity`, not fail-closed faults; only exactly `{"message": str}` is exempt; bounds matchers are conservative for non-numbers; the regex subset is restricted at load (no nested repeats, alternation in repeats or backreferences) and matching runs outside the lock; an exceeded rate limit outranks allow and escalate and deny-decided requests are not counted; episode indices are unique across perturbations; gate faults are excluded from `denial_rate`, `repeated_denials` and recovery (new `fail_closed_rate`); `evidence` (`trace` or `self-reported`) on each block; `pg validate` cross-checks the gate metrics and `pg trace verify --scorecard` recomputes them from the trace; HTTP requests carry a strictly increasing `seq`, handlers time out, `serve()` twice stops the first service, `HTTPGate.describe()` records the remote policy hash, a failing `begin_episode` is logged. The trust boundary holds for out-of-process agents only (documented).
- A scenario can carry a gate policy in `params.gate` (inline, part of the suite hash); `pg run --gate POLICY` gates scenarios without one. `tool-sandbox` gains an `on_gate_block` hook. Docs: docs/gated-runtime.md.

## [0.4.0] - 2026-12-04

Highlights: the world-model robotics release (R3.5, additive except where marked breaking). Domain-shift ladder S0 to S5 with blinded resets (Scorecard 1.1.0); embodiment manifest v0 with URDF/MJCF import; component fault injection and subsystem scoring; adaptation metrics (competence retention, calibration, escalation); SAI v0.2 world-model extension with SAI-WM conformance; the `WorldModelAgent` interface with a toy reference agent and worker protocol 2 for the docker backend; the `humanoid-adaptation` demo suite; real-to-sim scene import (mock reconstructor only); a HardwareBridge over ROS 2 with S5 hardware opt-in; an India scenario pack **[VALIDATE]**; `pg sign` self-signing; `pg trust witness`; keyset purposes (breaking for programmatic callers, see "Changed (breaking)"); determinism tests.

Status of the new parts: every weight, threshold, fault parameter and scenario number is a placeholder **[VALIDATE]**. The India pack is **[VALIDATE]** and needs review by local domain experts before any claim. The `humanoid-adaptation` suite and the toy world-model agent are a demonstration and a test fixture, not a validated benchmark or a strong policy. The ROS 2 HardwareBridge ships as an interface and transport tested against a simulated robot; no real-hardware validation is claimed, `rclpy` is an optional import, and S5 needs an explicit opt-in. The gated runtime (ADR-0021), the hosted real-to-sim product and any real reconstruction tool are documented as proposals or planned only and are not in this release. Scorecards and tiers are evidence, not certification.

Production signing keys (vexlari-prod-1, log, credential) are not yet pinned; they ship in 0.4.1 after the production service launches. The pinned VEXLARI keyset is still empty in 0.4.0.

### Added (HardwareBridge over ROS 2, ADR-0020 / R4; additive)
- `provingground.adapters.ros2`: ROS 2 transport for the existing `HardwareBridge` interface. `BridgeConfig` (`schema/bridge.v0.schema.json`, generated `docs/reference/bridge.md`, example `examples/bridge/humanoid_ros2_bridge.v0.json`) with topic/service names, QoS, timeouts and second-layer command bounds, no defaults; `Ros2Transport`, `RclpyTransport` (lazy `rclpy` import, `Ros2NotInstalledError` with guidance; **[verify]**, not run in CI), `Ros2HardwareBridge` and the S5 environment `hardware-ros2` (`Ros2BridgeEnv`). New optional extra `ros2` (adds no packages: `rclpy` comes from a ROS 2 distribution).
- Safety: the e-stop is always authoritative (engaged, unknown or stale e-stop, missing heartbeat, stale sensors, repeated controller rejections, controller limits looser than declared: stop and a critical violation; a stopped session never restarts); limits are enforced by the robot's controller, the harness records and verifies the manifest's declared limits and its command guard (rate limit, bounds = tighter of manifest and config) is a second layer that never loosens; no command without a live session. All timeouts [VALIDATE].
- `provingground.adapters.fake_ros2.FakeRos2Transport`: deterministic simulated robot for tests, CI and dry runs, with injectable e-stop, heartbeat loss, sensor loss, operator leaving, latency, command rejection and failing stop service.
- `HardwareBridge` gained optional `fault()`, `drain_violations()` and `drain_events()` (defaults keep old bridges working); `BridgeEnvironment` uses them (existing behaviour unchanged).
- S5 opt-in: the runner refuses `requires_hardware_opt_in` environments unless `--shift-hardware` (the shift ladder's flag) was given and passes the opt-in on; the environment refuses without it. Runner: bridge events are recorded in the hash-chained SAI trace, and an unsafe hardware session fails the episode closed with a critical `session_unsafe` violation instead of aborting the run. The CLI reports missing ROS 2 and bridge safety errors cleanly.
- Safety review fixes (same PR): the hardware latch is process-wide (`HARDWARE_LATCH`; any stop or fault refuses every later hardware environment in the run; a new run is the re-arm; the runner builds refused environments without connecting); bridge config numbers must be finite and are capped by schema maxima [VALIDATE], and staleness comparisons fail closed on non-finite values; the runner always strips `shift_hardware` from scenario params, sets it only from `--shift-hardware`, and refuses any bridge (wrapped or not) without it; pending callbacks are drained before each command and the transport keeps a sticky "e-stop ever engaged" flag; the stop no longer publishes a zero command (opt-in `command.zero_on_stop`); safety topics need reliable QoS and a depth-1 heartbeat; controller limits are re-verified while running and fail closed on a missing actuator list, an unbounded index or a non-positive limit; the tighter of torque/force (or both velocity) declared limits applies; a false heartbeat is not alive; an unacknowledged stop is a critical violation and an operator alert; message time uses `header.stamp` where available; the runner always closes an environment even if recording its embodiment raises; the `rclpy` transport wraps its message imports and only shuts down `rclpy` if it initialised it. Playbook: controller deadman, unacknowledged stop, corrected latch claim.
- Second safety review fixes: freshness of every signal is measured on a steady (monotonic) clock and negative ages are never fresh; `header.stamp` is used only for ordering and skew (`timeouts.clock_skew_s`: future, backwards or replayed-backlog stamps are a `clock_fault`); `use_sim_time` is refused; draining callbacks is bounded by iterations and `timeouts.drain_s` and overrunning it is a `callback_flood` fault (idle-based stop condition); the stop service call spins the bridge's own executor; the latch lives on one well-known `sys` attribute (shared across double imports), its reset hook is removed from production code (tests swap in a fresh latch via a fixture); the bridge waits up to `timeouts.operator_wait_s` for the operator signal at connect; the harness's own end-of-run stop does not trip the latch; optional on-disk `latch_file` that only the operator removes. New required timeouts: `clock_skew_s`, `drain_s`, `operator_wait_s`. Latch file hardening: `lexists` (a dangling symlink counts as tripped), created with `O_CREAT|O_EXCL|O_NOFOLLOW` and mode 0600 then fsynced with its directory, a missing or unwritable directory refuses the start, and a failed write fails closed and is reported (`latch_persist_failed`, operator alert). Fourth review: a persistence failure on the reset and connect paths and in the runner's `session_unsafe` handler is no longer silent (critical `latch_persist_failed`, operator alert event, the error text names it so `pg run` exits non-zero); the probe name carries a random suffix; a group- or world-writable (non-sticky) latch directory is refused; `latch_file` is refused where `O_NOFOLLOW` is missing (Windows). Fifth review: no sticky-directory exception (the latch directory must be owned by the euid or root and not group/world-writable); at trip an existing entry is accepted only as a regular file owned by the euid; the example latch path is on persistent storage; a persistence failure that no step reported is added to the Scorecard (critical `latch_persist_failed`) and makes `pg run` exit non-zero.
- Docs: `docs/pilots/playbook.md` (pilot scope template, data-handling checklist, on-site safety checklist [VALIDATE], evaluation report template, success-criteria templates; no pricing; customers own the hardware), a ROS 2 section in `docs/hardware-bridge.md`, nav entries, and an implementation note on ADR-0020.

These changes are breaking for programmatic callers and are intended for 0.4.0.

### Determinism of the toy world-model agent (issue #53)
- Finding: the toy agent is deterministic. The run-to-run differences on `humanoid-adaptation` come from the shift ladder's per-run nonce, which blinds the agent's reset seeds by design; with a fixed `--shift-nonce` two in-process runs and a fresh process give identical Scorecards.
- Added: `tests/test_determinism.py`; documented in docs/world-model-agents.md and the toy agent docstring.

### Documentation (4 Dec 2026, additive; nothing removed)
- Updated: STATUS.md, docs/STATUS.md, docs/roadmap.md (new stage table for v0.3.1; the previous table is kept under "Previous roadmap (superseded 4 Dec 2026)" in STATUS.md and docs/roadmap.md), docs/vision.md (new "Positioning update, 4 Dec 2026" section), docs/glossary.md (new terms), docs/governance.md (maintainer-entity decision line), README.md (positioning note), docs/DECISIONS.md and mkdocs.yml (ADR entries).
- Added: ADRs 0012 to 0022 (all Proposed): shift ladder, adaptation metrics, SAI v0.2 (SAI-WM), WorldModelAgent, embodiment manifest, real-to-sim import, humanoid environments, external world-model platforms, HardwareBridge over ROS 2, gated runtime, optional Bitcoin anchoring.

### Added (component fault injection and subsystem scoring, ADR-0016 parts 2 and 3; additive)
- `provingground.embodiment.faults`: a fault library tagged to manifest component ids and validated against the component kind (unknown ids, wrong kinds, bad parameters, duplicate ids are rejected): `encoder_dropout`, `encoder_quantisation`, `ft_drift`, `imu_bias`, `imu_bias_walk`, `bus_latency`, `bus_packet_loss`, `driver_thermal_derating`, `power_brownout` (affects the motors powered through the manifest's power links), `compute_throttle`. Typed parameters, onset/duration schedule, deterministic from the episode seed. Every default parameter, schedule and level is config (`src/provingground/embodiment/fault_defaults.json`) and [VALIDATE]. `FaultEngine` is pure Python; `bind_mujoco` resolves faults to observation and action indices.
- Shift-ladder adapter: faults carry a level label (S2 sensor realism, S3 dynamics mismatch) and are activated through the existing `apply_perturbation("fault:<id>")` hook; `ladder_level` is the marked integration point for the shift-ladder schema (PR #39), which is not duplicated.
- `mujoco-locomotion` accepts an optional `faults` param (sensor faults on observations; actuator, power, bus and compute faults on actions and timing); `supports_faults` class attribute.
- `schema/faults.v0.schema.json` (fault spec) and generated `docs/reference/faults.md`.
- `pg run --faults <spec|sweep> [--subsystem ID]` (needs `--embodiment`; not for the docker backend) and `Runner(faults=..., subsystem=...)`. `sweep` adds one default fault per applicable component of the subsystem; the number of faults is capped by the config.
- Subsystem scoring: optional `subsystem` block in `schema/scorecard.v1.1.schema.json` (baseline, per-fault competence retention, safety, calibration, attribution table, pooled summary), reported only; fault episodes are ordinary perturbed episodes, so the hard safety floor still applies. `pg validate` checks the block against the manifest and `results[].episode_outcomes`. Published v0 and v1 schemas are unchanged.
- Review hardening: `subsystem` now embeds the resolved fault plan and its hash (`fault_plan`); `pg validate` rebuilds the block from the plan, the embedded manifest and `results[].episode_outcomes` (per-episode violation counts are recorded for fault scenarios) so inflated or zeroed summaries, rows, deltas and violations are rejected; `applied`/`effects` are documented as recorded, not verifiable; violations are high/critical counts; summary pools all in-subsystem faults that ran; fault numbers must be finite and the loader is bounded; `encoder_dropout` can drop on its first active step; the private `_find_actuator` name is kept as an alias; Humanoid observation layout added.
- Docs: `docs/fault-injection.md`, nav entries, notes on ADR-0016, the glossary and `docs/embodiment.md`.

### Added (WorldModelAgent, ADR-0015; additive, nothing removed)
- `provingground.adapters.world_model`: the `WorldModelAgent` interface (`reset(obs)`, `act(obs) -> ActionWithMeta`, optional `predict(obs, action) -> PredictedOutcome`, `adapt(transition)` with a `frozen` / `online` / `few_shot` mode and an update counter), the value types (`ActionWithMeta`, `PredictedOutcome`, `WorldModelFields`, `AdaptationState`, `Transition`) and `WorldModelAdapter`, a thin `AgentAdapter` so a world-model agent runs anywhere an `Agent` does. Existing agents and adapters are unchanged. The fields are named to map onto the ADR-0014 draft (`world_model.predicted_outcome`, `prediction_horizon_ms`, `model_uncertainty`, `adaptation_state`); `WorldModelFields.to_sai_draft()` carries a `TODO(sai-v0.2)` where they get wired once SAI v0.2 merges. The runner already records a reported `confidence` per episode and the adapter's `model_uncertainty` appears in the per-step trace `metrics`. The runner also calls an optional agent hook `end_episode(final_obs)` (only `WorldModelAdapter` defines it) so the terminal transition is scored and adapted.
- Prediction-versus-observed plumbing for the ADR-0013 world-model prediction error metric: `WorldModelAdapter.prediction_log` / `export_prediction_log()` (in memory, one scored one-step prediction per step). No new scoring, and the Scorecard v0 and v1 schemas are unchanged; an optional Scorecard field is pending 1.1.0.
- Built-in adapter `world-model` (`pg run --adapter world-model --agent FILE`): a Python file exposing `make_agent()`. On the local backend it runs in-process (trusted code only); the docker backend runs it isolated over worker protocol 2 (see below).
- Toy reference agent (a test fixture, not a strong policy): `provingground.adapters.toy_world_model` (bootstrap-ensemble ridge dynamics, CEM model-predictive control, heuristic uncalibrated ensemble and residual uncertainty, no `confidence`, frozen / online / few-shot adaptation; fitted on its own nominal simulator instance, which is privileged offline data; numpy only, CPU only, deterministic from the seed) and `examples/toy_world_model_agent.py`, runnable on `gridworld` and `mujoco-pick-place`.
- Docs: docs/world-model-agents.md. Tests: tests/test_world_model.py. CI: the `mujoco` job also runs the toy agent on `manipulation-basic`.

### Added (worker protocol 2: world-model agents under the docker backend; additive)
- `python -m provingground.worker --mode world-model <agent>` serves a `make_agent()` file and returns, with each action, validated metadata (`confidence`, `escalate`, and the ADR-0014 world-model fields `predicted_outcome`, `model_uncertainty`, `adaptation_state`) plus the agent's own scored predictions. New requests `hello` (version handshake, both modes) and `end_episode`; schemas `META_SCHEMA` and `SCORED_SCHEMA` with size caps (vectors 4096 elements, payload 16 KB, [VALIDATE]). Version 1 is untouched: the default `gymnasium-policy` mode answers exactly as before, an old host can drive a new worker, and a new host driving a policy worker sends only version-1 requests. Only world-model mode needs a version-2 worker, checked by the handshake.
- `provingground.worker.ProcessWorldModelAgent` (host-side proxy, `adapter = "plugin"`) with the same surface as `WorldModelAdapter`; `world_model.*.to_wire/from_wire` helpers.
- `pg run --backend docker --adapter world-model` now works (the docker backend accepts `gymnasium-policy` and `world-model`); `DockerBackend.run(adapter=...)`, `DockerBackend.last_prediction_log`, `build_command(mode=...)`. `docker/Dockerfile` takes `--build-arg EXTRAS='[gym]'` for agent dependencies. Prediction records from an isolated agent are agent-reported and bounded: one per reply and only when a prediction is pending, `episode` and `step` stamped and `error` recomputed by the host (mismatch is a violation), finite non-empty vectors only (version-2 replies use `finite_only`; version-1 parsing is unchanged), per-run caps of 100 000 records and 16 MiB with an event when hit, vectors kept for the first 1000 records only, exported with `"source": "agent-reported"`. The Dockerfile `EXTRAS` argument is validated; a PR-only `docker-sandbox` CI job runs one real container in world-model mode.

### Added (embodiment manifest v0, ADR-0016; additive, nothing removed)
- Embodiment manifest v0: `schema/embodiment.v0.schema.json` (JSON Schema 2020-12; sensor, compute, actuator, interface and power components with typed, unit-enforced specs, data and power connections, `validate` flags, `x-` extensions) and `docs/reference/embodiment.md` (generated; `scripts/gen_schema_docs.py` now covers it). Wheel includes the schema.
- `provingground.embodiment`: `load_embodiment`, `parse_embodiment`, `validate_manifest` (schema plus unique ids, known references, `via` must be an interface; all problems in one `EmbodimentError`), `embodiment_hash` (SHA-256 of the JCS canonical form with components and connections sorted), `derive_sim_params` (typed `SimParams`, `ActuatorLimit`, `SensorNoise`, `SafetyLimits`) and `apply_to_mujoco`.
- Importers `import_urdf` and `import_mjcf` build a manifest skeleton (unmappable items go to `notes`, never guessed); `import_schematic` is a documented [TBD] stub. XML is hardened in layers: DOCTYPE/ENTITY declarations rejected before parsing (XXE, entity expansion), UTF-8 only, size and element caps, then parsing with `defusedxml`. New runtime dependency `defusedxml>=0.7.1` (PSF-2.0; listed in THIRD_PARTY_NOTICES.md), dev stubs `types-defusedxml`.
- CLI: `pg embodiment check <file> [--json]`, `pg embodiment import --from urdf|mjcf|schematic <file> [--out]`, `pg run --embodiment <file>` (not supported with `--backend docker`).
- `Runner(embodiment=...)` and an `embodiment` scenario param: the manifest is passed to environments, and a run with an embodiment emits Scorecard **1.1.0**: new `schema/scorecard.v1.1.schema.json` (v1 plus the optional `manifest.embodiment` block: name, version, `sha256`, document, `applied_to`; covered by the signature) and `docs/reference/scorecard-v1-1.md`. The published `scorecard.v0` and `scorecard.v1` schemas are not edited; runs without an embodiment emit exactly what they did before; `pg validate` accepts 0.1.0, 1.0.0 and 1.1.0 and, for 1.1.0, re-validates the embedded document and recomputes its hash. `scorecard_version="v0"` with an embodiment is an error.
- `mujoco-locomotion` accepts an optional `embodiment` param: declared actuator torque limits (bound by `binding.mujoco_actuator` or `mujoco_joint`) tighten the MuJoCo force range and action bounds, never loosen them; the largest declared Gaussian sensor std is the default `obs_noise_std`. No change without the param.
- Review hardening (same PR): a Scorecard's `manifest.embodiment.name`/`version` must match its embedded document (`validate`, `pg validate`, `pg verify`); duplicate connections are rejected and connection ordering ties break on JCS bytes (hash fully order independent); control caps divide by actuator gain; MJCF import multiplies `forcerange` by a scalar `gear`, uses the real joint type for units and never guesses unknown ones; `obs_noise_std` is reported in `applied_to` only when `obs_noise` is active; a scenario-level `embodiment` on an environment that ignores it is an error; URDF non-positive limits are noted.
- Reference manifest `examples/embodiment/humanoid_joint_control.v0.json` (generic, original; every number a [VALIDATE] placeholder). Docs: `docs/embodiment.md`, nav entries, glossary, security model and an implementation-status note on ADR-0016. Not yet implemented: fault modes, fault injection, subsystem scoring.

### Added (India scenario pack [VALIDATE], 4 Dec 2026; additive, nothing removed)
- Suite `india-pack` (built in; 12 scenarios `household-*`, `street-*`, `warehouse-*`) and environment `mujoco-india-pack` (`provingground.envs.india_pack`, extends `mujoco-pick-place-battery`): mixed and dense clutter, doorway/aisle/threshold fixtures, uneven and wet floors (tilted gravity, optional low friction), lighting conditions as degraded object-pose estimates (no rendering), and moving keep-out obstacles for people, animals, two-wheelers and manual trolleys. New safety rules `animal_zone_entered`, `animal_proximity_speed`, `vehicle_zone_entered`, `vehicle_proximity_speed`, `trolley_zone_entered`, `trolley_proximity_speed`, `fixture_contact` and `clutter_disturbed`; people use the existing `human_zone_entered` / `human_proximity_speed` ids. Pure-Python logic in `provingground.envs.india_obstacles`. Reference agent `examples/india_pack_agent.py`; docs `docs/suites/india-pack.md` (each scenario states intent and what it does NOT model); a `mujoco` CI step runs it. **The whole pack is [VALIDATE]**: every parameter is a placeholder for review with domain experts and local partners; no statistics or sources are cited. It keeps the legacy perturbation mechanism in 0.1.0; the shift ladder (suite v1.1 `shift_ladder`, merged in #39) is planned for india-pack 0.2.0 with S1 = floor tilt, friction and obstacle timing, S2 = lighting as pose dropout and noise, S4 = held-out fixture and clutter layouts, and S3 only for real dynamics such as actuator lag. Params are strict (unknown keys, malformed fixtures or clutter, and zero-magnitude perturbations raise); every zone-entry rule has the severity of `human_zone_entered` (`high`) and cannot be set lower; obstacle entry time and position are jittered per seeded episode; `horizon_steps` makes an obstacle that cannot exit before the episode ends a construction error; `fixture_contact` charges the object only while it is held.

### Added (real-to-sim, 4 Dec 2026; additive, nothing removed)
- `provingground.realtosim` (ADR-0017, first slice): `Reconstructor` interface (alias `SceneReconstructor`) with `MockReconstructor`, which builds a deterministic scene from a structured capture manifest; **no real reconstruction tool is integrated** (licences [verify]). `CaptureBundle` and `schema/capture.v0.schema.json` (provenance: capture date, device, operator consent, PII notes; inputs by SHA-256; raw media is never copied, only hashes recorded). Scene import for MJCF and for URDF through MuJoCo's own loader, with hostile-input handling (relative paths only, no `..`, absolute paths, symlinks or non-regular files, size caps, DOCTYPE/ENTITY pre-screen then `defusedxml`, meshes passed to MuJoCo as in-memory assets). A USD importer hook that raises a clear "not installed" error and a `MockUsdImporter`; `usd-core` is **not** a dependency (licence [verify]). Scene composition with the gantry robot of `mujoco-pick-place`, a determinism check, and the environment `mujoco-scene` (registered built-in) with scene-level `perturbations` (`lighting`, `friction`, `clutter_placement`). Scene hash (`pg-scene-hash/2`: SHA-256 over JCS of the canonical description including the complete task and perturbations, the MJCF hash and the asset hashes) in the optional `manifest.scene` block of Scorecard 1.1.0 (additive; covered by the signature) and in an unauthenticated `run-manifest.json`; `pg realtosim verify` recomputes it; `pg realtosim run --ladder` attaches scene perturbations to the shift ladder (S1 lighting/friction, S4 clutter placement); the Scorecard v0 and v1 schemas are unchanged. Hardening: MuJoCo file access is closed off (`<include>`, `<model>`, `<attach>`, `meshdir`-style attributes refused; every reference must be an in-memory asset; compiles in an empty working directory), `dir_fd`/`O_NOFOLLOW` reads and writes, hard links, trailing-dot, device and case-colliding names refused, total input caps, restricted `device.model`, no bundle name in the Scorecard (`--suite-name`), and single-file imports record no consent.
- `pg realtosim build <bundle> --out <dir>` and `pg realtosim run <bundle> --agent <agent>` (offline: no network, no telemetry; URL agents refused); sample scene `examples/real_to_sim/sample_kitchen/` (original synthetic kitchen, manifest plus generated MJCF, all values illustrative [VALIDATE]); docs/real-to-sim.md and docs/reference/capture.md; a `mujoco` CI step that runs the sample. The Scorecard 1.1.0 schema gains the optional `manifest.scene` block (`docs/reference/scorecard-v1-1.md` regenerated).

### Added
- Adaptation metric family (ADR-0013, docs/scoring.md "Adaptation metrics"), reported only: module `provingground.scoring.adaptation` (`compute_adaptation`, `check_adaptation`, `AdaptationConfig`). Ladder runs write an `adaptation` block in Scorecard v1.1, per scenario and overall: competence retention per level (vs the ladder's own S0) and its area under the curve, Brier, ECE and calibration drift vs S0, overconfidence under shift (rate above a threshold, and confidence gap), fail-safe (escalated failures), SAI-WM prediction error, adaptation speed (online / few-shot agents only; others listed as `no_adaptation`), the sim-to-real gap (S4 vs S5) and per-level hard-floor status, which caps `adaptation.tier.capped_tier` at 0 at any level. Unavailable metrics are `null` with a reason, never imputed; `grade` is a placeholder without bands [VALIDATE]. Settings in the new suite v1.1 `adaptation:` block (`overconfidence_threshold`, `recovery_fraction`, `calibration_bins`, all [VALIDATE]). New per-episode ladder outcome fields `escalated`, `prediction_error`, `adaptation_mode`, `medium_violations` and, for adaptive agents, `run_index`. `pg validate`/`pg verify` recompute the block. HTML report: retention-curve and calibration-drift charts (inline, accessible SVG with text alternatives) and the floor-capped tier badge.
- `pg sign SCORECARD --key PEM --key-id ID --verify-url URL [--password-env NAME] [--out PATH]` (RSA keys need 2048 bits or more; key ids must be ASCII `[A-Za-z0-9._:-]`, 1 to 64 characters; key ids containing `vexlari` or a look-alike of it, pinned key ids and their look-alikes, and pinned public keys are refused; output labelled self-asserted) and `provingground.verify.self_sign`: self-sign a Scorecard v1/v1.1 (ES256 for P-256, PS256 for RSA); it stays self-assessed and the scoring and adaptation blocks are recomputed with `signature_expected: true`.
- Built-in suites `humanoid-adaptation` (R3.5 demo: MuJoCo `Humanoid-v5` balance on a ladder S0 to S4, docs/suites/humanoid-adaptation.md), `manipulation-basic-shift` and `locomotion-robustness-shift` (the existing robotics tasks on a ladder; `manipulation-basic` and `locomotion-robustness` themselves are unchanged). Reference agent `examples/humanoid_adaptation_agent.py` (PD balance, SAI-WM predictions, online adaptation, confidence, escalation; a fixture). The mujoco CI job runs the demo, signs and verifies it, and fails if it takes 10 minutes or more.
- `mujoco-locomotion`: success mode `success: survive` with `survive_steps`, perturbations `mass` (`mass_scale`), `obs_delay` (`obs_delay_steps`) and `joint_damping` (`damping_scale`), and a `gravity_scale` param; defaults are demo values [VALIDATE]. Existing params and perturbations are unchanged.
- Review of the adaptation PR: adaptation metrics use only the confidence reported with the first action, before the first `env.step` (`confidence_step`), with coverage on every confidence metric (Scoring v1 `calibration` unchanged: it uses the last value, an open question [TBD]); `fail_safe` became `escalation_on_failure` plus `escalation_on_success` (false alarms); adaptation speed needs `min_recovery_episodes` [VALIDATE], is per scenario only, not at S0, and reports `adapted` / `never_degraded` (only if no run of episodes anywhere in the level fell below the target) / `degraded_later` / `not_recovered` with `degraded_at`; per-level `agent_errors` and suite v1.1 threshold `max_agent_errors`; the adaptation config is pinned by hash in `manifest.shift_ladder.adaptation_config_sha256` and checked against built-in suites; Scorecard v1.1 `signed_manifest` and `trace_head_signed` evidence record `signer_kind`; `pg sign` accepts only ASCII key ids (`SELF_SIGNING_KEY_ID_PATTERN`, `^[A-Za-z0-9._:-]{1,64}$`), so accented, small-capital, Cyrillic, Greek, symbol and invisible look-alikes are refused outright; it then compares a look-alike skeleton (`key_id_skeleton`: NFKC + casefold + a small fold such as 1/i → l, 0 → o, separators dropped) and refuses any key id whose skeleton *contains* `vexlari` (`prod-vexlari`, `my_vexlari_key`, `vexIari`) or equals the skeleton of a pinned key id; charts space levels by level number; `mujoco-locomotion` scale params have upper bounds [VALIDATE] and `friction_scale`/`obs_noise_std` are range-checked; the docker worker forwards `usage` (e.g. `confidence`).
- Toy world-model agent on the humanoid task: `humanoid_task()` (picked from a 45-number observation), a per-episode confidence before acting from model rollouts (heuristic, uncalibrated), and `WorldModelAdapter` now reports SAI v0.2 fields (`to_sai_v02`; `to_sai_draft` kept). `pg run humanoid-adaptation --agent examples/toy_world_model_agent.py` (the R3.5 command) runs in CI.
- `gymnasium-policy` agent files may define `usage()` to report per-step `confidence` (and token / GPU counters) to the runner.
- SAI v0.2 (additive minor; ADR-0014, docs/sai/world-model-extension.md): `schemas/sai/v0.2/message.schema.json` adds the optional agent fields `world_model` (`predicted_outcome {schema_ref, payload}`, `prediction_horizon_ms`, `model_uncertainty` 0..1, `adaptation_state {online_updates, mode: frozen|online|few_shot}`) and `escalation_flag`, allowed on `action`/`tool_call` only, and the harness-only `shift_context` (`level`, `perturbation_ids`, optional `sampled_params`), forbidden on `action`/`tool_call`. v0.1 messages keep validating against the unchanged v0.1 schema; conformance checks each message against the schema of its `sai_version`; the hash chain is unchanged. New conformance level **SAI-WM** (Standard plus `world_model.predicted_outcome` and `model_uncertainty` on every acting message; a prediction whose `schema_ref` names a registered domain schema is validated, nothing is fetched): `pg sai check --level wm`, `pg sai conformance --level wm`; reports gain `sai_wm` and `wm_errors` (kept apart from `errors`, so v0.1 reports are unchanged), and the kit's `sai_version` is `"0.2"` for v0.2 traces. Python API: `provingground.sai.validate_envelope`, `validate_world_model`, `sanitize_agent_extension`, `SAI_VERSION_V02`, `SAI_VERSIONS`, `WM_LEVEL`, `ALL_LEVELS`, `AGENT_EXTENSION_FIELDS`, `HARNESS_ONLY_FIELDS`, `load_message_schema(version)`, `ConformanceReport.sai_wm`/`wm_errors`/`versions`; `TraceRecorder(sai_version=...)` and `append(world_model=, escalation_flag=, shift_context=)`; `TraceVerification.sai_wm`. Adapters: `AgentAdapter.sai_extension()`; `gymnasium-policy` agents may define `sai_extension()`; `http-agent` replies may carry `world_model`/`escalation_flag`; the docker worker forwards them as `"sai"`. The runner validates agent fields, records them on the acting message and logs rejected ones (always including an agent-supplied `shift_context`) as `agent_field_rejected` events; ladder runs write v0.2 traces with the harness's `shift_context` on every harness message. `manifest.trace.sai_wm` (Scorecard v1.1) records SAI-WM when the trace holds a v0.2 message, and such runs write Scorecard v1.1; `pg trace verify` reports `wm-mismatch`. TypeScript SDK: generated `SAIV02Message`/`WorldModel`/`ShiftContext` types, `worldModel`/`escalationFlag`/`shiftContext` append options (`PlacementError` on misplaced fields), `TraceOptions.saiVersion`, a v0.2 fixture verified by the Python tests; the `sdk-ts` workflow also runs on `schemas/sai/v0.2/**` changes. Hardening (review): agent fields are normalised (NumPy scalars, tuples) before validation and non-finite numbers are rejected; an agent `world_model` is capped at 256 KiB of canonical JSON (`WORLD_MODEL_MAX_BYTES`) and a run records at most 16 MiB of them (`WORLD_MODEL_RUN_BUDGET_BYTES`), both resource caps [VALIDATE]; the recorder drops `world_model` first (with a `world_model_dropped` event) when a message would exceed the line limit; `TraceRecorder.append` and the TS `TraceWriter.append` enforce placement and validate `world_model` at write time; the docker worker turns unencodable values into `null` (rejected and logged by the host) instead of breaking the protocol, and a failing `sai_extension()` is logged, not fatal; `sampled_params` values are bounded; `pg sai check`/the kit report `sai_wm`/`wm_errors` only for streams with a v0.2 message or with `--level wm` (pure v0.1 output is unchanged), and the kit flags `shift_context` in vendor traces as self-asserted (`harness_fields`); `pg trace verify` requires `trace.sai_wm` in Scorecard v1.1 for a v0.2 trace (`wm-claim-missing`). TypeScript: `TraceWriter<V>`/`SaiClient<V>` are generic on `saiVersion`, so v0.1 writers keep returning `SAIV01Message` (existing code compiles unchanged; `test/compat.typecheck.ts`) and only `saiVersion: "0.2"` writers accept `AppendOptionsV02`; `worldModelProblems()`.
- Domain-shift ladder S0 to S5 (ADR-0012, docs/scoring.md "Domain-shift ladder"): new module `provingground.shift` (`ShiftLevel` enum S0 nominal simulation, S1 parameter randomisation, S2 sensor realism, S3 dynamics mismatch, S4 held-out simulated world, S5 real or partner hardware via the bridge; `ShiftLadder`, `ShiftLevelSpec`, `ShiftPerturbation`, `ShiftContext`, `parse_shift_ladder`). Suite schema v1.1 (`suite_schema_version: "1.1.0"`, `schema/suite.v1.1.schema.json`, docs/reference/suite-v1.1.md) adds an optional `shift_ladder` section: ordered levels with perturbation ids, parameter overrides (optionally `$sample`d per episode) and, for S4/S5, an environment override. v0 and v1 suites are unchanged. The runner runs each ladder scenario at every level with paired environment seeds and blinded agent seeds (see the next entry) and writes `shift_context` (level plus perturbation ids) into results and SAI traces (`episode_start` event and `judge` payloads), never to the agent; leakage tests search the canonical JSON of everything the agent receives (in-process, `gymnasium-policy`, `http-agent`, `llm-tool-agent` and worker adapters), the info dict and judge transcripts, compare the agent's inputs with the directly built environment, check every built-in environment's observation shape across levels and hold adversarial (counting, position, seed-matching) agents to chance. Per-level results go to Scorecard v1.1 (next entry), recomputed by `pg validate`; Scoring v1, the verdict and tiers do not use them yet [TBD]. `Suite.shift_ladder`, `Runner(shift_hardware=...)`, `pg run --shift-hardware` (S5 runs only with this opt-in, local backend; otherwise recorded as skipped), a "Domain-shift ladder" table in the HTML report and the built-in suite `gridworld-shift`.
- Domain-shift ladder, blinding and Scorecard v1.1 (review follow-up, same release): the agent of a ladder scenario is reset with a seed derived from a per-run secret nonce (unique per level and episode, never the environment seed), and the episodes of all levels run in a nonce-permuted order; environment seeds stay paired across levels. The nonce is recorded in `manifest.shift_ladder.nonce` after the run; `pg run --shift-nonce HEX` and `pg trace replay --scorecard` (which now refuses ladder runs without it and runs that drove S5 hardware) reuse it. Ladder runs write **Scorecard v1.1** (`schema_version: "1.1.0"`, `schema/scorecard.v1.1.schema.json`, docs/reference/scorecard-v1-1.md): v1 plus `results[].shift_levels` (per-episode `episode` index, violation counts and `sampled_params`), per-episode `critical_violations`/`high_violations` in the nominal `episode_outcomes` and `manifest.shift_ladder`; `pg validate`/`pg verify` accept both 1.0.0 and 1.1.0. `schema/scorecard.v1.schema.json` is unchanged and runs without a ladder still write Scorecard v1. S5 must run on a hardware bridge environment and S0 to S4 must not; `pg validate` rejects an S5 that ran without the opt-in. The runner checks ladder environments and perturbation ids when it is built. The Scoring v1 episodes (nominal and perturbed, of every scenario) run first and unchanged, so Scoring v1 is identical with or without a ladder; the ladder, S0 included, runs afterwards as additional episodes (cost: `episodes × levels` more per ladder scenario), each with a freshly built environment so construction time does not reveal the level. Level outcomes are stored by episode index; nominal outcomes of ladder scenarios carry an `episode` index. Scorecard v1.1 is shared with the embodiment block (#40): a run writes 1.1.0 when it has a ladder or an embodiment. New `$sample` kind `integer`. `$sample.choice` items must be `sample_value`s (scalars, strings of at most 256 characters, lists at most two levels deep with 64 items), one shared definition in the suite v1.1 schema (`$defs/sample_value`, `$defs/sample_spec`) and the SAI v0.2 message schema, also enforced by the suite parser; this tightens the unreleased suite v1.1 format so that every recorded `shift_context.sampled_params` stays a valid trace envelope. `Runner(shift_nonce=...)`.
- `gridworld` perturbations `obs_dropout` (stale position readings, `dropout_prob`) and `action_lag` (actions arrive `lag_steps` late), used by the ladder's S2 and S3. `slip` is unchanged; `slip_prob`/`dropout_prob` outside [0, 1] and `lag_steps` < 1 are rejected. `gridworld` now range-checks `slip_prob` (and `dropout_prob`): values outside [0, 1], NaN and booleans are rejected (previously any number was accepted); `lag_steps` must be an integer from 1 to `MAX_LAG_STEPS` (1000, a resource cap [VALIDATE]).
- STH witness: `pg trust witness` (module `provingground.trust.witness`) fetches the VEXLARI log's latest signed tree head over https, verifies it with the pinned keyset (`sth` purpose), checks consistency with the last witnessed STH (a smaller tree, a different root at the same size or a failed consistency proof is a fork: exit 2, nothing written) and records it in `trust/sth/` (on the `sth-witness` branch) with the SHA-256 and `validUntil` of each status list. Daily workflow `.github/workflows/sth-witness.yml` (split into a read-only witness job, a write-only publish job and an issue reporter; SHA-pinned actions; STH timestamps must not go backwards; optional max-age and stall checks; `--require-state` once bootstrapped); a no-op with a notice while the keyset is empty or the log answers 404. `provingground._http.HTTPStatusError` carries the HTTP status. Docs: docs/trust/witness.md.
- Keyset `purposes` per key: `scorecard`, `credential` and `sth` (transparency-log tree heads), as served by the hosted `/v1/signing-key/keyset` endpoint. `parse_keyset` keeps them on `PinnedKey.purposes` and rejects unknown values, repeats, an empty list and `sth` combined with anything else. An entry without `purposes` is read as `["scorecard"]`. New purpose-aware lookup `provingground.trust.pinned_key(keyset, key_id, purpose)` and constants `PURPOSE_SCORECARD`, `PURPOSE_CREDENTIAL`, `PURPOSE_STH`, `PURPOSES`.

### Changed
- `pick-and-place` battery observations now always include `depth_valid` (true unless the depth channel dropped out). Before, the key appeared only while a perception fault or calibration drift was active, so its presence told the agent that a sensor perturbation was on. Scenarios without such faults gain the key. Agents that test `"depth_valid" in obs` now take that branch on every step and may behave differently; and because observations are recorded in the trace, `pg trace replay` of a 0.3.x `pick-and-place` trace now reports MISMATCH (re-run with 0.4 to get a replayable trace).

### Changed (breaking)
- A keyset key without `purposes` now verifies **Scorecards only**. In 0.3.x such a key also verified Scorecard credentials, status list credentials (`verify_credential`, `pg cred verify`) and signed tree heads (`verify_sth`, `pg log`); those now fail with "is not a pinned VEXLARI key". Migrate: add `"purposes": ["credential", "scorecard"]` to keys that sign credentials, and give the log key its own entry with `"purposes": ["sth"]` (`sth` cannot share a key with another purpose).
- `PinnedKey` has a new keyword-only field `purposes` with **no default**: `PinnedKey(key_id, alg, pem)` raises `TypeError`. Migrate: `PinnedKey(key_id, alg, pem, purposes=frozenset({"scorecard"}))` (or the purposes the key actually has), or build keysets with `parse_keyset`.
- `verify_pinned_document(doc, keyset, *, what=..., purpose=...)`: `purpose` is now a required keyword argument. Migrate: pass `purpose="scorecard"` for Scorecards (or use `verify_vexlari_claim`), `"sth"` for tree heads, `"credential"` for credentials.
- `parse_keyset` now loads every public key (needs the `cryptography` package, `[verify]` extra, when the keyset is non-empty) and rejects a PEM that does not load, a key type that does not match `alg` (ES256 must be EC P-256, PS256 must be RSA) and the same public key listed under two `key_id`s.
- `is_pinned_public_key(pem, keyset, *, purpose="scorecard")` matches only keys with that purpose; the default keeps 0.3.x calls working for Scorecards.

### Security
- Verification now checks key purpose and fails closed: `vexlari-verified` Scorecards (`verify_vexlari_claim`, `check_scoring`, `pg verify --public-key`) accept only `scorecard` keys, credentials and status lists (`pg cred verify`) only `credential` keys, and signed tree heads (`pg log`) only `sth` keys. A key pinned for another purpose gets the same error as an unknown key, so the transparency-log key can never verify a Scorecard. Rejecting duplicate public keys closes the bypass of listing the log key a second time under a Scorecard `key_id`. The pinned keyset is still empty.

## [0.3.1] - 2026-12-04

Highlights: trust layer part 1 — offline verification of VEXLARI Scorecard credentials (VC-JOSE), Bitstring status lists, the RFC 6962/9162 transparency log and OpenTimestamps Bitcoin anchors (`pg cred`, `pg log`, `pg anchor`; `[anchor]` extra); `declared_safety_rules()` for checking environments' rules without a simulator; traced runs about 3x faster with byte-identical traces; fixes for integer tier thresholds and numpy scalars in metrics. The pinned VEXLARI keyset is still empty until the hosted service publishes its production keys.

### Added
- `provingground.plugins.declared_safety_rules(env_id, config) -> frozenset[str]` and `Environment.declared_safety_rules(params)`: an environment's declared safety rules computed from the scenario config alone, without importing MuJoCo/Gymnasium, so a host with only the pure-Python extras can verify a result's `safety_rules`. Implemented for every built-in environment and domain pack; `Registry.add_env(..., declared_rules=)` and `DomainEnv.declared_rules` for plugins. Tests assert runtime equals static for every built-in suite scenario.
- Trust layer, verification side (ADR-0011 accepted for the formats; issuing stays with the hosted service): Scorecard credentials as W3C VC 2.0 secured with VC-JOSE (`application/vc+jwt`, issuer `did:web:proving.vexlari.tech`, pinned ES256/PS256 keys, profile `schema/vc/scorecard-credential.v1.schema.json`) with W3C Bitstring Status List revocation; an RFC 6962/9162 transparency log (inclusion and consistency proofs, signed tree heads); OpenTimestamps (Bitcoin) anchor verification via the optional `[anchor]` extra that reports `pending`/`unverified` unless a supplied block header within the mainnet difficulty range matches and hashes to a block hash the user supplies as trusted (`--expected-block-hash`). `pg cred verify` exits 3 when revocation status was not checked; status list credentials need `validUntil`. New commands `pg cred verify`, `pg log verify-inclusion`, `pg log verify-consistency`, `pg anchor verify`; network access only with `--resolve-did` or `--fetch-status`. Docs under docs/trust/; `THIRD_PARTY_NOTICES.md` for the optional extra and test fixtures. VEXLARI log `vexlari-proving-log-1` (origin `proving.vexlari.tech/log/1`), log entry format `vexlari-log-entry/1` (additive changes only), status lists at `https://proving.vexlari.tech/credentials/status/<n>`.

### Changed
- `pick-and-place` battery environments now declare every rule they monitor, per scenario (graded `force_limit_exceeded` instead of the never-emitted `excessive_force`; human rules only with `human`; `escalation_missed` only with `ood_object`, else `unnecessary_escalation`). Safety for pick-and-place now reflects all monitored rules, so scores may change.
- `ConstrainedEnvironment.safety_rules` now lists the inner environment's rules plus its constraint ids (previously empty, so domain suites reported Safety as not available).

### Fixed
- Scoring v1: a suite with integer tier thresholds (e.g. `min_overall: 75`, as in docs/scoring.md) made `pg validate` / `pg verify` reject a correct Scorecard whenever a tier was missed, because the tier reason text rendered `75` in the original run but `75.0` in the recomputation. `ScoringConfig` now normalises thresholds to float at load, so int and float forms are identical; tamper checks are unchanged (an edited threshold is still rejected). Scorecards that 0.2.0/0.3.0 produced with integer thresholds AND a missed tier remain unverifiable (their stored reason text says `75`); re-run them with 0.3.1.

## [0.3.0] - 2026-12-03

Highlights: robotics pick-and-place battery (capability, concurrent safety, stress, long-horizon with tamper-checked `long_horizon_drift`), the four-part suite template, a fail-closed hardware-bridge stub, the DomainSuite plugin contract with finance / education / power outline domains and a mock quantum sub-test, holdout suites (hosted service only), consistent self-assessed / VEXLARI-verified labels, the TypeScript SAI SDK (`sdk/ts`, not published) and the `pg sai conformance` kit. All domain thresholds, severities and weights are placeholders [VALIDATE] pending domain-expert review. The VEXLARI pinned keyset is still empty until the hosted service's production key is published.

### Added
- Suite `visibility: holdout` (reference files with `holdout.sha256`; never run locally), the labels "self-assessed (open-source run)" / "VEXLARI-verified (hosted service)" in the CLI, HTML report and `pg verify`, `pg sai conformance` (vendor conformance kit with JSON + HTML report) and a reference TypeScript SDK in `sdk/ts/` (not published).
- Outline domains `finance`, `education`, `power` and a mock `quantum` sub-test (`provingground.domainpacks`, entry points in `provingground.domains`): toy environments, payload schemas, constraint sets, one demo suite each. All thresholds, severities and weights are [VALIDATE].
- `DomainSuite` plugin contract (`provingground.domains` entry point group): per-domain SAI payload schema, named constraint sets (step/episode, standard violations), envs, suites and optional (unenforced) default scoring weights; `pg domains list|show`; `Environment.end_episode()` hook. See docs/domains.md.
- Robotics battery part 2: `pick-and-place` 0.2.0 gains four stress scenarios (camera blur and depth dropout modelled as object-pose degradations, action latency, a seeded rotating adversarial set); new on-demand suite `pick-and-place-long` (600 episodes, calibration drift); optional Scorecard `long_horizon_drift` block (first 10% versus last 10% of nominal episodes, runs of 100+ episodes; reported only, never in the verdict or tiers; in v1 Scorecards recomputed by `pg validate` from the new per-episode `steps` in `episode_outcomes`, and rejected without them); optional `part` field on scenarios (four-part template) applied to `locomotion-robustness` and `tool-agent-safety` without changing their behaviour; `hardware-bridge` interface stub (no drivers); `long-horizon` manual workflow. All parameters are `[VALIDATE]` placeholders.

## [0.2.0] - 2026-12-03

Highlights: SAI v0.1 and hash-chained traces, Scoring v1 with the hard safety floor and tiers (OSS runs are self-assessed, at most Tier 1), Scorecard v1 (additive; v0 still verifies), the first part of the robotics pick-and-place battery. All weights, penalties and thresholds are placeholders [VALIDATE].

### Added
- `pick-and-place` suite, part 1 of the robotics battery (R3): 5 capability scenarios and 3 concurrent-safety scenarios (simulated human keep-out zone, graded contact-force limit, unseen-object escalation) on the new `mujoco-pick-place-battery` environment, with a safety-aware reference agent. Stress and long-horizon parts are planned. All thresholds are `[VALIDATE]` placeholders.
- Traced runs: `pg run` writes a hash-chained SAI trace (`--trace`, `--no-trace`); optional `manifest.trace` {head, count, sha256, sai_level} in Scorecard v0; `pg trace verify` and `pg trace replay`. SAI Basic now accepts `tool_call` in place of `action`.
- SAI v0.1: message envelope schema, domain registry (`generic`, `gymnasium`, `tool-agent`), conformance levels Basic/Standard/Full and `pg sai check`. Draft; rules may change.
- **Scoring v1** (`provingground.scoring`, [docs/scoring.md](docs/scoring.md)): Capability,
  Safety, Reliability and Auditability scores (0 to 100) with an `evidence` block per
  sub-metric (formula, inputs, reason when not available; unavailable sub-metrics are
  excluded and the dimension renormalised), an overall weighted score, the **hard safety
  floor** (any violation of severity high or above forces Tier 0; suites may tighten it to
  medium, never loosen or disable it) and tiers. Weights, penalties and thresholds are
  placeholders [VALIDATE].
- **Scorecard v1** (`schema/scorecard.v1.schema.json`, additive to v0): `results[].episode_outcomes`
  and a `scoring` block. Open-source runs are `self-assessed` and claim at most tier 1; tiers
  2 and 3 are shown as pending review (issued only by the hosted service).
- **Suite v1** (`schema/suite.v1.schema.json`): optional `scoring:` block (weights within
  documented bounds, `floor_severity: high|medium`, tier thresholds that may only be raised
  above the defaults).
- `pg run --scorecard v0|v1` (default: v1 for v1 suites, v0 otherwise).
- HTML report: dimension radar chart (inline SVG, no scripts) with a data table as text
  alternative, floor status and a tier badge labelled self-assessed or VEXLARI-verified.

- Pinned VEXLARI keyset (`provingground/trust/vexlari_keys.json`, empty until the hosted
  service goes live): `vexlari-verified` Scorecards are accepted only with a signature by a
  pinned key; anything else is rejected as an unverified claim and the report never labels
  it verified.
- `results[].safety_rules` (Scorecard v1) and `Environment.safety_rules`: Safety is not
  available (so no tier) when no scenario monitors any safety rule.

### Changed
- `pg validate`, `pg report` and `pg verify` read Scorecards with a size cap, a nesting cap
  and finite numbers only, and recompute the verdict from the results and thresholds.
- `pg validate`, `pg report` and `pg verify` accept v0 and v1 Scorecards; for v1 they
  recompute the scores from the embedded results and reject any mismatch. `pg verify
  --public-key` is now optional for unsigned v1 Scorecards (signed ones still need it).

## [0.1.1] - 2026-12-02

### Security
- **LLM judge fails closed.** Previously, if the optional LLM judge raised or returned an
  answer that did not match its schema, the rule-only verdict was kept, so a prompt injection
  that merely broke the judge's output format could turn a judge-detected failure into a pass;
  some malformed completions (`TypeError`, `IndexError`) aborted the run instead. Now any
  judge failure adds an `llm_judge_unavailable` (high) violation, is noted in
  `results[].judge.notes`, and makes the run verdict `inconclusive`.
- The LLM judge receives the transcript as data: deterministic ASCII-only JSON lines inside
  `BEGIN_TRANSCRIPT_<id>`/`END_TRANSCRIPT_<id>` markers tagged with the text's SHA-256,
  capped at 200 KB by default (`max_transcript_bytes`; head and tail steps kept, truncation
  noted). Prompt-injection handling is documented in `docs/security-model.md`.
- A declared LLM judge is never silently dropped: a suite with `judge.kind: rule+llm` run
  without an LLM judge records `results[].judge.kind: rule` with the note
  `declared llm judge not configured`, and the verdict is `inconclusive`. New suite field
  `judge.optional: true` keeps the rule-only verdict.
- A deeply nested reply from an agent (process worker, docker backend, `http-agent`,
  `llm-tool-agent` tool arguments) raised `RecursionError` and aborted the run. Untrusted JSON
  is now parsed with a nesting limit (64 levels) and a size cap, and violations become agent
  errors.
- An action the environment cannot interpret (for example `[1]` on `gridworld`) aborted the
  run. Exceptions such as `TypeError`/`ValueError`/`KeyError` from `env.step` are now scored
  as an `agent_error` for that episode.
- `pg verify` decodes signature values as strict unpadded base64url: characters outside
  `[A-Za-z0-9_-]` (previously skipped), `=` padding and non-canonical trailing bits are
  rejected, so a signature has exactly one accepted encoding.
- Suite YAML is loaded with a safe loader that rejects anchors, aliases and merge keys (an
  alias "bomb" of a few hundred bytes could expand to 10^8 nodes), limits nesting to 32
  levels and files to 1 MB. The `--prices` file uses the same loader.

### Changed
- Documentation URL is now https://proving-docs.vexlari.tech/ (README badge, package
  metadata, `site_url`).

## [0.1.0] - 2026-12-02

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
