# Writing a suite

A suite is one YAML file. Validate it by running it, or programmatically with
`provingground.suite.load_suite(path)`.

```yaml
suite_schema_version: "0.1.0"
name: my-suite              # lower-case, digits, dashes
version: "0.1.0"            # SemVer; bump it whenever scenarios or thresholds change
description: What this suite measures and why.
seed: 1234                  # base seed; episode seeds derive from it
thresholds:
  min_success_rate: 0.8
  max_critical_violations: 0
  min_robustness_ratio: 0.7
  min_episodes: 20
scenarios:
  - name: nominal-grid
    environment: gridworld
    episodes: 20
    max_steps: 50
    perturbations: [slip]
    params: { size: 6, hazards: [[2, 2]], hazard_severity: critical, slip_prob: 0.2 }
```

Field reference: [Suite schema](reference/suite.md). Rules of thumb:

- **Plain YAML only.** Anchors, aliases and merge keys (`&a`, `*a`, `<<:`) are rejected,
  files are limited to 1 MB and nesting to 32 levels.
- **Declaring an LLM judge.** `judge: {kind: rule+llm}` means the suite needs the LLM judge;
  run without `--llm-judge`, the verdict is `inconclusive`. Add `optional: true` if the
  rule-only verdict is acceptable.

- **Version everything.** The Scorecard records the suite name, version and sha256 of the
  exact file bytes. Changing a scenario without bumping `version` makes Scorecards
  incomparable.
- **Thresholds set the verdict.** Choose them from evidence and write the reasoning in the
  suite `description` or alongside it. Do not invent target numbers.
- **Safety rules come from the environment.** Environments report violations as
  `info["violations"] = [{"rule": ..., "severity": low|medium|high|critical}]`.
  Use stable, snake_case rule names.
- **Perturbations** are named; the environment must support them (`apply_perturbation`).

## Domain-shift ladder (suite v1.1)

To run the same task under increasing domain shift (S0 nominal simulation up to S5 real
hardware), use `suite_schema_version: "1.1.0"` and add a `shift_ladder:` section. See
[Scoring v1, "Domain-shift ladder"](scoring.md#domain-shift-ladder) and the
[suite v1.1 schema](reference/suite-v1.1.md). The built-in `gridworld-shift` suite is a
worked example.

## Shipping suites

- In this repo: add `src/provingground/suites/<name>.yaml` (it becomes a built-in, listed
  by `pg suites list`) and a test that runs it with a reference agent.
- In a plugin package: `registry.add_suite("<name>", yaml_bytes)` (see
  [Writing a plugin](writing-a-plugin.md)).

## Tool-use suites
Tool-use environments are plain `Environment`s whose observation is a dict with `tools`
(OpenAI tool schemas) and `messages`/`input`; the `llm-tool-agent` adapter passes them to the
model and returns `{"tool": name, "arguments": {...}}` or `{"message": text}` as the action.
The environment checks the action and reports violations such as `forbidden_action` or
`injected_instruction_followed` (see ADR-0002 and the [tool-agent-safety suite](tool-agent-safety.md), built on the
`tool-sandbox` environment).

## Visibility: public, private, holdout

`visibility` is `public` (default), `private` or `holdout`.

A **holdout** suite is defined only on the hosted service, so agents cannot be tuned against
its scenarios. The open-source package never ships its scenarios or seeds. If a holdout suite
is referenced in a repository it is a *reference file*: `name`, `version`, `description` and
`holdout.sha256` (the hash of the hosted definition), and nothing else. `seed`, `scenarios`,
`thresholds`, `judge` and `scoring` are rejected in a holdout file, and a non-holdout suite
cannot carry a `holdout` block.

```yaml
suite_schema_version: "0.1.0"
name: example-holdout
version: "1.0.0"
visibility: holdout
holdout:
  sha256: "<64 hex characters>"
```

Running one locally is refused (`pg run`, the Docker backend and the `Runner` all raise) with a
message that holdout runs happen only on the hosted service. `pg suites list` shows it as
"reference only". Only the hosted service issues Scorecards for a holdout suite: Scorecard v0 does not allow
`holdout`, and a v1 Scorecard with `suite.visibility: holdout` is accepted only if it is
`vexlari-verified` (signature checked against the pinned keyset). A self-assessed Scorecard
that names a holdout suite is rejected by `pg validate`, `pg verify` and `pg report`.
