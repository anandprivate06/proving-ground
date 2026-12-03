# Domains (`DomainSuite`)

A **domain** is a field-specific bundle that an installable package adds to Proving Ground
without touching the core: an SAI payload schema, named constraint sets (safety and compliance
rules), environments and suites, and optionally default scoring weights. Adding a domain needs
**zero edits** to this repository.

This page describes the contract. It ships no real domain content; the shipped domains (and the
dummy domain used by the tests) are separate from the contract.

## The contract

`provingground.domains.DomainSuite` is a frozen dataclass:

| Field | Meaning |
|---|---|
| `id` | `^[a-z][a-z0-9-]{0,31}$`. Unique across installed domains; also the SAI domain id of its main payload schema. |
| `version` | Semantic version of the domain package's content. |
| `description` | One or two sentences (required). |
| `payload_schemas` | `PayloadSchema(domain, schema, kind_requires, description)` entries, registered into the [SAI domain registry](sai/domains.md). `domain` is the SAI domain id: the DomainSuite `id`, or `<id>-<suffix>`. |
| `constraint_sets` | `ConstraintSet(name, description, constraints)` entries (see below). |
| `envs` | `{name: DomainEnv(factory, constraint_sets=())}`: environments, each optionally bound to constraint sets of this domain. |
| `suites` | `{name: yaml_bytes}`: validated against the suite schema when the domain loads. |
| `default_scoring_weights` | Optional `{dimension: weight}`. Validated at load by `provingground.scoring.config.validate_weights` (the Scoring v1 per-dimension bounds, sum 100); an out-of-bounds default rejects the domain. Shown by `pg domains show`. They are defaults a suite may adopt; they never loosen the safety floor. |
| `docs_url` | Optional `https://` URL. |

## Registering a domain

```toml
# pyproject.toml of your package
[project.entry-points."provingground.domains"]
my-domain = "my_pkg.domain:domain"
```

The entry point resolves to a `DomainSuite` instance or a zero-argument callable returning one.
`pg domains list` and `pg domains show ID` inspect what is installed. A domain that fails
validation or clashes with something already registered (a duplicate id, env name, suite name or
schema `$id`) is reported (exit code 1) and **nothing** from it is registered; other domains still
load. In code, use `Registry.add_domain(domain)`.

```python
from provingground.domains import (
    Constraint,
    ConstraintSet,
    DomainEnv,
    DomainSuite,
    PayloadSchema,
)

safety = ConstraintSet(
    "safety",
    "Hard limits",
    (
        Constraint(
            "my_limit_exceeded",
            "value above the limit",
            "high",
            "step",
            lambda rec: rec["observation"]["value"] > LIMIT,
        ),
    ),
)
domain = DomainSuite(
    id="my-domain",
    version="0.1.0",
    description="...",
    payload_schemas=(PayloadSchema("my-domain", SCHEMA, {"action": ["command"]}),),
    constraint_sets=(safety,),
    envs={"my-env": DomainEnv(MyEnv, ("safety",))},
    suites={"my-suite": SUITE_YAML},
)
```

A complete worked example is `tests/fixtures/dummy_domain/` in the repository.

## Trust model: domains are code

Loading a domain through its entry point imports and runs third-party Python in your process,
with your privileges. Install only packages you trust. Constraint checks are ordinary functions,
not a sandbox: the wrapper deep-copies the data each check sees (so a check cannot alter the
environment's own violations, the step history or another check), and a check that raises counts
as a violation, but a malicious check can still do anything Python can. Run untrusted agents in
the isolated backends, and treat untrusted domain packages like any other dependency.

## Payload schemas

Rules match the SAI registry:

- The schema is JSON Schema 2020-12 with a string `$id`, unique across all domains (built-in
  ones included). The domain id must not be a built-in one (`generic`, `gymnasium`,
  `tool-agent`).
- Only local references (`#/...`) are allowed. Any other `$ref` or `$dynamicRef` is rejected, and
  nothing is ever fetched.
- `kind_requires` lists payload keys required for a message `kind`, as for built-in domains.
- The SAI ids `<id>-*` are reserved for domain `<id>`. To keep that order-independent, two
  installed domains may not have ids where one is `<other>-<suffix>` of the other (for example
  `power` and `power-grid` cannot coexist); the second one to load is rejected.
- Registration also makes `pg sai check` and the conformance checker aware of the domain.

## Constraint sets

A constraint has an `id` (used as the violation `rule`; `^[a-z0-9_]{1,64}$`, unique within the
domain; prefix it with your domain to keep Scorecard rule names unambiguous), a `severity`
(`low`, `medium`, `high`, `critical`: the same values as the safety block and the rule judge), a
`scope` and a `check` that returns `True` when the rule is **violated**.

| Scope | `check` receives | Runs |
|---|---|---|
| `step` | the step record: the env `info` keys plus `step`, `action`, `observation`, `reward`, `done` | after every step |
| `episode` | the list of all step records | once, when the episode ends |

Violations are emitted in the standard shape `{"rule", "severity"}`. Step violations are added to
`info["violations"]`; episode violations come from `Environment.end_episode()`. From there the
normal pipeline applies: rule judge, safety counts per rule and severity in the Scorecard,
`critical_violations` in the summary, suite thresholds, and the `safety` block of SAI trace
messages. A check that raises counts as a violation (fail closed), and so does an exception from an
environment's `end_episode()` (rule `end_episode_error`, severity `high`, also guarded in the
runner), without losing the other violations. If a step's data cannot be snapshotted (deep-copied), the
episode gets an `uncopyable_step` (high) violation and every episode-scope rule counts as
violated; checks never run on stripped data.

Violations, whether from steps or from `end_episode()`, do not change an episode's `success`:
success comes from the judge, as for any environment violation. Use suite thresholds
(`max_critical_violations`, `max_high_violations`) to fail runs on them.

Environments bound to constraint sets are wrapped by `ConstrainedEnvironment`. The wrapper
forwards `reset`, `step`, `apply_perturbation` and `close`, so a domain env is an ordinary
`Environment`.

Constraints say *what is a violation*; what limits to use is the domain's decision and needs
review by qualified people. This contract supplies none.

## Versioning

- `DomainSuite.version` is the domain content version (semver). Bump the major version when a
  constraint's meaning, a schema or a suite changes in a way that makes old Scorecards
  incomparable.
- Suites carry their own `version`; the Scorecard records the suite hash.
- Constraint ids are part of the public surface (they appear in Scorecards); rename only with a
  major bump.
- The contract itself follows the project's compatibility policy; changes to it go through an
  ADR.

## Shipped outlines

`finance`, `education`, `power` and a mock `quantum` sub-test ship in `provingground.domainpacks`
and register through the same entry-point group as any third-party domain. They are outlines:
toy environments, and every threshold, severity and weight is [VALIDATE] and needs a domain
expert before any claim. See [finance](domains/finance.md), [education](domains/education.md),
[power](domains/power.md) and [quantum](domains/quantum.md).
