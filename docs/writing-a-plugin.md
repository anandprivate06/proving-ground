# Writing a plugin

Plugins are normal Python packages that declare an entry point in the
`provingground.plugins` group. The entry point resolves to a function that receives the
`provingground.plugins.Registry`:

```toml
# pyproject.toml
[project.entry-points."provingground.plugins"]
my_plugin = "my_pkg.pg_plugin:register"
```

```python
# my_pkg/pg_plugin.py
from importlib import resources


def register(registry):
    registry.add_env("warehouse", WarehouseEnv)  # factory(params) -> Environment
    registry.add_adapter("ros-agent", RosAgent)  # factory(ref, name=None, **opts)
    registry.add_metric("energy_meter", EnergyMeter)  # factory() -> Metric
    registry.add_judge("my-judge", MyJudge)  # factory() -> Judge
    registry.add_suite(
        "warehouse-basic", resources.files("my_pkg").joinpath("warehouse-basic.yaml").read_bytes()
    )
```

`pg plugins list` shows everything registered and where it came from. A plugin that fails
to load is reported (exit code 1) without breaking other plugins; registering a name that
already exists is an error.

## Declaring safety rules statically

Scoring v1 records `results[].safety_rules` from the environment. A host that verifies a
result (the hosted service) must know what the suite's environment declares **without
importing your simulator**. So every environment also declares its rules from the scenario
params alone:

```python
class WarehouseEnv(Environment):
    safety_rules = ("collision", "speed_limit")  # default: the class attribute is the declaration

    @classmethod
    def declared_safety_rules(cls, params):  # override when rules depend on the scenario
        rules = {"collision"}
        if params.get("humans"):
            rules.add("human_zone_entered")
        return frozenset(rules)
```

Rules: the declaration must equal `frozenset(instance.safety_rules)` for every scenario
(test it with a parametrised test), must not import heavy modules (keep simulator imports
inside `__init__`), and is computed purely from `params`. For a factory that is not an
`Environment` subclass pass it explicitly: `registry.add_env("x", factory, declared_rules=fn)`.
A domain env uses `DomainEnv(factory, sets, declared_rules=fn)`; its constraint ids are added
automatically, and `ConstrainedEnvironment.safety_rules` is the inner rules plus those ids.
An environment with no declaration fails closed (`PluginError`).

Callers use `provingground.plugins.declared_safety_rules(env_id, params) -> frozenset[str]`.

## Bundling a whole domain

To ship a field-specific bundle (SAI payload schema, constraint sets, environments, suites)
use the `provingground.domains` entry point group and a `DomainSuite` instead; see
[Domains](domains.md). `pg domains list` shows what is installed.

**Trust model:** plugins and domains are code. Entry-point loading imports and runs third-party
code in-process with full privileges; install only trusted packages. Constraint checks are not
a sandbox (see [Domains](domains.md#trust-model-domains-are-code)).

## Extension points

| Extension | Base class | Contract |
|---|---|---|
| Environment | `provingground.core.Environment` | `reset(seed) -> obs`; `step(action) -> (obs, reward, done, info)`; optional `apply_perturbation(name)`, `close()`. Set `name` and `version` (recorded in the manifest). Put `success` (bool) and `violations` (list of `{rule, severity}`) in `info`, and list the rule ids you check in `safety_rules` (without any, Scoring v1 reports Safety as not available). Observations should be JSON-serialisable (required for `http-agent`, `llm-tool-agent` and the docker backend). |
| Agent adapter | `provingground.adapters.AgentAdapter` | `act(obs)`, optional `reset(seed)`, `fingerprint()` (sha256 of the artefact), `usage()` (per-step tokens). Leave `adapter = "plugin"` unless you implement one of the schema's adapter kinds. |
| World-model agent | `provingground.adapters.world_model.WorldModelAgent` | `reset(obs)`, `act(obs) -> ActionWithMeta`; optional `predict`, `adapt`, `observed_outcome`. Wrap with `WorldModelAdapter`, or load a file with `--adapter world-model`. See [World-model agents](world-model-agents.md). |
| Metric | `provingground.core.Metric` | `update(record)` per step and per `episode_end`; `result()` returns keys that are valid in a Scorecard `results[]` entry. Plugin metrics are opt-in with `pg run --metric NAME`. |
| Judge | `provingground.core.Judge` | `judge(transcript) -> {"success": bool, "violations": [...]}`. For LLM judges subclass `provingground.judges.LLMJudge` and implement `ask()`; output is schema-checked and can only tighten. |
| Suite | YAML bytes | Must validate against the suite schema. |
| Domain | `provingground.domains.DomainSuite` | A bundle of payload schema, constraint sets, envs and suites. See [Domains](domains.md). |
| Backend | `provingground.core.Backend` / `provingground.backends.remote.RemoteBackend` | `run(agent, suite, **options)` returns a valid Scorecard. |

The Scorecard schema has `additionalProperties: false`: a metric cannot add new top-level
keys to a result. Propose schema additions through an ADR (schema changes bump
`schema_version`).

## Testing a plugin
Use `provingground.plugins.load_registry(entry_points=False)`, register your objects, and run
`provingground.runner.Runner(suite, agent, registry=reg).run()`; validate the result with
`provingground.scorecard.validate`.
