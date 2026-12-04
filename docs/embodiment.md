# Embodiment manifest v0

An **embodiment manifest** is a JSON document that declares a robot's components: sensors,
compute, actuators, interfaces (buses) and power, with typed specs and the links between them.
It is the first piece of [ADR-0016](adr/0016-embodiment-manifest-and-fault-injection.md) and
the input for the shift ladder's S4 level ([ADR-0012](adr/0012-domain-shift-ladder.md)).

!!! warning "Evidence, not certification"
    A manifest is a **declaration**, not trusted configuration. It never loosens an
    environment's hard safety floor ([ADR-0006](adr/0006-hard-safety-floor.md)): declared limits
    can only tighten. A Scorecard that records a manifest is evidence about a *simulated*
    embodiment, not hardware certification. The manifest does not control real hardware.

Schema: [`schema/embodiment.v0.schema.json`](reference/embodiment.md) (JSON Schema 2020-12,
`embodiment_schema_version` `0.1.0`). Reference example, generic and original:
[`examples/embodiment/humanoid_joint_control.v0.json`](https://github.com/anandprivate06/proving-ground/blob/main/examples/embodiment/humanoid_joint_control.v0.json).
Every number in it is an illustrative placeholder marked **[VALIDATE]**.

## Format

Top level: `name`, `version`, `source` (`manual`, `urdf` or `mjcf`), optional `notes`, optional
`validate` flags (topic to boolean: "declared but not yet checked by a qualified person"),
`components` and `connections`.

| Kind | Sub-kinds |
|---|---|
| `sensor` | `encoder`, `imu`, `force_torque`, `camera`, `depth`, `lidar`, `other` |
| `compute` | optional: `cpu`, `gpu`, `mcu`, `soc`, `other` |
| `actuator` | `motor`, `driver` |
| `interface` | `can`, `ethercat`, `ethernet`, `usb`, `serial`, `other` |
| `power` | `battery`, `regulator`, `other` |

Every component has a stable `id` (lower-case, unique, never reused for a different part).
Actuators and encoders may name their `joint`; `binding` links a component to a simulator
object (see below).

**Specs are optional and typed. Units are part of the key name or of a quantity object and are
enforced** by the schema: `range` and `resolution` and `noise` carry a `unit` from a fixed
list; the rest are plain numbers whose unit is in the name (`latency_ms`, `rate_hz`,
`torque_limit_nm`, `force_limit_n`, `velocity_limit_rad_s`, `velocity_limit_m_s`,
`current_limit_a`, `thermal_limit_c`, `voltage_v`, `voltage_min_v`, `voltage_max_v`,
`capacity_ah`, `power_limit_w`, `bitrate_bps`). Noise is `{model, params, unit}`; a `gaussian`
model needs `params.std`.

**Connections** are directed: `data` (optionally `via` an interface component, the bus) and
`power` (optionally with `voltage_v`).

**Extensible and additive.** Keys starting with `x-` are accepted anywhere an object is
(manifest, component, specs, connection) and ignored by the harness. New optional fields can be
added in a minor version without breaking older manifests.

### Rules the schema cannot express

`pg embodiment check` and `provingground.embodiment.validate_manifest` also reject: duplicate
component ids; a connection whose `from`, `to` or `via` is not a component id; a `via` that is
not an `interface`; a link from a component to itself; a `range` with `min` above `max`; a
`voltage_min_v` above `voltage_max_v`; NaN or Infinity; nesting deeper than 16 levels; files
over 256 KiB (an engineering limit **[VALIDATE]**). All problems are listed in one error.

## Hash

`embodiment_hash` is the SHA-256 of the RFC 8785 (JCS) canonical form, with `components`
sorted by `id` and `connections` sorted by (kind, from, to, via). It does not change when keys
or list items are reordered, nor when `1` is written `1.0`.

```console
$ pg embodiment check examples/embodiment/humanoid_joint_control.v0.json
examples/embodiment/humanoid_joint_control.v0.json: valid embodiment manifest ... sha256=...
```

## Using a manifest in a run

```console
pg run locomotion-robustness --agent examples/ant_gait_agent.py --embodiment my_robot.json
```

or `Runner(..., embodiment=...)`, or an `embodiment` mapping in a scenario's `params`. The
runner hands the manifest to each environment as the `embodiment` param and records, in the
Scorecard (additive):

```json
"manifest": { "embodiment": { "name": "...", "version": "...", "sha256": "...",
  "document": { }, "applied_to": [ { "environment": "...", "effects": [ "..." ] } ] } }
```

The block is part of the manifest and so is covered by the cloud signature like the rest of the
Scorecard.

**Scorecard version.** `manifest.embodiment` exists only in the Scorecard **1.1.0** schema
(`schema/scorecard.v1.1.schema.json`, a copy of v1 plus this block). Published schemas are never
edited: runs with an embodiment emit 1.1.0 (Scoring v1 is included, as in 1.0.0), runs without one
keep emitting 0.1.0 or 1.0.0 byte-for-byte as before, and `pg validate` accepts 0.1.0, 1.0.0 and
1.1.0. Asking for `scorecard_version="v0"` together with an embodiment is an error. `pg validate` re-checks the embedded document against the
schema and recomputes its hash. Scorecards without the block (every earlier Scorecard) are
unchanged and still verify. `applied_to` says which environments consumed the manifest and what
they applied; an empty `effects` list means the environment accepts a manifest but nothing in it
mapped to the simulation. The docker backend does not support `--embodiment` yet.

### What `mujoco-locomotion` does with it

- **Actuator limits.** An actuator component with `torque_limit_nm` and a `binding`
  (`mujoco_actuator`: the MuJoCo actuator name, or `mujoco_joint`: the joint, for models with
  unnamed actuators such as Ant) tightens that actuator's force range to `torque / |gear|` and
  its action bounds. A command past the bound is clipped and reported as `unsafe_torque`. A limit
  never loosens a range the model already has. If the actuator gain is not 1 the control bound
  is `torque / (|gear| x gain)`; a non-positive gain skips the actuator. Actuators that are not plain gear-driven joint
  motors are skipped and the skip is listed in `effects`.
- **Sensor noise.** The largest declared Gaussian `std` becomes the default `obs_noise_std` for
  the `obs_noise` perturbation unless the scenario sets it; it is listed in `applied_to` only
  when that perturbation actually ran. This is coarse (sensors have
  different units and observations are not mapped to sensors) **[VALIDATE]**.

A runner-level manifest given to an environment that ignores it is still recorded, with an
empty `effects` list; a scenario-level `embodiment` param on an environment that does not
support it is an error. The `manifest.embodiment` block is optional in a 1.1.0 Scorecard (a
1.1.0 card without one is valid); when present, its `name` and `version` must equal the
document's and its `sha256` must match. Fault modes and per-component fault injection from
ADR-0016 are not part of v0 of the manifest *(superseded in part: component fault injection and subsystem scoring now exist, see [Fault injection](fault-injection.md); declared fault modes inside the manifest are still not part of v0)*.

## Import from URDF and MJCF

```console
pg embodiment import --from urdf robot.urdf --out skeleton.json
pg embodiment import --from mjcf robot.xml  --out skeleton.json
```

The importer produces a **skeleton** with `source` `urdf` or `mjcf`, `version` `0.0.0` and
every value flagged `[VALIDATE]`. Review and complete it, then run `pg embodiment check`.

| Source | Mapped |
|---|---|
| URDF | each `revolute`, `continuous` and `prismatic` joint becomes an actuator (`effort` to `torque_limit_nm` or `force_limit_n`, `velocity` to `velocity_limit_rad_s` or `velocity_limit_m_s`) and an encoder (`lower`/`upper` to `range`; none for `continuous`) |
| MJCF | each actuator element becomes an actuator with its joint and binding (a symmetric `forcerange` on a hinge or slide joint, times a scalar `gear`, becomes `torque_limit_nm` or `force_limit_n`; unknown joint types and non-scalar gears are not mapped); `jointpos`, `jointvel`, `accelerometer`, `gyro`, `force`, `torque` and `touch` sensors map to encoder, IMU and force/torque sensors, with `noise` as a Gaussian `std` |

Anything unmappable (floating joints, transmissions, `mimic`, tendons, `<default>` classes,
unsupported sensors, `gear`, and so on) is written to `notes`, never guessed. Component ids are
derived from names (`act_<joint>`, `enc_<joint>`, `act_<name>`, `sen_<name>`); a changed name is
noted and a collision is an error. Buses, power, compute and fault modes are not in URDF or MJCF,
so the user adds them.

**Hardened parsing.** Input over 2 MiB, non-UTF-8 input, more than 50,000 elements, and any
markup declaration other than a comment or CDATA section (`<!DOCTYPE`, `<!ENTITY`, and so on)
are rejected **before** parsing, and parsing itself uses `defusedxml` (DTDs forbidden) as a second
layer. That blocks external entities (XXE) and entity expansion ("billion laughs"). The limits are
engineering limits **[VALIDATE]**.

**Schematic or netlist import is [TBD].** `pg embodiment import --from schematic` and
`import_schematic` exist as documented stubs that fail with a clear message; the input format
and the supported EDA exports are not decided.

## Python API

`provingground.embodiment`: `load_embodiment`, `parse_embodiment`, `validate_manifest`,
`embodiment_hash`, `canonical_form`, `Embodiment` (`document`, `sha256`, `sim_params()`),
`derive_sim_params` (typed `SimParams`: `ActuatorLimit`, `SensorNoise`, `SafetyLimits`),
`apply_to_mujoco`, `import_urdf`, `import_mjcf`, `import_schematic`.
