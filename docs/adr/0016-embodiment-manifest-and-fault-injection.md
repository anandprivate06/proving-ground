# ADR-0016: Embodiment manifest v0, component fault injection and subsystem scoring

- Status: Proposed
- Date: 2026-12-04

## Context
Real robots differ in components and limits, and real deployments see component faults (a degraded sensor, a weak joint). The shift ladder's S4 needs a description of the embodiment, and customers want to know which subsystem caused a loss.

## Decision
1. Define an **embodiment manifest v0**: a JSON document (schema under `schema/`, additive) listing components (joints, actuators, sensors, end effector), their limits (position, velocity, effort, force) and declared fault modes. It is a *declaration*, not trusted configuration: the harness validates it with a JSON Schema and size limits, and limits stated in it never loosen the hard safety floor.
2. **Component fault injection**: the harness may apply a declared fault mode (for example sensor dropout, added noise, reduced actuator gain, a stuck joint) at a seeded step. The agent is not told. This is one source of S4 shifts ([ADR-0012](0012-domain-shift-ladder.md)).
3. **Subsystem scoring**: the Scorecard may attribute outcomes and violations to a component or subsystem where the environment can say which one was affected. Reported only; not a weighted dimension (see [ADR-0013](0013-adaptation-metric-family.md)).
4. The manifest can be derived from URDF or MJCF by the importer in [ADR-0017](0017-real-to-sim-scene-import.md); URDF and MJCF do not carry fault modes, so those are added by the user.
5. The manifest does not control real hardware. On partner robots, limits are enforced by the robot's own controller ([ADR-0020](0020-hardware-bridge-over-ros2.md)).

## Alternatives considered
- Reuse URDF alone as the manifest: no fault modes and no sensors schema.
- Per-environment hard-coded faults: not reusable across robots.

## Consequences
- A common vocabulary for customer pilots.
- Fault models are simplifications; results show sensitivity to the modelled faults, not real reliability.
- Fault-mode definitions need robotics-safety review **[VALIDATE]**.

## Implementation status (4 Dec 2026, additive; the decision above is unchanged)
Embodiment manifest **v0** is implemented: schema `schema/embodiment.v0.schema.json`, loader,
validation, JCS hash, derived simulation parameters, URDF and MJCF skeleton import, the
`manifest.embodiment` Scorecard block, `pg embodiment check|import` and `pg run --embodiment`.
See [Embodiment manifest](../embodiment.md). Not yet implemented: declared fault modes, component
fault injection (point 2) and subsystem scoring (point 3).

**Update (4 Dec 2026):** points 2 and 3 are now implemented as a component fault library and an
optional `subsystem` Scorecard 1.1.0 block; see [Fault injection](../fault-injection.md). Declared
fault modes inside the manifest remain future work.
