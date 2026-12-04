# Hardware bridge (stub)

Proving Ground scores agents in simulation and sandboxes. The `hardware-bridge` stub defines
the interface for later driving a **real robot** through the same runner, metrics, judges and
SAI traces. It contains **no hardware drivers and no code that moves a real robot**; the
registered `hardware-bridge` environment only raises an error that points here.

## Safety note **[VALIDATE]**
A run on real hardware requires, at least:

- a trained **human safety operator** within reach of a working **emergency stop** for the
  whole run;
- a risk assessment of the cell by qualified people;
- speed, force and workspace limits enforced by the robot's own controller, not by this harness.

Simulation results say nothing about whether a physical run is safe. The bridge's own checks
are placeholders related to, not derived from, collaborative-robot safety practice, and need
review by a qualified person before any use.

## Interface
`provingground.adapters.hardware_bridge`:

| Piece | Role |
|---|---|
| `HardwareBridge` (abstract) | what a robot-specific plugin implements: `read_sensors()`, `send_command(action)`, `emergency_stop()`, `estop_engaged()`, `operator_present()`, `close()` |
| `BridgeEnvironment(bridge, success_fn)` | an `Environment` over a bridge. `reset` refuses to start (`HardwareBridgeSafetyError`) if the e-stop is engaged or no operator is present. `step` checks both before every command; if either fails it calls `emergency_stop()`, sends nothing, ends the episode and reports a critical violation (`estop_engaged` or `operator_absent`). Success comes from `success_fn(observation)` on sensor data |
| `HardwareBridgeEnv` (`hardware-bridge`) | the registered stub: raises `HardwareBridgeNotImplementedError` (a `NotImplementedError`) with guidance |

Because `BridgeEnvironment` is an ordinary `Environment`, the runner writes the same SAI
messages (observation, action, judge, with `safety.violations` on the step where a violation
occurs) as for simulation, and traces verify and replay the same way.

## Writing a plugin (sketch)
```python
from provingground.adapters.hardware_bridge import BridgeEnvironment, HardwareBridge


class MyArm(HardwareBridge): ...  # implement the six methods for your robot's SDK


def make_env(params):
    return BridgeEnvironment(MyArm(params["host"]), success_fn=lambda obs: ...)


# in your plugin's register(registry): registry.add_env("my-arm", make_env)
```
See [Writing a plugin](writing-a-plugin.md). Keep the robot's own limits authoritative, log
the operator's identity outside the Scorecard, and do not publish Scorecards of physical runs
as verified: open-source runs are self-assessed
([ADR-0008](adr/0008-self-assessed-vs-verified.md)).

## Domain-shift level S5

A suite v1.1 `shift_ladder` may end with level S5 (real or partner hardware) naming a bridge
environment registered by your plugin (`environment: my-arm`). The runner runs S5 only when
the operator passes `pg run --shift-hardware` (local backend); otherwise the level is recorded
as skipped. S5 must be a `BridgeEnvironment` (possibly wrapped); a bridge at S0 to S4 is
refused. The agent is not told that it is on hardware, and `pg trace replay` refuses to
replay a run that drove hardware. See [Scoring v1, "Domain-shift ladder"](scoring.md#domain-shift-ladder). Every
safety requirement above still applies **[VALIDATE]**.

## Not done
Drivers, latency compensation, hardware-in-the-loop timing guarantees, operator-presence
hardware, and any validation. Roadmap R3 **[VALIDATE]**.
