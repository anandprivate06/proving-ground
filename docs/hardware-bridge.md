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

## ROS 2 transport (R4, ADR-0020)
*(Update: the sections above describe the interface and the original stub, which stay. The
`hardware-ros2` environment and a ROS 2 transport now exist; "no drivers" still holds, since
there are no robot-specific drivers, and the real transport is **[verify]** until tested with a
partner.)*

`provingground.adapters.ros2` implements the interface over ROS 2 (`rclpy`, imported lazily; a
clear `Ros2NotInstalledError` if ROS 2 is missing; the optional extra `ros2` names the feature,
the packages come from the ROS 2 distribution, for example Jazzy **[verify]**).

| Piece | Role |
|---|---|
| `BridgeConfig` | topic, service and QoS names, timeouts and second-layer command bounds from a JSON file ([schema](reference/bridge.md), example `examples/bridge/humanoid_ros2_bridge.v0.json`); no defaults for timeouts or numbers |
| `Ros2Transport` | what the bridge needs from ROS 2: publish the command, latest message per topic, the e-stop service, a clock, spin |
| `RclpyTransport` | the real transport (`std_msgs`, `sensor_msgs/JointState`, `std_srvs/Trigger`) |
| `FakeRos2Transport` | deterministic simulated robot for tests, CI and dry runs, with injection of e-stop, heartbeat loss, sensor loss, operator leaving, latency, command rejection and a failing stop service |
| `Ros2HardwareBridge` | a `HardwareBridge` over a transport: read sensors, send commands, e-stop, operator presence |
| `Ros2BridgeEnv` (`hardware-ros2`) | the **S5 environment**; needs the opt-in below |

### Safety behaviour
- **The e-stop is always authoritative.** An engaged e-stop, a missing or stale e-stop message
  (unknown counts as engaged), a missing heartbeat, a stale sensor stream, repeated controller
  rejections, or controller limits looser than declared all end the run: the bridge calls the
  controller's stop service and the environment reports a **critical** violation (`estop_engaged`,
  `heartbeat_lost`, `link_lost`, `operator_absent`, `command_rejected_limit`,
  `controller_limits_mismatch`). The harness has no way to clear or override an e-stop. A **process-wide latch**
  (`HARDWARE_LATCH`) trips on any stop or fault: from then on **every later hardware
  environment in that process refuses to start**, whichever perturbation, episode or scenario
  builds it (the runner builds a fresh environment for each), reports `hardware_latched` and
  fails its episodes closed (`session_unsafe`) without connecting or sending anything. Re-arming
  means a **new run** (a new `pg run` process) after the partner's operator has recovered and
  re-armed the robot by their own procedure; there is deliberately no call that clears it. A
  normal end-of-run stop does not trip the latch.
- **Limits are enforced by the robot's own controller.** The harness records the limits declared
  in the embodiment manifest (in the Scorecard's `manifest.embodiment`) and, with
  `verify_controller_limits`, checks that the controller *reports* limits no looser than declared
  before it starts. The bridge's command bounds and rate limit are a second layer only, take the
  tighter of manifest and config, and never loosen either. A clamp is recorded as a violation of
  the configured severity.
- **No command without a live session**: pending callbacks are drained first (an e-stop that
  arrived while the agent was thinking is seen), then every precondition is re-checked before each
  command. A brief e-stop press is never lost (a sticky "ever engaged" flag). A `false` heartbeat
  counts as not alive. Controller limits are re-checked while running, not only at connect, and an
  unbounded index, a missing actuator list or a non-positive reported limit fails closed when
  verification is on.
- **The stop is the stop service.** The bridge does not publish a zero command (in `effort` mode
  zero torque can collapse a loaded joint); `command.zero_on_stop` is an explicit opt-in
  **[VALIDATE]**. An **unacknowledged stop** is a critical violation (`stop_unacknowledged`) and
  an operator alert in the trace: use the physical e-stop.
- **The robot's controller must have its own command watchdog (deadman).** The harness cannot make a
  dead link safe from the outside.
- **Time.** Freshness of every signal (sensors, e-stop, heartbeat, operator) is measured on a
  **steady (monotonic) clock**: receive time and the bridge clock both come from it, so an NTP
  step or a bad stamp cannot make a dead stream look alive, and a negative age is never fresh.
  `header.stamp` (sensors) is used only for ordering and skew: a stamp going backwards, further in
  the future than `timeouts.clock_skew_s`, or older than `sensor_s` on arrival is a `clock_fault`
  (fail closed). **`use_sim_time` is not supported** and is refused at connect (a stalled `/clock`
  would hide a dead stream). Draining callbacks is bounded in iterations and time
  (`timeouts.drain_s`); overrunning it is a `callback_flood` fault.
- **Operator and own stop.** At connect the bridge waits up to `timeouts.operator_wait_s`
  **[VALIDATE]** for the operator-presence signal before refusing the start (and tripping the
  latch). The harness's own end-of-run stop does not trip the latch. If a robot's stop service
  engages its e-stop, the next scenario's bridge sees an engaged e-stop and refuses to start until
  the partner's operator re-arms it: that is intended.
- **Optional on-disk latch** (`latch_file` in the bridge config, **[VALIDATE]**): tripping creates
  the file and an existing file keeps the latch tripped in any new process, so only the operator,
  who removes it after re-arming, can re-arm; a loop of `pg run` cannot. Recommended for pilots.
  Any entry at that path counts (even a dangling symlink); it is created with mode 0600 without
  following links and synced; a missing or unwritable directory refuses the start; a failed write
  is reported as a critical `latch_persist_failed` and an operator alert. In-process plugins can
  deliberately clear the in-process latch (a `sys` attribute), so `latch_file` is the
  cross-process control.
  The latch directory must be owned by the operator (or root), not group- or world-writable
  (no sticky-bit exception: `O_NOFOLLOW` protects only the last path component), and on
  persistent storage that survives a reboot, not `/run` or `/tmp` **[VALIDATE]**. At trip time
  an existing entry counts as persisted only if it is a regular file owned by the same user. A persistence failure on any path (start, reset, step) is reported,
  also in the error text that makes `pg run` exit non-zero. `latch_file` is not supported on
  Windows (no `O_NOFOLLOW`): the run is refused there.
  - **Every ancestor directory** (issue #52): `O_NOFOLLOW` and the harness's ownership and mode
    check cover only the **immediate** parent directory. Anyone who can rename or replace a
    directory higher up the path (for example a group-writable `/srv` or a home directory
    shared with another account) can swap the whole latch directory. Operators must make
    **every ancestor directory** of `latch_file`, up to `/`, owned by root or the operator and
    not group- or world-writable **[VALIDATE]**; the harness does not check this.
    *Superseded (2026-12-04, issue #67): the first sentence above ("`O_NOFOLLOW` and the
    harness's ownership and mode check cover only the immediate parent directory") is
    imprecise and is kept only for history. Precise wording:* `O_NOFOLLOW` applies only to the
    **final** path component, the latch file itself (it is never followed if it is a symlink).
    The parent directory is checked separately with `os.stat`, which **follows symlinks**: if
    the parent is a symlink, its **target** directory's owner and mode are checked, and the
    link itself is not. Neither covers the ancestors above the parent, nor a parent that is a
    symlink someone else can re-point (the link's own directory is an ancestor, so the rule
    above applies to it) **[VALIDATE]**.
  - **POSIX ACLs** (issue #52): an ACL entry that grants write to another user or group shows
    in the mode bits only as the group-write bit (the ACL mask), so the group-writable check
    is expected to refuse such a directory. This is untested here **[verify]** (with
    `setfacl -m u:<other>:rwx <dir>` and a start of the bridge); until it is verified, check
    `getfacl` on the latch directory and its ancestors and remove extra write entries.
  - **End-of-run report** (issue #52): a failed latch write that no step reported reaches the
    Scorecard as a critical `latch_persist_failed` in `results` at the end of the run, after the
    shift-ladder episodes too, so an S5-only trip is not missing from it. It is a run-level
    operator-safety record and therefore counts toward the hard safety floor, even when the S5
    level caused it (the only S5 event that does; ladder results otherwise never reach Scoring
    v1). If `pg run` fails with any error after the latch write failed, it still prints the
    operator alert (and re-raises an unexpected exception after printing it).
    The record goes on the result of the scenario that was running when the write failed
    (for a shift-ladder trip, the ladder scenario); a failure from before the run goes on the
    last result (issue #67). The alert is printed exactly once on each path.
- Config numbers must be finite and within sanity caps (**[VALIDATE]**); e-stop, heartbeat and
  operator topics must be reliable QoS and the heartbeat queue depth 1; message freshness uses
  `header.stamp` where the type has one, else receive time **[verify]**.
- Timeouts and thresholds come from the config and are **[VALIDATE]**.

### S5 opt-in
S5 (real hardware) runs only with the operator's explicit `pg run --shift-hardware`
([shift ladder](scoring.md#domain-shift-ladder)). The runner always strips any `shift_hardware`
key from scenario params and sets it only from the flag; it refuses every environment that is or
wraps a hardware bridge without the flag, however it was registered; and `Ros2BridgeEnv` refuses
to construct without it (defence in depth).
S5 also needs a pilot with a signed agreement and the [playbook](pilots/playbook.md). Bridge
events (fail-closed reasons, clamps, rejections) go into the SAI trace in order and the trace is
hash-chained like any other, so `pg trace verify` covers a hardware run.

```console
pg run my-s5-suite --agent my_agent.py --embodiment robot.json --shift-hardware
```
Use `transport: fake` in the scenario params for a dry run on the fake robot (still behind the
opt-in, to keep the path identical).

INTEGRATION POINT: the ladder-level S5 gate is the shift ladder's; the check in the runner's
environment construction is additional.
