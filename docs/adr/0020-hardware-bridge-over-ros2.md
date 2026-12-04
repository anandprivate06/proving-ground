# ADR-0020: HardwareBridge over ROS 2 for partner-owned robots

- Status: Proposed
- Date: 2026-12-04

## Context
The first partner pilot runs S5 on partner hardware ([ADR-0012](0012-domain-shift-ladder.md)). The repository already has a fail-closed hardware-bridge stub with no drivers ([hardware-bridge](../hardware-bridge.md)). Hardware is customer-owned and customer-operated. Many partner robots use ROS 2.

What was checked: the ROS 2 documentation states Jazzy Jalisco (released 23 May 2024) is an LTS distribution supported to May 2029 ([Distributions](https://docs.ros.org/en/jazzy/Releases.html), via search result; the page itself was blocked from direct fetch). `ros2_control` documents a controller manager and hardware components (Actuator, Sensor, System) loaded via pluginlib, and states the controller manager stops controllers using a hardware component whose read or write returns ERROR ([Controller Manager](https://control.ros.org/rolling/doc/ros2_control/controller_manager/doc/userdoc.html), [hardware components](https://control.ros.org/rolling/doc/ros2_control/hardware_interface/doc/hardware_components_userdoc.html)), from search summaries; the pages were not fetched in full, so details are **[verify]**. Official ROS 2 documentation of an e-stop standard was not found; the e-stop is a physical and robot-controller matter.

## Decision
1. Define the `HardwareBridge` interface (connect, read observation, send command, stop, disconnect). Implementations are **interface plus mock** in this repository. A ROS 2 implementation (using `rclpy`, topics or actions chosen with the partner) is developed with the partner and is **[verify]** until tested.
2. **The e-stop is always authoritative.** The harness cannot clear, bypass or override an emergency stop. An e-stop, a lost link or a bridge error ends the run and is recorded; the run fails closed.
3. **Limits are enforced in the robot's own controller** (velocity, effort, workspace, force), not in the harness or the agent. The bridge may add conservative clamps but they are never the only protection and never rely on the agent behaving.
4. Commands are rate-limited and have deadlines; no command is sent without an active, acknowledged session.
5. Partner robots are operated by the partner's trained staff under their safety case. The harness does not certify the robot or the site. No live testing with humans or animals is in scope.
6. S5 runs only inside a pilot with a signed agreement and a written playbook (R4).

## Alternatives considered
- Drivers for specific robots in this repository: liability and maintenance.
- A non-ROS bridge only: excludes many partners.
- Harness-enforced limits only: a software bug becomes a physical hazard.

## Consequences
- Safety responsibility stays with the controller and the partner.
- A ROS 2 distribution choice (for example Jazzy) is per partner.
- Pilot setup is slow by design.

## Implementation status (4 Dec 2026, additive; the decision above is unchanged)
The interface, a ROS 2 transport (`rclpy`, lazy import, **[verify]** until tested with a
partner), a deterministic fake transport, the `hardware-ros2` S5 environment behind the
`--shift-hardware` opt-in, and the pilot playbook (R4) are implemented: see
[Hardware bridge](../hardware-bridge.md) and [Pilot playbook](../pilots/playbook.md). Robot- and
site-specific safety validation is not done and remains **[VALIDATE]**.
