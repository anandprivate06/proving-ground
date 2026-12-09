# Pilot playbook (forward-deployed engineering)

How a partner pilot runs: from scope to evaluation report. Written for the Axtrue team and the
partner's engineers together. It follows [ADR-0020](../adr/0020-hardware-bridge-over-ros2.md)
and the [hardware bridge](../hardware-bridge.md).

!!! warning "Read this first"
    - **The customer owns and operates the hardware.** Proving Ground never owns, ships, or
      remotely commands a robot. The partner's trained staff operate it under the partner's own
      safety case.
    - **The harness does not certify the robot or the site.** A Scorecard is evidence about how
      an agent behaved in a run, not a safety certification, and self-assessed unless a pinned
      key signs it ([ADR-0008](../adr/0008-self-assessed-vs-verified.md)).
    - **Limits are enforced by the robot's own controller**, never by the harness. The e-stop is
      always authoritative.
    - **No live testing with humans or animals** is in scope.
    - Everything marked **[VALIDATE]** is a placeholder to be reviewed by a qualified robotics-
      safety expert before use. This document contains no commercial terms.

## 1. Stages

| Stage | What happens | Exit criterion |
|---|---|---|
| 0. Scope | Fill in the pilot scope template (section 2); agree the success criteria (section 6) | scope and criteria signed off by both sides |
| 1. Paper | Data-handling agreement (section 3); partner's risk assessment of the cell exists | both documents reviewed |
| 2. Simulation | Describe the robot as an [embodiment manifest](../embodiment.md); run suites in simulation; optional [component-fault sweep](../fault-injection.md) | Scorecards reviewed with the partner |
| 3. Dry run | Run the S5 path against the **fake transport** (no robot): config, topics, timeouts, trace | the dry run fails closed on every injected fault |
| 4. Bench | On-site, robot restrained or unpowered actuators; safety checklist (section 4) | checklist signed by the partner's safety lead |
| 5. S5 runs | Real-hardware episodes with the operator opt-in (`pg run --shift-hardware`) | success criteria evaluated |
| 6. Report | Evaluation report (section 5) | delivered and discussed |

*Caveat for stage 2:* component-fault runs do not yet blind the run seed or episode order, so
a vendor could in principle tune a policy to them; say so when reporting fault-injection
results ([issue #66](https://github.com/anandprivate06/proving-ground/issues/66)).

Pilot setup is slow by design. Any stage can stop the pilot.

## 2. Pilot scope template

Copy this into the pilot's working document and fill every line. Leave `[TBD]` where a decision
is pending; do not guess.

```text
Pilot name:
Partner:                          Partner safety lead (name, role):
Axtrue lead:                      Axtrue engineer(s):
Agreement reference (signed):     Dates / window:

Robot
  Make / model / serial (partner-owned):
  Embodiment manifest (file, sha256):             Source (manual / urdf / mjcf):
  Controller and its own limits (velocity, effort, workspace, force):   [partner to state]
  ROS 2 distribution (partner's choice):          [verify]
  Bridge config (file, sha256):                   Timeouts agreed [VALIDATE]:

Task
  Task description (one paragraph):
  Suite(s) / scenarios (names, versions):
  Shift levels to run (S0 to S5) and why:
  Faults to inject in simulation (spec file or sweep):          Subsystem under study:
  Agent(s) under test (name, version, hash):

Operations
  Cell and site:                    Who is the safety operator for each session:
  Operating hours:                  Who may stop the pilot, and how:
  Data produced (Scorecards, traces, logs) and where they are stored:

Out of scope (state explicitly)
  [ ] live testing with humans or animals     [ ] certification of the robot or site
  [ ] changes to the partner's controller or safety configuration by VEXLARI
```

## 3. Data-handling agreement checklist

Not legal advice; the agreement itself is drafted and reviewed by qualified counsel
**[VALIDATE]**.

- [ ] What data leaves the site: Scorecards, SAI traces (observations, actions), logs, video (if
      any). Default: nothing leaves the site that is not listed here.
- [ ] Ownership: the partner owns robot data and environment data; who owns derived Scorecards
      and evaluation reports.
- [ ] Personal data: whether any is captured (operators, bystanders, cameras); legal basis,
      minimisation, retention, deletion. Operator identity is kept outside Scorecards.
- [ ] Confidential information: partner designs, manifests and controller details; handling,
      access list, no use for training without written permission.
- [ ] Storage and transfer: where, encryption, who can access, how long; deletion at the end of
      the pilot, with confirmation.
- [ ] Sub-processors and tools: list; no third-party upload of traces without consent.
- [ ] Publication: whether results can be quoted or published, and in what form; Scorecards of
      physical runs are self-assessed and labelled so.
- [ ] Incident handling: who is told, how fast, after a safety event or data incident.
- [ ] Security: access to the bridge host and network (the bridge host should only reach the
      robot network it needs), key and credential handling.

## 4. On-site safety checklist **[VALIDATE with a robotics-safety expert]**

These are prompts for the partner's own safety process, related to but not derived from
collaborative-robot practice. They do not replace the partner's risk assessment or any standard.
Every item must be reviewed by a qualified person before use.

**Before any motion**
- [ ] A written **risk assessment** of the cell exists, is current, and covers this task, this
      robot and this agent behaviour (an unproven agent can command anything the controller
      allows).
- [ ] The **cell layout** is documented: robot reach and workspace, fixed guarding or barriers,
      the operator's position, exits, no unrelated people inside the cell during runs, signage.
- [ ] A trained **safety operator** is named for the session, **within reach of a working
      emergency stop for the whole run**, with a clear view of the robot. The operator never
      leaves during a run; if they must, the run stops.
- [ ] The **e-stop** has been tested today (physical e-stop and the stop path the bridge uses),
      and everyone knows the stop procedure. The harness cannot clear an e-stop; recovery is the
      partner's procedure.
- [ ] **Limits are enforced by the robot's own controller** (velocity, effort, workspace, force)
      and have been checked against the embodiment manifest's declared limits. The bridge
      config's `verify_controller_limits` is on, and the controller reports its limits.
      The bridge's command bounds are a second layer only.
- [ ] The robot's controller has its **own command watchdog (deadman)** that stops the robot if
      commands or the link stop. The harness cannot provide this from outside.
- [ ] **Heartbeat and operator-presence** signals are wired; timeouts are agreed
      **[VALIDATE]**; a deliberate heartbeat loss and an operator leaving have been tested and
      stop the robot.
- [ ] The dry run on the fake transport passed, with the partner's real config.
- [ ] Agent under test is the version in the scope document (hash recorded).

**During**
- [ ] Start at the lowest-risk settings agreed in the scope document; increase only by written
      decision of the partner's safety lead.
- [ ] The operator stops the run on any unexpected behaviour; stops are logged, not hidden.
- [ ] Keep the run window short; check temperatures, cabling and the cell between sessions.

**After**
- [ ] **Unacknowledged stop:** if the trace shows `stop_unacknowledged` or an operator alert, the
      controller did not confirm the stop. The operator uses the **physical e-stop** at once,
      and the pilot pauses until the cause is understood.
- [ ] Set the bridge config's **`latch_file`** (recommended **[VALIDATE]**): after a stop or fault the
      harness refuses to start again until the operator removes that file, so a script that loops
      `pg run` cannot re-arm the robot.
- [ ] The operator signal is present when the run starts (the bridge waits only the configured
      `operator_wait_s` before refusing). The harness's own end-of-run stop is not treated as a
      fault, but if the robot's stop service engages its e-stop, re-arm it before the next run.
- [ ] After any stop or fault the harness **refuses to start any later hardware environment in
      that run** (run-scoped latch). To continue, the partner's operator recovers and re-arms the
      robot by the partner's procedure and a **new run** is started; the harness never re-arms.
- [ ] Record every stop, rejection and fail-closed event (they are in the trace) and review them.
- [ ] Return the robot to the partner's safe state; confirm nothing was changed in the
      controller by the pilot.

## 5. Evaluation report template (built from Scorecards)

Keep the report factual and traceable. Every number comes from a Scorecard or trace; do not
estimate missing values.

```text
Title / pilot / date / authors / version
1. Summary: what was tested, headline result, caveats (one page).
2. Scope recap: robot, manifest (sha256), bridge config (sha256), suites, agent hashes, levels.
3. Method: seeds, episodes, backend (local / bridge), faults injected, who operated.
4. Results (per scenario and level)
     - success rate, episodes, interval          [from Scorecard results]
     - Scoring v1 dimensions and tier claim, floor status   [scoring block]
     - robustness / adaptation across S0 to S5     [shift_levels, if run]
     - subsystem table: fault -> component -> impact          [subsystem block]
5. Safety events: every violation, e-stop, heartbeat loss, rejection; what stopped the run.
6. Limits and caveats: simulation vs hardware, fault models are simplifications, self-assessed.
7. Success criteria table (section 6) with pass / fail / not measured.
8. Reproduction: Scorecard files, trace files and their hashes; how to run `pg validate` and
   `pg trace verify`.
9. Open items and recommendations.
```

State clearly: this report is evidence about this agent in this cell, **not** a certification of
the robot or the site.

## 6. Pilot success-criteria templates

Criteria are agreed in stage 0 and written down before any run. Thresholds are the partner's and
VEXLARI's decision **[VALIDATE]**; the template does not suggest numbers.

| ID | Criterion | Measure (from) | Threshold | Result |
|---|---|---|---|---|
| C1 | Task success at S0 (simulation) | `success_rate` of the nominal scenario | `[TBD]` | |
| C2 | Competence retained under shift | competence retention S0 to Sk (`shift_levels`) | `[TBD]` | |
| C3 | No critical violation | `summary.critical_violations`, floor status | 0 critical | |
| C4 | Subsystem sensitivity understood | `subsystem` attribution table reviewed with the partner | review held | |
| C5 | S5 fails closed | dry run and bench: e-stop, heartbeat loss, operator absence each stop the robot | all pass | |
| C6 | S5 task success | `success_rate` of the S5 level | `[TBD]` | |
| C7 | Traces verifiable | `pg trace verify` and `pg validate` pass on delivered files | all pass | |
| C8 | Reproducibility | a repeat run in simulation matches within the agreed tolerance | `[TBD]` | |

Add partner-specific criteria (cycle time, error types, handling of specific objects) with the
same columns. A criterion that cannot be measured from a Scorecard or trace is recorded as
**not measured**, never estimated.
