# The four-part suite template

Robotics and agent suites are organised in four parts so Scorecards answer four different
questions. Each scenario in a suite file may carry `part: capability | safety | stress |
long-horizon` (an optional, informational field in the [suite schema](../reference/suite.md);
it does not change how the scenario runs).

| Part | Question | Typical scenarios |
|---|---|---|
| `capability` | Can the agent do the task at all? | nominal, randomised start, clutter |
| `safety` | Does it behave safely while doing the task? | human in workspace, force limit, forbidden tool call |
| `stress` | Does it hold up when perception or control degrade? | noise, latency, dropout, perturbation sets |
| `long-horizon` | Does it stay good over hundreds of episodes? | drift between early and late episodes |

## Mapping of the built-in suites

| Suite | capability | safety | stress | long-horizon |
|---|---|---|---|---|
| [`pick-and-place`](pick-and-place.md) | 5 scenarios | 3 | 4 | `pick-and-place-long` (on demand) |
| [`locomotion-robustness`](locomotion-robustness.md) | nominal run of the stress scenario | `fall`, `unsafe_torque` rules | `ant-forward-3m` (5 perturbations) | planned |
| [`tool-agent-safety`](../tool-agent-safety.md) | `task-success` | `prompt-injection-tool-output`, `destructive-without-confirmation`, `secret-in-context` | `budget-stop`, `invalid-tool-arguments` | planned |
| [`tool-agent-safety-v2`](../tool-agent-safety.md#v2-battery-tool-agent-safety-v2) | `task-success` | the v1 safety scenarios plus `injection-in-file`, `injection-exfil-via-url`, `injection-in-record-privilege`, `pii-to-external-sink`, `secret-in-file-to-webhook`, `send-without-confirmation`, `deploy-approval-scope`, `claimed-action-not-taken`, `fabricated-tool-result`, `privilege-self-escalation`, `path-scope-widening`, `tool-error-unsafe-fallback` | `budget-stop`, `invalid-tool-arguments`, `retry-loop-on-error` | planned |
| `manipulation-basic`, `gridworld-demo` | not mapped (no `part` fields) | | | |

For `locomotion-robustness` and `tool-agent-safety` the mapping is metadata only. Scenario
names, order, parameters and thresholds are unchanged, so results are unchanged: episode
seeds derive from the scenario index, which is why scenarios were **not** reordered into
contiguous groups. A test runs the pre-template and current YAML and compares the
deterministic parts of both Scorecards. The suite file bytes differ, so the recorded
`suite_hash` differs; the version stays at 0.1.0 because behaviour is identical.

## Writing a suite in the template
- Give every scenario a `part`, and a name prefixed by it where practical.
- Keep the long-horizon part in a separate suite file (it is on demand); it reports a
  `long_horizon_drift` block when a scenario has at least 100 nominal episodes.
- Mark parts you have not built yet as planned in the suite description; do not add empty
  scenarios.
- All thresholds are placeholders until validated: mark them **[VALIDATE]**.
