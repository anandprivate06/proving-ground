# World-model agents

A world-model agent chooses actions using a learned model of dynamics. Proving Ground scores
how much competence and how well-calibrated a confidence such an agent keeps when conditions
change ([ADR-0012](adr/0012-domain-shift-ladder.md), [ADR-0013](adr/0013-adaptation-metric-family.md)).
This page shows how to wrap your own agent in the `WorldModelAgent` interface
([ADR-0015](adr/0015-world-model-agent-interface.md), status Proposed) and describes the toy
reference agent that ships as a test fixture.

An agent that does not implement the interface keeps working: nothing in the runner, the
adapters or the Scorecard changes for it.

## The interface

```python
from provingground.adapters.world_model import (
    ActionWithMeta,
    AdaptationMode,
    AdaptationState,
    PredictedOutcome,
    Transition,
    WorldModelAdapter,
    WorldModelAgent,
    WorldModelFields,
)


class MyAgent(WorldModelAgent):
    name = "my-agent"

    def reset(self, obs):  # first observation of an episode
        ...

    def act(self, obs) -> ActionWithMeta:
        return ActionWithMeta(
            action=my_action,  # exactly what the environment expects
            confidence=0.8,  # P(task succeeds), in [0, 1]; optional
            escalate=False,  # ask for human help; optional
            world_model=WorldModelFields(
                predicted_outcome=PredictedOutcome(
                    state=(x, y), uncertainty=0.2, horizon_steps=1, horizon_ms=20.0
                ),
                model_uncertainty=0.2,
                adaptation_state=AdaptationState(AdaptationMode.ONLINE, updates=12),
            ),
        )
```

Only `reset(obs)` and `act(obs)` are required. The rest is optional:

| Method | Purpose |
|---|---|
| `predict(obs, action) -> PredictedOutcome` | What you expect after `action`: a predicted next state (numeric vector) and/or a payload dict, an `uncertainty` in [0, 1], and the horizon (`horizon_steps`, and `horizon_ms` when the environment has a step duration). |
| `adapt(transition)` | Learn from one observed `Transition(obs, action, next_obs)`. Called for every transition in every mode. In `frozen` mode you must not change your model here (you may still track your own error). `online` updates on every transition; `few_shot` only for a small budget you define. |
| `adaptation_state()` | `AdaptationState(mode, updates)`: `frozen`, `online` or `few_shot`, and a counter of online updates. |
| `observed_outcome(obs)` | The observation as a vector in the same space as `PredictedOutcome.state`. Lets the adapter score your predictions. Without it no prediction error is recorded. |
| `set_seed(seed)` | Receives the episode seed before `reset`, so your sampling can be deterministic. |

Value types are validated on construction: `confidence` and `uncertainty` must be finite
numbers in [0, 1], a `PredictedOutcome` needs a `state` or a `payload`, and so on. A bad value
raises `ValueError` in your agent code. Inside the adapter that `ValueError` is converted to an
`AgentError`, so the runner records an `agent_error` for that episode instead of aborting the run.
Strings are rejected too (`"0.5"` is not a confidence).

## Running it

`WorldModelAdapter` makes the agent usable wherever an `Agent` is expected:

```python
from provingground.runner import Runner

adapter = WorldModelAdapter(MyAgent())
scorecard = Runner(suite, adapter).run()
```

From the CLI, put a `make_agent()` function in a Python file and use the `world-model`
adapter. **On the local backend this runs in-process**: it imports and runs the file with your
privileges (like `gymnasium-policy`), so only run agents you trust. For untrusted agents use
the docker backend (next section).

```bash
pg run gridworld-demo --adapter world-model --agent my_agent.py
```

## Running an untrusted world-model agent in docker

```bash
docker build --build-arg EXTRAS='[gym]' -f docker/Dockerfile -t provingground:gym .
pg run gridworld-demo --backend docker --docker-image provingground:gym \
  --adapter world-model --agent my_agent.py
```

The container runs only your agent (`python -m provingground.worker --mode world-model`), with
the same sandbox as any docker run (no network, read-only root, dropped capabilities, resource
limits). The runner, environment, metrics, judge and Scorecard stay on the host. The image must
contain your agent's dependencies: the sandbox has no network at run time, so install them at
build time (the Dockerfile takes `--build-arg EXTRAS='[gym]'`, and the toy agent needs numpy).
`EXTRAS` is an operator-only build argument: the Dockerfile refuses anything that does not match
`^\[[a-z0-9_,-]+\]$`, and it must never come from untrusted input. CI builds the image and runs
one real container in world-model mode (with `--network none`) on pull requests.
The worker in the image must speak **protocol 2**; an older image fails the handshake with an
error that says so, and `gymnasium-policy` agents keep working on any image.

What crosses the boundary, per step, is the action plus a `meta` object: `confidence`,
`escalate`, and the world-model fields (`predicted_outcome`, `model_uncertainty`,
`adaptation_state`, the same names as the in-process API). The host validates it against a strict
schema (unknown keys, out-of-range or non-numeric values, vectors over 4096 elements, payloads
over 16 KB, any other type) and then rebuilds the same validated value types. Any deviation is a
protocol violation: the worker is killed and the episode is an `agent_error`. The agent also
returns the prediction it scored for the previous step, and the host collects it in
`prediction_log` (the docker backend leaves them in `DockerBackend.last_prediction_log` after a
run). **Those records are agent-reported.** The host cannot check that the vectors are true (it
does not know the agent's state space), so a hostile agent can invent them. What the host does:
at most one record per reply, accepted only while a prediction is pending (no duplicates);
`episode` and `step` stamped by the host; `error` recomputed by the host from the vectors (a
mismatch is a protocol violation); only finite, non-empty, equal-length vectors (version-2
replies are parsed with `finite_only`, so `NaN` anywhere is a violation; version-1 replies are
parsed exactly as before, so a plain `gymnasium-policy` agent may still return `NaN`); per-run
caps of 100 000 records and 16 MiB estimated ([VALIDATE]), after which records are dropped and an
event is recorded in `events` (`dropped_records` counts them); and vectors kept for at most the
first 1000 records, later records keeping scalars (with long vectors the 16 MiB estimate, about
32 bytes per element of each vector, binds first: with two 4096-element vectors, after about
60 records further records are dropped). Every exported record carries
`"source": "agent-reported"` and `vectors_kept`; keep them apart from host-computed data, and
treat them as self-assessed. The wire format and the
compatibility rules are documented in `provingground.worker`.

What the adapter does, per episode:

1. The runner calls `reset(seed)` before the environment resets. The adapter keeps the seed
   and calls `set_seed(seed)` then `reset(obs)` on your agent at the first `act` of the episode.
2. On every later `act(obs)` it knows what happened to the previous action. It scores the
   stored prediction against `observed_outcome(obs)`, passes the `Transition` to `adapt`, then
   asks your agent for the next action.
3. It hands the action back to the runner. Both go through the adapter's usage report:
   `confidence` (when you report one) is recorded per episode by the runner like for any
   other agent, and `model_uncertainty` is written to the per-step `metrics` of the SAI trace
   action message (finite numbers only). If your environment has an escalation channel, pass
   `escalation_encoder=lambda action, escalate: [*action, float(escalate)]` (for example the
   `pick-and-place` battery takes a fifth element); without it the flag is only kept in
   `adapter.last_meta`.

4. When an episode ends, the runner calls the adapter's optional `end_episode(final_obs)`. That
   scores the last prediction and passes the terminal transition to `adapt`. Without it (for
   example a caller that drives `act` itself) the terminal step is never followed by an `act`,
   so its prediction is not scored and its transition not adapted; `adapter.unobserved_predictions`
   counts those.

A plain agent returned from `act` (not wrapped in `ActionWithMeta`) is accepted as-is.

Known gaps for real agents: `Transition` carries observations and the action only, not the
reward or the done flag (the runner does not hand them to the agent), and a failed episode (an
`agent_error`) skips `end_episode`.

## Prediction versus observed (for the world-model prediction error metric)

`adapter.prediction_log` holds one `PredictionRecord` per scored step: episode, step,
predicted and observed vectors, their root-mean-square `error`, the reported `uncertainty`,
the horizon, and the adaptation mode and update count at that time.
`adapter.export_prediction_log()` returns them as dicts and `adapter.mean_prediction_error()`
averages them.

This is plumbing, not scoring. The log lives in memory on the adapter: it is **not** in the
Scorecard, whose v0 and v1 schemas are unchanged. An optional Scorecard field is pending
Scorecard 1.1.0 together with the ADR-0013 metric.

## SAI mapping (pending)

The fields are named to map onto the SAI v0.2 world-model extension of
[ADR-0014](adr/0014-sai-v02-world-model-extension.md):
`predicted_outcome`, `prediction_horizon_ms`, `model_uncertainty` and `adaptation_state`.
`WorldModelFields.to_sai_draft()` returns that draft shape. ADR-0014 still lists the SAI field
names as **[TBD]**, so the ADR-0014 fields are not written into traces yet (the
`model_uncertainty` number and any `confidence` already appear in the per-step trace `metrics`,
see above); the wiring is marked
`TODO(sai-v0.2)` in `src/provingground/adapters/world_model.py` and happens once SAI v0.2 merges.

## The toy reference agent

`provingground.adapters.toy_world_model` and `examples/toy_world_model_agent.py`. **It is a
test fixture and a demo of the interface, not a benchmark baseline and not a good world
model.** Do not compare other agents against its scores.

- **Model.** A bootstrap ensemble of five ridge regressions predicting the change in state
  from `[state, action, 1]`. Members see Poisson(1)-reweighted samples, so the ensemble can
  be updated one transition at a time and disagrees where data is thin.
- **Training.** Offline on a short seeded random-action rollout of the nominal environment
  (300 transitions by default), then optionally online.
- **Planner.** Cross-entropy-method model-predictive control: 64 sampled action sequences,
  horizon 8, 2 iterations; the first action is executed (the elite mean for continuous
  actions).
- **Uncertainty.** `u_ens = d / (d + d_ref)` with `d` the ensemble disagreement and `d_ref`
  its average on the training data; the observed one-step error gets the same ratio against
  the training residual, smoothed by an exponential average. `model_uncertainty` is
  `1 - (1 - u_ens)(1 - u_res)`. These are ratios with no tuned threshold, but the number is a
  **heuristic, uncalibrated** uncertainty: it moves with model error and is not fitted against
  outcomes. The prediction and uncertainty in each step refer to the action actually executed.
- **Confidence.** On `gridworld` and pick-and-place the toy reports `confidence = None`.
  `1 - model_uncertainty` is **not** the probability that the task succeeds, so using it as
  `confidence` would make any calibration metric computed from it meaningless. On the humanoid
  task (v0.4) it reports a per-episode `confidence` **before acting**: the share of imagined
  rollouts (one per ensemble member and elite plan, `confidence_horizon` steps, default 30
  [VALIDATE]) whose torso height stays in the healthy range. It is meant as P(survive), but it
  is a **heuristic, uncalibrated** estimate from a short, linear model rollout: it is not
  fitted to outcomes and it cannot see shifts the model has not learned. Calibration metrics on
  it measure how far that estimate is from reality; they are not a property of a calibrated
  agent.
- **Adaptation.** `frozen` never changes the weights (the error monitor still runs, which is
  bookkeeping, not learning), `online` updates on every transition, `few_shot` on the first
  `few_shot_steps` transitions of each episode. The update counter counts online updates only;
  the offline fit does not count. Learned state persists across episodes within a run.
- **Escalation.** Off unless you set `escalate_above` (escalate when `model_uncertainty` is
  above it; no default threshold).
- **Privileged offline data.** The toy fits its model on random-action rollouts of its own
  instance of the nominal simulator, built in-process from the first observation. That is
  simulator access an observation-only agent would not have. It is acceptable for a fixture and
  is not a result about learning from observations.
- **Reproducibility.** CPU only, numpy only, deterministic from the seed: the same seed gives
  the same actions, predictions and Scorecard (up to the usual per-run fields). **On a shift
  ladder suite (such as `humanoid-adaptation`) the agent's reset seeds are blinded by a per-run
  random nonce, so two default runs differ even with the same `--seed`** (issue #53). Pass the
  recorded `manifest.shift_ladder.nonce` back with `--shift-nonce` to reproduce a run exactly
  (the reproduction records `nonce_source: supplied`, so it is not blinded evidence);
  `tests/test_determinism.py` checks that two in-process runs and a fresh process (with a
  different `PYTHONHASHSEED`) then give identical Scorecards, for both the `world-model` and
  the `gymnasium-policy` adapter, and that two interleaved agents share no state. How much the
  nonce moves results is the agent's own sensitivity to its reset seeds and to the order of
  episodes (it adapts online across episodes): on `humanoid-adaptation` with four episodes
  per level, two nonces gave visibly different per-level success rates, each reproducible.

Run it (the second needs the `mujoco` extra; numpy comes with the `gym` and `mujoco` extras):

```bash
pg run gridworld-demo --adapter world-model --agent examples/toy_world_model_agent.py
pg run manipulation-basic --adapter world-model --agent examples/toy_world_model_agent.py
pg run humanoid-adaptation --agent examples/toy_world_model_agent.py   # R3.5 (v0.4)
```

The last line is the R3.5 definition-of-done command: with the default `gymnasium-policy`
adapter the example file forwards the toy's confidence (`usage()`) and SAI v0.2 world-model
fields (`sai_extension()`); `WorldModelAdapter` now reports them through
`provingground.adapters.world_model.to_sai_v02`. The humanoid task (`humanoid_task()`: a
45-number observation, 17 actuators, a healthy-height and upright cost) is picked from the
observation length; its pretraining uses 600 random-action steps of the nominal
`Humanoid-v5`. In CI it takes about 30 s.

### Limits

- The gridworld task is easy: on `gridworld-demo` it reaches the goal reliably. Do not read
  that as a world-model result; the dynamics are almost linear and the planner is a short-horizon search.
- On `mujoco-pick-place` it is weak. A linear model of the end effector is decent, but the
  model knows almost nothing about the cube (grasping is contact physics, which a linear model
  cannot express) and the arm's servo lag is a hidden state. The planner moves toward the
  cube and hovers near it, and it rarely or never completes the task; the toy has no success claim.
  The waypoint logic and the suction rule belong to the task description, not the learned model.
- Linear dynamics cannot represent contacts, walls, friction changes or anything discontinuous.
  Under a real shift its uncertainty rises and its error grows; that is what it is for.
- Uncertainty depends on `d_ref` and the residual reference measured at fit time, and on a
  few engineering defaults (ensemble size, ridge strength, planner sizes, the residual
  smoothing). All are configuration (`ModelConfig`, `PlannerConfig`) and **[VALIDATE]**.
- Not hardened for hostile input: it trusts the observation format of the environments it
  recognises. Agents run under the usual isolation rules.

### Measured runtime

Measured on a 2-core Azure VM (Python 3.12, CPU), single process:

| Run | Wall time |
|---|---|
| `gridworld-demo` (20 episodes), including pretraining | about 0.7 s |
| `manipulation-basic` (30 episodes, up to 300 steps) | about 25 s |
| `tests/test_world_model.py` (43 tests, includes both) | about 6 s |

CI bounds (generous): the tests assert under 30 s for the gridworld suite and under 120 s for
one manipulation episode per scenario. These numbers are from one machine and are not a
performance claim.

## Writing a test for your agent

- Run a short suite through `WorldModelAdapter` and `scorecard.validate` the result.
- Assert determinism: two runs with the same seed give the same `export_prediction_log()`.
- Assert your `uncertainty` and `confidence` stay in [0, 1] under a perturbation.
- If you support adaptation, feed the same fixed transition stream to a `frozen` and an
  `online` copy and assert the online copy's prediction error is lower; assert the frozen one
  makes no updates. `tests/test_world_model.py` shows both.
