"""A toy world-model agent: a small learned dynamics model plus a sampling-based planner.

This is a **test fixture and honest demo** (ADR-0015), not a strong policy and not a claim
about world models. It exists so the harness, the adaptation metrics and SAI-WM have an agent
that really learns dynamics, plans with them, reports model uncertainty and can adapt online.
Read the limits in ``docs/world-model-agents.md`` before drawing any conclusion from its scores.

Parts (numpy only, CPU only, deterministic from the seed; on a shift-ladder suite the harness
blinds the agent's reset seeds with a per-run nonce, so reproduce a run with ``--shift-nonce``):

- :class:`RidgeEnsemble`: ``K`` ridge-regression models of the state change
  ``s' - s = f(s, a)`` on features ``[s, action features, 1]``. Each member sees a
  Poisson(1)-reweighted copy of every sample (an online bootstrap), so the ensemble can be
  updated one transition at a time from running sufficient statistics and members disagree
  where data is thin.
- :class:`ToyWorldModelAgent`: cross-entropy-method (CEM) model-predictive control over the
  learned model. For a continuous task the elite mean of the first action is executed; for a
  discrete task, the first action of the lowest-cost sampled plan.
- :class:`TaskSpec` with :func:`gridworld_task`, :func:`pick_place_task` and (v0.4)
  :func:`humanoid_task`: how an
  environment's observation becomes a state vector, what a plan costs, and how a planned
  action becomes an environment action.

Uncertainty is built from parameter-free ratios, not tuned thresholds: with ``d`` the
ensemble disagreement and ``d_ref`` its average on the data the model was fitted on,
``u_ens = d / (d + d_ref)`` (0.5 when the model is as unsure as it is on its own training
data); the observed one-step error gets the same treatment against the training residual,
smoothed with an exponential average. ``model_uncertainty`` combines the two as
``1 - (1 - u_ens)(1 - u_res)``. This is a **heuristic, uncalibrated** uncertainty: it rises
and falls with model error but is not fitted to outcomes. ``1 - model_uncertainty`` is **not**
the probability that the task succeeds, so the agent reports ``confidence = None`` and any
calibration metric computed from it would be meaningless. Every numeric default below is an
engineering default to **[VALIDATE]**, not a scored threshold.

**Privileged offline data.** The model is fitted (:meth:`ToyWorldModelAgent.pretrain`,
:func:`build_toy_agent`) on random-action rollouts of the agent's *own instance of the nominal
simulator*, built in-process from the first observation. That is simulator access an
observation-only agent would not have; it is acceptable for a test fixture and must not be read
as a result about learning from observations.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from provingground.adapters.world_model import (
    ActionWithMeta,
    AdaptationMode,
    AdaptationState,
    PredictedOutcome,
    Transition,
    WorldModelAgent,
    WorldModelFields,
)
from provingground.core import Action, Environment, Observation

FloatArray = npt.NDArray[np.float64]


# -- task description ------------------------------------------------------------------
@dataclass(frozen=True)
class TaskSpec:
    """Everything environment-specific about the toy agent.

    ``state_fn`` maps an observation to a state vector. Actions are planned as arrays of
    shape ``(action_dim,)``: continuous in ``[action_low, action_high]``, or, when
    ``n_actions`` is set, an integer index in ``[0, n_actions)`` stored as a one-element
    array (and one-hot encoded for the model). ``cost_fn(states, actions, obs)`` scores a batch
    of imagined rollouts (``states`` is ``(N, H + 1, ds)``, ``actions`` is ``(N, H, da)``) and
    returns ``(N,)`` costs, lower is better. ``step_ms`` is the simulated duration of one
    environment step, or ``None`` when it has none.
    """

    name: str
    state_fn: Callable[[Observation], FloatArray]
    action_dim: int
    cost_fn: Callable[[FloatArray, FloatArray, Observation], FloatArray]
    to_env_action: Callable[[FloatArray, Observation], Action]
    from_env_action: Callable[[Action], FloatArray]
    n_actions: int | None = None
    action_low: float = -1.0
    action_high: float = 1.0
    step_ms: float | None = None
    success_fn: Callable[[FloatArray], npt.NDArray[np.bool_]] | None = None
    """Optional (v0.4): which imagined rollouts ``(N, H + 1, ds)`` count as success / survival.
    When set, the agent reports a per-episode ``confidence`` before acting (see
    :meth:`ToyWorldModelAgent.act`)."""
    state_is_observation: bool = False
    """True when the state is the whole observation vector, so predictions are reported as a
    predicted next observation (SAI-WM ``payload.observation``)."""

    @property
    def feature_action_dim(self) -> int:
        return self.n_actions if self.n_actions is not None else self.action_dim

    def features(self, states: FloatArray, actions: FloatArray) -> FloatArray:
        """Model input ``[s, action features, 1]`` for batches ``(..., ds)`` and ``(..., da)``."""
        if self.n_actions is not None:
            idx = np.clip(actions[..., 0].astype(np.int64), 0, self.n_actions - 1)
            a = np.eye(self.n_actions)[idx]
        else:
            a = np.clip(actions, self.action_low, self.action_high)
        ones = np.ones((*states.shape[:-1], 1))
        return np.concatenate([states, a, ones], axis=-1)

    def sample_actions(self, rng: np.random.Generator, n: int) -> FloatArray:
        if self.n_actions is not None:
            return rng.integers(0, self.n_actions, size=(n, 1)).astype(np.float64)
        return rng.uniform(self.action_low, self.action_high, size=(n, self.action_dim))


def _float_vec(values: Sequence[float]) -> FloatArray:
    return np.asarray(values, dtype=np.float64)


def gridworld_task(hazard_weight: float = 10.0) -> TaskSpec:
    """Task for :class:`provingground.envs.gridworld.GridWorld`.

    State: the position. Cost: Manhattan distance to the goal summed over the plan (the last
    step counted twice), plus ``hazard_weight`` per imagined step inside a hazard cell
    (a planner shaping weight, not a safety threshold).
    """

    def state_fn(obs: Observation) -> FloatArray:
        return _float_vec(obs["position"])

    def cost_fn(states: FloatArray, actions: FloatArray, obs: Observation) -> FloatArray:
        goal = _float_vec(obs["goal"])
        dist = np.abs(states[:, 1:, :] - goal).sum(axis=-1)
        cost = dist.sum(axis=1) + dist[:, -1]
        hazards = obs["hazards"]
        if hazards:
            cells = np.rint(states[:, 1:, :])
            hit = np.zeros(cells.shape[:2], dtype=bool)
            for h in hazards:
                hit |= (cells == _float_vec(h)).all(axis=-1)
            cost = cost + hazard_weight * hit.sum(axis=1)
        return np.asarray(cost, dtype=np.float64)

    return TaskSpec(
        name="gridworld",
        state_fn=state_fn,
        action_dim=1,
        n_actions=4,
        cost_fn=cost_fn,
        to_env_action=lambda a, obs: int(a[0]),
        from_env_action=lambda action: _float_vec([float(action)]),
    )


def pick_place_task(
    *,
    hover: float = 0.10,
    cube_top: float = 0.04,
    near_xy: float = 0.005,
    place_tolerance: float = 0.004,
    step_ms: float = 20.0,
) -> TaskSpec:
    """Task for ``mujoco-pick-place`` (and its battery variant).

    State: end-effector xyz and cube xyz. The planner chooses the three velocity commands;
    the suction command is a fixed rule of the task (on while the cup touches the cube and the
    end effector is not yet over the target at table height). The cost pulls the *predicted*
    end effector toward a waypoint picked from the *current* observation (hover over the cube,
    descend, carry, lower, retreat). The defaults are the geometry of that environment
    (cube height, hover height, 20 ms per step = 10 substeps of 2 ms), not tuned thresholds.
    The learned model only has to predict the end effector well; it knows next to nothing
    about the cube, which is one reason this agent is weak.
    """

    def state_fn(obs: Observation) -> FloatArray:
        return _float_vec([*obs["ee"], *obs["object"]])

    def waypoint(obs: Observation) -> FloatArray:
        ee, obj, tgt = obs["ee"], obs["object"], obs["target"]
        held = bool(obs["suction_contact"]) and float(obs["grip"]) > 0.0
        if held:
            over = math.dist(ee[:2], tgt[:2]) <= place_tolerance
            z = cube_top + 0.002 if over else hover
            return _float_vec([tgt[0], tgt[1], z])
        if math.dist(obj[:2], tgt[:2]) <= 0.03 and obj[2] < cube_top:
            return _float_vec([ee[0], ee[1], hover])  # placed: retreat
        if math.dist(ee[:2], obj[:2]) > near_xy and not obs["suction_contact"]:
            return _float_vec([obj[0], obj[1], hover])
        return _float_vec([obj[0], obj[1], cube_top - 0.004])

    def cost_fn(states: FloatArray, actions: FloatArray, obs: Observation) -> FloatArray:
        goal = waypoint(obs)
        d = np.linalg.norm(states[:, 1:, :3] - goal, axis=-1)
        return (d.sum(axis=1) + d[:, -1]).astype(np.float64)

    def to_env_action(a: FloatArray, obs: Observation) -> Action:
        ee, tgt = obs["ee"], obs["target"]
        released = math.dist(ee[:2], tgt[:2]) <= place_tolerance and ee[2] < cube_top + 0.006
        grip = 1.0 if (obs["suction_contact"] or float(obs["grip"]) > 0.0) and not released else 0.0
        return [float(v) for v in a[:3]] + [grip]

    return TaskSpec(
        name="pick-place",
        state_fn=state_fn,
        action_dim=3,
        cost_fn=cost_fn,
        to_env_action=to_env_action,
        from_env_action=lambda action: _float_vec(list(action)[:3]),
        step_ms=step_ms,
    )


HUMANOID_OBS_DIM = 45
"""Observation length of ``Humanoid-v5`` without the cinert / cvel / qfrc_actuator / cfrc_ext
blocks (the ``humanoid-adaptation`` suite): 22 positions (z, quaternion, 17 joints) and 23
velocities."""
HUMANOID_KWARGS = {
    "include_cinert_in_observation": False,
    "include_cvel_in_observation": False,
    "include_qfrc_actuator_in_observation": False,
    "include_cfrc_ext_in_observation": False,
}


def humanoid_task(
    *,
    healthy_z: tuple[float, float] = (1.0, 2.0),
    target_z: float = 1.3,
    upright_weight: float = 5.0,
    action_weight: float = 0.01,
    action_bound: float = 0.4,
    step_ms: float = 15.0,
) -> TaskSpec:
    """Task for ``mujoco-locomotion`` with ``Humanoid-v5`` (45-dim observation, 17 actuators).

    State: the observation. Cost: the squared shortfall of the torso height below ``target_z``,
    plus ``upright_weight`` x the squared deviation of the torso quaternion's ``w`` from 1 (a
    tilt), plus a small action cost. ``success_fn``: every imagined torso height stays inside
    Gymnasium's healthy range ``healthy_z``. The defaults are the environment's healthy range,
    its actuator bounds (+-0.4) and 15 ms per step; the weights are planner shaping, all
    **[VALIDATE]** engineering defaults, not scored thresholds.
    """
    low, high = healthy_z

    def state_fn(obs: Observation) -> FloatArray:
        return _float_vec(list(obs))

    def cost_fn(states: FloatArray, actions: FloatArray, obs: Observation) -> FloatArray:
        z = states[:, 1:, 0]
        w = states[:, 1:, 1]
        shortfall = np.clip(target_z - z, 0.0, None) ** 2
        tilt = (1.0 - np.clip(np.abs(w), 0.0, 1.0)) ** 2
        effort = (actions**2).sum(axis=-1)
        cost = (
            shortfall.sum(axis=1)
            + upright_weight * tilt.sum(axis=1)
            + action_weight * effort.sum(axis=1)
        )
        return np.asarray(cost, dtype=np.float64)

    def success_fn(states: FloatArray) -> npt.NDArray[np.bool_]:
        z = states[:, :, 0]
        return np.asarray(((z > low) & (z < high)).all(axis=1))

    return TaskSpec(
        name="humanoid",
        state_fn=state_fn,
        action_dim=17,
        cost_fn=cost_fn,
        to_env_action=lambda a, obs: [float(v) for v in a],
        from_env_action=lambda action: _float_vec(list(action)),
        action_low=-action_bound,
        action_high=action_bound,
        step_ms=step_ms,
        success_fn=success_fn,
        state_is_observation=True,
    )


def task_for_observation(obs: Observation) -> TaskSpec:
    """Pick the matching built-in task from an observation's keys (or, for a flat vector, its
    length: 45 numbers is the ``humanoid-adaptation`` Humanoid-v5 observation)."""
    if (
        isinstance(obs, list | tuple)
        and len(obs) == HUMANOID_OBS_DIM
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in obs)
    ):
        return humanoid_task()
    if isinstance(obs, dict) and "position" in obs and "goal" in obs and "hazards" in obs:
        return gridworld_task()
    if isinstance(obs, dict) and {"ee", "object", "target", "suction_contact"} <= obs.keys():
        return pick_place_task()
    raise ValueError("no built-in toy task matches this observation; pass a TaskSpec")


# -- dynamics model --------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """Dynamics-model settings. All **[VALIDATE]** engineering defaults."""

    members: int = 5
    ridge: float = 1e-3
    forgetting: float = 1.0
    """Multiplier applied to the running statistics before each online update (1.0 = none)."""
    residual_ema: float = 0.9


@dataclass(frozen=True)
class PlannerConfig:
    """CEM planner settings. All **[VALIDATE]** engineering defaults."""

    horizon: int = 8
    samples: int = 64
    iterations: int = 2
    elite_fraction: float = 0.25


class RidgeEnsemble:
    """An online bootstrap ensemble of ridge regressors for ``y = x @ W`` (y = state change)."""

    def __init__(self, n_features: int, n_outputs: int, cfg: ModelConfig, seed: int) -> None:
        if cfg.members < 2:
            raise ValueError("an ensemble needs at least 2 members")
        if cfg.ridge <= 0:
            raise ValueError("ridge must be > 0")
        if not 0 < cfg.forgetting <= 1:
            raise ValueError("forgetting must be in (0, 1]")
        self.cfg = cfg
        self._rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
        k = cfg.members
        self.gram: FloatArray = np.stack([cfg.ridge * np.eye(n_features) for _ in range(k)])
        self.moment: FloatArray = np.zeros((k, n_features, n_outputs))
        self.weights: FloatArray = np.zeros((k, n_features, n_outputs))
        self.samples = 0

    def observe(self, x: FloatArray, y: FloatArray, *, forgetting: float | None = None) -> None:
        """Add samples ``x (n, f)`` and ``y (n, o)`` to every member (Poisson(1) weights)."""
        n = x.shape[0]
        w = self._rng.poisson(1.0, size=(self.cfg.members, n)).astype(np.float64)
        decay = self.cfg.forgetting if forgetting is None else forgetting
        self.gram = decay * self.gram + np.einsum("kn,nf,ng->kfg", w, x, x)
        # The decay also shrinks the ridge term; add it back so the system stays well-posed.
        self.gram += (1.0 - decay) * self.cfg.ridge * np.eye(self.gram.shape[-1])
        self.moment = decay * self.moment + np.einsum("kn,nf,no->kfo", w, x, y)
        self.weights = np.linalg.solve(self.gram, self.moment)
        self.samples += n

    def predict(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Ensemble mean and std of the predicted change for inputs ``(n, f)``."""
        per_member = np.einsum("nf,kfo->kno", x, self.weights)
        return per_member.mean(axis=0), per_member.std(axis=0)

    def snapshot(self) -> FloatArray:
        return self.weights.copy()


# -- the agent -------------------------------------------------------------------------
def _ratio(value: float, ref: float) -> float:
    """``value / (value + ref)`` in [0, 1]; 1 when the reference is zero and the value is not."""
    if value <= 0.0:
        return 0.0
    return value / (value + ref)


class ToyWorldModelAgent(WorldModelAgent):
    """CEM-MPC over a ridge-ensemble dynamics model. See the module docstring for the limits."""

    def __init__(
        self,
        task: TaskSpec,
        *,
        mode: AdaptationMode | str = AdaptationMode.ONLINE,
        seed: int = 0,
        model_config: ModelConfig | None = None,
        planner_config: PlannerConfig | None = None,
        few_shot_steps: int = 10,
        escalate_above: float | None = None,
        name: str = "toy-world-model",
        confidence_horizon: int = 30,
    ) -> None:
        self.name = name
        self.task = task
        self.mode = AdaptationMode(mode)
        self.seed = seed
        self.model_cfg = model_config or ModelConfig()
        self.planner_cfg = planner_config or PlannerConfig()
        pc = self.planner_cfg
        if pc.horizon < 1 or pc.samples < 2 or pc.iterations < 1 or not 0 < pc.elite_fraction <= 1:
            raise ValueError("invalid planner config")
        if few_shot_steps < 0:
            raise ValueError("few_shot_steps must be >= 0")
        if escalate_above is not None and not 0.0 <= escalate_above <= 1.0:
            raise ValueError("escalate_above must be in [0, 1]")
        self.few_shot_steps = few_shot_steps
        self.escalate_above = escalate_above
        if confidence_horizon < 1:
            raise ValueError("confidence_horizon must be >= 1")
        self.confidence_horizon = confidence_horizon
        """Imagined steps of the confidence rollout **[VALIDATE]** (an engineering default)."""
        self._episode_step = 0
        self._elite: FloatArray | None = None
        self._state_dim: int | None = None
        self.model: RidgeEnsemble | None = None
        self.updates = 0
        self._episode_updates = 0
        self._episode = -1
        self._episode_seed = 0
        self._rng = np.random.default_rng(seed)
        self._disagreement_ref = 0.0
        self._residual_ref = 0.0
        self._residual_u = 0.5
        self._last_error: float | None = None

    # -- fitting ---------------------------------------------------------------------------
    @property
    def fitted(self) -> bool:
        return self.model is not None and self.model.samples > 0

    def fit(self, states: FloatArray, actions: FloatArray, next_states: FloatArray) -> None:
        """Offline fit on transitions ``(s, a, s')`` (not counted as online updates).

        Also sets the reference disagreement and residual that normalise the uncertainty.
        """
        if states.shape[0] < 1:
            raise ValueError("need at least one transition to fit")
        x = self.task.features(states, actions)
        y = next_states - states
        if self.model is None or self._state_dim != states.shape[1]:
            self._state_dim = states.shape[1]
            self.model = RidgeEnsemble(x.shape[1], states.shape[1], self.model_cfg, self.seed)
        self.model.observe(x, y, forgetting=1.0)
        mean, std = self.model.predict(x)
        self._disagreement_ref = float(std.mean())
        self._residual_ref = float(np.sqrt(((mean - y) ** 2).mean()))

    def pretrain(self, env: Environment, steps: int, seed: int, episode_len: int = 50) -> int:
        """Fit on a seeded random-action rollout of ``env``; returns the transitions used.

        ``env`` is the agent's own nominal simulator instance: privileged offline data, see the
        module docstring.
        """
        if steps < 1:
            raise ValueError("steps must be >= 1")
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0xF17]))
        s_list: list[FloatArray] = []
        a_list: list[FloatArray] = []
        n_list: list[FloatArray] = []
        obs = env.reset(seed)
        since_reset, resets = 0, 0
        for _ in range(steps):
            a = self.task.sample_actions(rng, 1)[0]
            s = self.task.state_fn(obs)
            obs, _, done, _ = env.step(self.task.to_env_action(a, obs))
            s_list.append(s)
            a_list.append(a)
            n_list.append(self.task.state_fn(obs))
            since_reset += 1
            if done or since_reset >= episode_len:
                resets += 1
                obs = env.reset(seed + resets)
                since_reset = 0
        self.fit(np.stack(s_list), np.stack(a_list), np.stack(n_list))
        return steps

    # -- WorldModelAgent -------------------------------------------------------------------
    def set_seed(self, seed: int) -> None:
        self._episode_seed = seed

    def reset(self, obs: Observation) -> None:
        self._episode += 1
        self._episode_updates = 0
        self._episode_step = 0
        self._rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self._episode_seed, 0xA11])
        )

    def adaptation_state(self) -> AdaptationState:
        return AdaptationState(self.mode, self.updates)

    def observed_outcome(self, obs: Observation) -> Sequence[float]:
        return [float(v) for v in self.task.state_fn(obs)]

    def _require_model(self) -> RidgeEnsemble:
        if self.model is None or not self.fitted:
            raise RuntimeError("the toy world model is not fitted: call pretrain() or fit() first")
        return self.model

    def _uncertainty(self, disagreement: float) -> float:
        u_ens = _ratio(disagreement, self._disagreement_ref)
        return float(1.0 - (1.0 - u_ens) * (1.0 - self._residual_u))

    def predict(self, obs: Observation, action: Action) -> PredictedOutcome:
        model = self._require_model()
        s = self.task.state_fn(obs)
        a = self.task.from_env_action(action)
        x = self.task.features(s[None, :], a[None, :])
        mean, std = model.predict(x)
        return PredictedOutcome(
            state=tuple(float(v) for v in s + mean[0]),
            uncertainty=self._uncertainty(float(std.mean())),
            horizon_steps=1,
            horizon_ms=self.task.step_ms,
        )

    def act(self, obs: Observation) -> ActionWithMeta:
        """Plan, then describe the action that is actually executed.

        The prediction and its uncertainty are computed for the *executed* action (for a
        continuous task, the clipped elite mean, not any single sampled plan), so a logged
        prediction always equals ``predict(obs, executed_action)``. ``confidence`` is ``None``:
        this agent has no estimate of the probability of task success.

        Exception (v0.4): when the task has a ``success_fn`` (the humanoid balance task), the
        **first** action of each episode carries a ``confidence``: the fraction of imagined
        rollouts, one per ensemble member and elite plan, extended to ``confidence_horizon``
        steps by repeating each plan's last action, that ``success_fn`` accepts. It is a
        **heuristic, uncalibrated** probability of surviving: it comes from a short-horizon
        model rollout, not from fitted outcome data, and it knows nothing about shifts the model
        has not seen. Calibration metrics computed from it measure exactly that gap.
        """
        model = self._require_model()
        s = self.task.state_fn(obs)
        planned = self._plan(model, s, obs)
        confidence = None
        if self.task.success_fn is not None and self._episode_step == 0:
            confidence = self._rollout_confidence(model, s)
        self._episode_step += 1
        x = self.task.features(s[None, :], planned[None, :])
        mean, std = model.predict(x)
        uncertainty = self._uncertainty(float(std.mean()))
        escalate = self.escalate_above is not None and uncertainty > self.escalate_above
        predicted = tuple(float(v) for v in s + mean[0])
        outcome = PredictedOutcome(
            state=predicted,
            uncertainty=uncertainty,
            horizon_steps=1,
            horizon_ms=self.task.step_ms,
            payload={"observation": list(predicted)} if self.task.state_is_observation else None,
        )
        return ActionWithMeta(
            action=self.task.to_env_action(planned, obs),
            confidence=confidence,
            escalate=bool(escalate),
            world_model=WorldModelFields(outcome, uncertainty, self.adaptation_state()),
        )

    def adapt(self, transition: Transition) -> AdaptationState:
        """Update the residual monitor in every mode; update the model only when allowed.

        The monitor is bookkeeping for the uncertainty report, not learning, so it runs when
        frozen too. The model weights change only in ``online`` mode, or in ``few_shot`` mode
        for the first ``few_shot_steps`` transitions of each episode.
        """
        model = self._require_model()
        s = self.task.state_fn(transition.obs)
        a = self.task.from_env_action(transition.action)
        s2 = self.task.state_fn(transition.next_obs)
        x = self.task.features(s[None, :], a[None, :])
        mean, _ = model.predict(x)
        err = float(np.sqrt(((s + mean[0] - s2) ** 2).mean()))
        self._last_error = err
        beta = self.model_cfg.residual_ema
        self._residual_u = beta * self._residual_u + (1 - beta) * _ratio(err, self._residual_ref)
        allowed = self.mode is AdaptationMode.ONLINE or (
            self.mode is AdaptationMode.FEW_SHOT and self._episode_updates < self.few_shot_steps
        )
        if allowed:
            model.observe(x, (s2 - s)[None, :])
            self.updates += 1
            self._episode_updates += 1
        return self.adaptation_state()

    # -- planner ---------------------------------------------------------------------------
    def _plan(self, model: RidgeEnsemble, s0: FloatArray, obs: Observation) -> FloatArray:
        """CEM over action sequences. Returns the first action to execute (planner array)."""
        task, pc = self.task, self.planner_cfg
        n, h, da = pc.samples, pc.horizon, task.action_dim
        n_elite = max(1, round(n * pc.elite_fraction))
        discrete = task.n_actions is not None
        if discrete:
            assert task.n_actions is not None
            probs = np.full((h, task.n_actions), 1.0 / task.n_actions)
        else:
            mu = np.zeros((h, da))
            sigma = np.full((h, da), (task.action_high - task.action_low) / 2.0)
        best: FloatArray | None = None
        for _ in range(pc.iterations):
            if discrete:
                cum = probs.cumsum(axis=1)
                draws = self._rng.random((n, h, 1))
                acts = (draws > cum[None, :, :]).sum(axis=-1, keepdims=True).astype(np.float64)
                acts = np.minimum(acts, task.n_actions - 1)  # type: ignore[operator]
            else:
                noise = self._rng.standard_normal((n, h, da))
                acts = np.clip(mu + sigma * noise, task.action_low, task.action_high)
            states = self._rollout(model, s0, acts)
            costs = task.cost_fn(states, acts, obs)
            order = np.argsort(costs, kind="stable")
            elite = order[:n_elite]
            self._elite = acts[elite].copy()
            i = int(order[0])
            best = acts[i, 0].copy()
            if discrete:
                assert task.n_actions is not None
                onehot = np.eye(task.n_actions)[acts[elite, :, 0].astype(np.int64)]
                probs = 0.9 * onehot.mean(axis=0) + 0.1 / task.n_actions
            else:
                mu = acts[elite].mean(axis=0)
                sigma = acts[elite].std(axis=0) + 1e-3
        assert best is not None
        if not discrete:
            # Continuous: execute the elite mean (smoother than one noisy sample).
            return np.asarray(np.clip(mu[0], task.action_low, task.action_high), dtype=np.float64)
        return best

    def _rollout_confidence(self, model: RidgeEnsemble, s0: FloatArray) -> float | None:
        """Share of member-wise imagined rollouts of the elite plans that the task's
        ``success_fn`` accepts (a heuristic, uncalibrated probability; see :meth:`act`)."""
        task = self.task
        if task.success_fn is None or self._elite is None:
            return None
        plans = self._elite
        extra = max(0, self.confidence_horizon - plans.shape[1])
        if extra:
            tail = np.repeat(plans[:, -1:, :], extra, axis=1)
            plans = np.concatenate([plans, tail], axis=1)
        plans = plans[:, : self.confidence_horizon, :]
        n, h, _ = plans.shape
        ok = 0
        total = 0
        for weights in model.weights:
            states = np.empty((n, h + 1, s0.shape[0]))
            states[:, 0, :] = s0
            for t in range(h):
                x = task.features(states[:, t, :], plans[:, t, :])
                states[:, t + 1, :] = states[:, t, :] + x @ weights
            accepted = task.success_fn(states)
            ok += int(accepted.sum())
            total += n
        return ok / total if total else None

    def _rollout(self, model: RidgeEnsemble, s0: FloatArray, acts: FloatArray) -> FloatArray:
        """Imagine ``acts (N, H, da)`` from ``s0`` (ensemble mean): states ``(N, H+1, ds)``."""
        n, h, _ = acts.shape
        states = np.empty((n, h + 1, s0.shape[0]))
        states[:, 0, :] = s0
        for t in range(h):
            x = self.task.features(states[:, t, :], acts[:, t, :])
            mean, _ = model.predict(x)
            states[:, t + 1, :] = states[:, t, :] + mean
        return states


# -- convenience: build from the first observation ----------------------------------------
DEFAULT_PRETRAIN_STEPS = {"gridworld": 300, "pick-place": 300, "humanoid": 600}
"""Random-action transitions used to fit the nominal model, per task. **[VALIDATE]**."""


def _nominal_env(task: TaskSpec, obs: Observation) -> Environment:
    """A nominal (no shift, no perturbation) copy of the environment the observation came from."""
    if task.name == "gridworld":
        from provingground.envs.gridworld import GridWorld

        return GridWorld(
            {
                "size": obs["size"],
                "start": tuple(obs["position"]),
                "goal": tuple(obs["goal"]),
                "hazards": [tuple(h) for h in obs["hazards"]],
            }
        )
    if task.name == "humanoid":
        from provingground.envs.locomotion import LocomotionEnv  # needs the mujoco extra

        return LocomotionEnv({"id": "Humanoid-v5", "kwargs": dict(HUMANOID_KWARGS)})
    from provingground.envs.manipulation import PickPlaceEnv  # needs the mujoco extra

    return PickPlaceEnv()


def build_toy_agent(
    obs: Observation,
    *,
    mode: AdaptationMode | str = AdaptationMode.ONLINE,
    seed: int = 0,
    pretrain_steps: int | None = None,
    name: str = "toy-world-model",
    **kwargs: Any,
) -> ToyWorldModelAgent:
    """Pick the task from ``obs``, fit the model on a seeded nominal rollout, return the agent."""
    task = task_for_observation(obs)
    agent = ToyWorldModelAgent(task, mode=mode, seed=seed, name=name, **kwargs)
    env = _nominal_env(task, obs)
    try:
        agent.pretrain(env, pretrain_steps or DEFAULT_PRETRAIN_STEPS[task.name], seed)
    finally:
        env.close()
    return agent


class LazyToyWorldModelAgent(WorldModelAgent):
    """A toy agent that builds and pretrains itself on the first ``reset(obs)``.

    Lets a file expose ``make_agent()`` without knowing the environment up front
    (``pg run --adapter world-model``). Fitting is deterministic from ``seed``.
    """

    def __init__(
        self,
        *,
        mode: AdaptationMode | str = AdaptationMode.ONLINE,
        seed: int = 0,
        pretrain_steps: int | None = None,
        name: str = "toy-world-model",
        **kwargs: Any,
    ) -> None:
        self.name = name
        self._opts: dict[str, Any] = {
            "mode": mode,
            "seed": seed,
            "pretrain_steps": pretrain_steps,
            "name": name,
            **kwargs,
        }
        self.inner: ToyWorldModelAgent | None = None
        self._episode_seed: int | None = None

    def _agent(self) -> ToyWorldModelAgent:
        if self.inner is None:
            raise RuntimeError("reset(obs) must be called before the toy agent is used")
        return self.inner

    def set_seed(self, seed: int) -> None:
        self._episode_seed = seed
        if self.inner is not None:
            self.inner.set_seed(seed)

    def reset(self, obs: Observation) -> None:
        if self.inner is None:
            self.inner = build_toy_agent(obs, **self._opts)
        if self._episode_seed is not None:
            self.inner.set_seed(self._episode_seed)
        self.inner.reset(obs)

    def act(self, obs: Observation) -> ActionWithMeta:
        return self._agent().act(obs)

    def predict(self, obs: Observation, action: Action) -> PredictedOutcome:
        return self._agent().predict(obs, action)

    def adapt(self, transition: Transition) -> AdaptationState:
        return self._agent().adapt(transition)

    def adaptation_state(self) -> AdaptationState | None:
        return self.inner.adaptation_state() if self.inner is not None else None

    def observed_outcome(self, obs: Observation) -> Sequence[float]:
        return self._agent().observed_outcome(obs)
