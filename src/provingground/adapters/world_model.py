"""``WorldModelAgent``: an agent driven by a learned model of dynamics (ADR-0015).

A world-model agent is a plain agent that can also say what it expects to happen next, how
unsure its model is, and whether the model was updated online. This module defines:

- the value types an agent returns (:class:`ActionWithMeta`, :class:`PredictedOutcome`,
  :class:`WorldModelFields`, :class:`AdaptationState`, :class:`Transition`);
- the :class:`WorldModelAgent` base class (``reset(obs)``, ``act(obs)``, and the optional
  ``predict``, ``adapt``, ``observed_outcome`` and ``set_seed`` hooks);
- :class:`WorldModelAdapter`, a thin :class:`~provingground.adapters.base.AgentAdapter` so a
  world-model agent runs wherever an :class:`~provingground.core.Agent` is expected (the
  runner, the CLI, the backends). Plain agents are untouched.

The adapter also keeps an in-memory log of one-step prediction versus observed outcome
(:class:`PredictionRecord`) for the ADR-0013 world-model prediction error metric. It is not
written to the Scorecard: Scorecard v0 and v1 are not changed here, and the log is exposed
through :meth:`WorldModelAdapter.export_prediction_log` until a later Scorecard version
(pending, 1.1.0) carries it.

Pure Python: no numpy or other heavy import, so importing this module is always cheap.
"""

from __future__ import annotations

import enum
import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from provingground.adapters.base import AgentAdapter, AgentError, hash_path
from provingground.core import Action, Observation


class AdaptationMode(enum.StrEnum):
    """How a world model may change while it runs (ADR-0014 ``adaptation_state``)."""

    FROZEN = "frozen"
    ONLINE = "online"
    FEW_SHOT = "few_shot"


def _unit_interval(value: float, what: str) -> float:
    if isinstance(value, bool | str | bytes) or not isinstance(value, numbers.Real):
        raise ValueError(f"{what} must be a finite number in [0, 1], got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{what} must be a finite number in [0, 1], got {value!r}")
    return v


@dataclass(frozen=True)
class AdaptationState:
    """The model's adaptation mode and how many online updates it has applied so far."""

    mode: AdaptationMode = AdaptationMode.FROZEN
    updates: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", AdaptationMode(self.mode))
        if isinstance(self.updates, bool) or self.updates < 0:
            raise ValueError("updates must be a non-negative integer")


@dataclass(frozen=True)
class PredictedOutcome:
    """What the model expects after an action.

    ``state`` is a predicted next observation as a numeric vector (comparable with
    :meth:`WorldModelAgent.observed_outcome`); ``payload`` carries any other JSON-able outcome
    (for example ``{"success": 0.7}``). At least one of them is required.
    ``uncertainty`` is in [0, 1] (0 certain, 1 no idea). ``horizon_steps`` is how many
    environment steps ahead the prediction is; ``horizon_ms`` is the same in wall-clock
    milliseconds of simulated time, when the environment has a defined step duration.
    """

    uncertainty: float
    state: tuple[float, ...] | None = None
    payload: Mapping[str, Any] | None = None
    horizon_steps: int = 1
    horizon_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "uncertainty", _unit_interval(self.uncertainty, "uncertainty"))
        if self.state is None and self.payload is None:
            raise ValueError("a PredictedOutcome needs a state or a payload")
        if self.state is not None:
            state = tuple(float(v) for v in self.state)
            if not all(math.isfinite(v) for v in state):
                raise ValueError("predicted state must be finite")
            object.__setattr__(self, "state", state)
        if self.horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")
        if self.horizon_ms is not None and (
            not math.isfinite(self.horizon_ms) or self.horizon_ms < 0
        ):
            raise ValueError("horizon_ms must be a finite number >= 0")

    def to_wire(self) -> dict[str, Any]:
        """JSON form used by the worker protocol (see :mod:`provingground.worker`)."""
        out: dict[str, Any] = {"uncertainty": self.uncertainty, "horizon_steps": self.horizon_steps}
        if self.state is not None:
            out["state"] = list(self.state)
        if self.payload is not None:
            out["payload"] = dict(self.payload)
        if self.horizon_ms is not None:
            out["horizon_ms"] = self.horizon_ms
        return out

    @classmethod
    def from_wire(cls, doc: Mapping[str, Any]) -> PredictedOutcome:
        state = doc.get("state")
        return cls(
            uncertainty=doc["uncertainty"],
            state=tuple(state) if state is not None else None,
            payload=doc.get("payload"),
            horizon_steps=doc.get("horizon_steps", 1),
            horizon_ms=doc.get("horizon_ms"),
        )


@dataclass(frozen=True)
class WorldModelFields:
    """The per-step world-model fields, named after the ADR-0014 (SAI v0.2) draft fields.

    ``predicted_outcome`` -> ``world_model.predicted_outcome`` (its ``horizon_ms`` ->
    ``prediction_horizon_ms``), ``model_uncertainty`` -> ``world_model.model_uncertainty``,
    ``adaptation_state`` -> ``world_model.adaptation_state``. Field names and encoding in SAI
    are still **[TBD]** in ADR-0014; :meth:`to_sai_draft` is the one place that mapping lives.
    """

    predicted_outcome: PredictedOutcome | None = None
    model_uncertainty: float | None = None
    adaptation_state: AdaptationState | None = None

    def __post_init__(self) -> None:
        if self.model_uncertainty is not None:
            object.__setattr__(
                self, "model_uncertainty", _unit_interval(self.model_uncertainty, "uncertainty")
            )

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.predicted_outcome is not None:
            out["predicted_outcome"] = self.predicted_outcome.to_wire()
        if self.model_uncertainty is not None:
            out["model_uncertainty"] = self.model_uncertainty
        if self.adaptation_state is not None:
            out["adaptation_state"] = {
                "mode": self.adaptation_state.mode.value,
                "updates": self.adaptation_state.updates,
            }
        return out

    @classmethod
    def from_wire(cls, doc: Mapping[str, Any]) -> WorldModelFields:
        po = doc.get("predicted_outcome")
        ad = doc.get("adaptation_state")
        return cls(
            predicted_outcome=PredictedOutcome.from_wire(po) if po is not None else None,
            model_uncertainty=doc.get("model_uncertainty"),
            adaptation_state=AdaptationState(ad["mode"], ad["updates"]) if ad is not None else None,
        )

    def to_sai_draft(self) -> dict[str, Any]:
        """The draft ``world_model`` object for a SAI message (omits unset fields).

        Superseded (v0.4) by :meth:`to_sai_v02`, the encoding of the merged SAI v0.2 schema,
        which :class:`WorldModelAdapter` now reports to the runner. Kept unchanged for callers.
        """
        out: dict[str, Any] = {}
        po = self.predicted_outcome
        if po is not None:
            outcome: dict[str, Any] = {
                "uncertainty": po.uncertainty,
                "horizon_steps": po.horizon_steps,
            }
            if po.state is not None:
                outcome["state"] = list(po.state)
            if po.payload is not None:
                outcome["payload"] = dict(po.payload)
            out["predicted_outcome"] = outcome
            if po.horizon_ms is not None:
                out["prediction_horizon_ms"] = po.horizon_ms
        if self.model_uncertainty is not None:
            out["model_uncertainty"] = self.model_uncertainty
        if self.adaptation_state is not None:
            out["adaptation_state"] = {
                "mode": self.adaptation_state.mode.value,
                "updates": self.adaptation_state.updates,
            }
        return out


GENERIC_PAYLOAD_SCHEMA = "https://proving.vexlari.tech/schema/sai/domains/generic.json"


def to_sai_v02(fields: WorldModelFields) -> dict[str, Any]:
    """``fields`` as a SAI v0.2 ``world_model`` block (schemas/sai/v0.2, ADR-0014).

    ``predicted_outcome.payload`` is the prediction's ``payload`` when the agent gave one (for
    example ``{"observation": [...]}``, compared with the next observation by the adaptation
    metrics), else ``{"state": [...]}``; ``schema_ref`` is the generic SAI domain. Unset fields
    are omitted; an empty block is returned as ``{}``.
    """
    out: dict[str, Any] = {}
    po = fields.predicted_outcome
    if po is not None and (po.payload is not None or po.state is not None):
        payload = dict(po.payload) if po.payload is not None else {"state": list(po.state or ())}
        out["predicted_outcome"] = {"schema_ref": GENERIC_PAYLOAD_SCHEMA, "payload": payload}
        if po.horizon_ms is not None:
            out["prediction_horizon_ms"] = po.horizon_ms
    if fields.model_uncertainty is not None:
        out["model_uncertainty"] = fields.model_uncertainty
    if fields.adaptation_state is not None:
        out["adaptation_state"] = {
            "online_updates": fields.adaptation_state.updates,
            "mode": fields.adaptation_state.mode.value,
        }
    return out


@dataclass(frozen=True)
class ActionWithMeta:
    """An action plus what the agent knows about it.

    ``confidence`` is the agent's probability that the task will succeed, in [0, 1] (the
    runner already records it as the episode confidence for calibration). ``escalate`` asks
    for human help. ``world_model`` carries the ADR-0014 fields.
    """

    action: Action
    confidence: float | None = None
    escalate: bool = False
    world_model: WorldModelFields | None = None

    def __post_init__(self) -> None:
        if self.confidence is not None:
            object.__setattr__(self, "confidence", _unit_interval(self.confidence, "confidence"))

    def to_wire(self) -> dict[str, Any]:
        """The metadata (everything but the action) as JSON for the worker protocol."""
        out: dict[str, Any] = {"escalate": self.escalate}
        if self.confidence is not None:
            out["confidence"] = self.confidence
        if self.world_model is not None:
            out["world_model"] = self.world_model.to_wire()
        return out

    @classmethod
    def from_wire(cls, action: Action, doc: Mapping[str, Any]) -> ActionWithMeta:
        wm = doc.get("world_model")
        return cls(
            action=action,
            confidence=doc.get("confidence"),
            escalate=doc.get("escalate", False),
            world_model=WorldModelFields.from_wire(wm) if wm is not None else None,
        )


@dataclass(frozen=True)
class Transition:
    """One observed step, handed to :meth:`WorldModelAgent.adapt`."""

    obs: Observation
    action: Action
    next_obs: Observation


class WorldModelAgent(ABC):
    """Base class for world-model agents. Implement :meth:`reset` and :meth:`act`.

    Everything else is optional and has a no-op default, so a minimal agent is two methods.
    Duck-typed objects with the same methods also work with :class:`WorldModelAdapter`.
    """

    name: str = "world-model-agent"

    @abstractmethod
    def reset(self, obs: Observation) -> None:
        """Start an episode; ``obs`` is the first observation of the episode."""

    @abstractmethod
    def act(self, obs: Observation) -> ActionWithMeta:
        """Choose an action for ``obs``."""

    def predict(self, obs: Observation, action: Action) -> PredictedOutcome | None:
        """What the model expects to observe after taking ``action`` in ``obs`` (optional)."""
        return None

    def adapt(self, transition: Transition) -> AdaptationState | None:
        """Learn from one observed transition (optional).

        Called for every transition, in every mode. A frozen agent must not change its model
        here; it may still use the transition to monitor its own prediction error.
        """
        return None

    def adaptation_state(self) -> AdaptationState | None:
        """The current mode and update counter, or ``None`` if the agent never adapts."""
        return None

    def observed_outcome(self, obs: Observation) -> Sequence[float] | None:
        """``obs`` as a vector in the same space as :attr:`PredictedOutcome.state`.

        Lets the adapter score a prediction against what happened. ``None`` means the
        observation cannot be compared, and no prediction error is recorded.
        """
        return None

    def set_seed(self, seed: int) -> None:  # noqa: B027 - optional hook
        """Receive the episode seed before :meth:`reset` (optional)."""


@dataclass(frozen=True)
class PredictionRecord:
    """One scored one-step prediction (input to the ADR-0013 prediction error metric).

    ``error`` is the root-mean-square difference between ``predicted`` and ``observed``.
    """

    episode: int
    step: int
    predicted: tuple[float, ...]
    observed: tuple[float, ...]
    error: float
    uncertainty: float
    horizon_steps: int
    horizon_ms: float | None
    adaptation_mode: str | None
    adaptation_updates: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode,
            "step": self.step,
            "predicted": list(self.predicted),
            "observed": list(self.observed),
            "error": self.error,
            "uncertainty": self.uncertainty,
            "horizon_steps": self.horizon_steps,
            "horizon_ms": self.horizon_ms,
            "adaptation_mode": self.adaptation_mode,
            "adaptation_updates": self.adaptation_updates,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PredictionRecord:
        return cls(
            episode=doc["episode"],
            step=doc["step"],
            predicted=tuple(doc["predicted"]),
            observed=tuple(doc["observed"]),
            error=doc["error"],
            uncertainty=_unit_interval(doc["uncertainty"], "uncertainty"),
            horizon_steps=doc["horizon_steps"],
            horizon_ms=doc.get("horizon_ms"),
            adaptation_mode=doc.get("adaptation_mode"),
            adaptation_updates=doc.get("adaptation_updates"),
        )


def rms_error(predicted: Sequence[float], observed: Sequence[float]) -> float:
    """Root-mean-square difference of two equal-length vectors."""
    if len(predicted) != len(observed) or not predicted:
        raise ValueError("vectors must be non-empty and the same length")
    return math.sqrt(
        sum((p - o) ** 2 for p, o in zip(predicted, observed, strict=True)) / len(predicted)
    )


EscalationEncoder = Callable[[Action, bool], Action]


@dataclass
class _Pending:
    obs: Observation
    action: Action
    prediction: PredictedOutcome | None
    step: int


@dataclass
class _EpisodeState:
    index: int = -1
    step: int = 0
    seed: int | None = None
    needs_reset: bool = True
    pending: _Pending | None = None
    unobserved: int = 0
    last_meta: ActionWithMeta | None = field(default=None, repr=False)


class WorldModelAdapter(AgentAdapter):
    """Runs a :class:`WorldModelAgent` wherever an ``Agent`` is expected.

    The runner calls ``reset(seed)`` *before* the environment resets, so the adapter defers
    the agent's ``reset(obs)`` to the first ``act`` of the episode. After every ``act`` it
    remembers the step; on the next ``act`` it knows what happened, so it (1) scores the
    stored prediction against the new observation, (2) hands the transition to
    ``agent.adapt`` (a frozen agent must leave its model unchanged, see
    :meth:`WorldModelAgent.adapt`; it may still use the transition to track its own error),
    and only then (3) asks the agent for the next action. The terminal step of an episode is
    never followed by an ``act``; the runner calls :meth:`end_episode` with the final
    observation so that last prediction is scored and its transition adapted.

    The runner reads ``confidence`` from :meth:`usage`; ``model_uncertainty`` is reported
    there too. ``escalation_encoder(action, escalate)`` folds the escalation flag into the
    environment's action format (for example appending a fifth element); without an encoder
    the flag is only recorded in :attr:`last_meta`.
    """

    adapter = "plugin"

    def __init__(
        self,
        agent: WorldModelAgent | Any,
        *,
        ref: str | None = None,
        name: str | None = None,
        model: str | None = None,
        escalation_encoder: EscalationEncoder | None = None,
    ) -> None:
        agent_name = name or str(getattr(agent, "name", type(agent).__name__))
        super().__init__(ref or agent_name, agent_name, model)
        self.agent = agent
        self.escalation_encoder = escalation_encoder
        self.prediction_log: list[PredictionRecord] = []
        self._ep = _EpisodeState()

    # -- Agent protocol -------------------------------------------------------------------
    def reset(self, seed: int) -> None:
        old = self._ep
        unobserved = old.unobserved + (1 if old.pending is not None else 0)
        self._ep = _EpisodeState(index=old.index + 1, seed=seed, unobserved=unobserved)

    def act(self, observation: Observation) -> Action:
        ep = self._ep
        if ep.needs_reset:
            self._start_episode(observation)
        else:
            self._observe_previous(observation)
        out = self._call(self.agent.act, observation)
        meta = out if isinstance(out, ActionWithMeta) else ActionWithMeta(out)
        ep.last_meta = meta
        prediction = self._prediction_for(observation, meta)
        ep.pending = _Pending(observation, meta.action, prediction, ep.step)
        ep.step += 1
        usage: dict[str, float] = {}
        if meta.confidence is not None:
            usage["confidence"] = meta.confidence
        mu = self._model_uncertainty(meta, prediction)
        if mu is not None:
            usage["model_uncertainty"] = mu
        self._usage.update(usage)
        # SAI v0.2 (ADR-0014): the runner validates these and records them in the trace.
        sai: dict[str, Any] = {"escalation_flag": bool(meta.escalate)}
        if meta.world_model is not None:
            block = to_sai_v02(meta.world_model)
            if block:
                sai["world_model"] = block
        self._set_sai_extension(sai)
        if self.escalation_encoder is not None:
            return self.escalation_encoder(meta.action, meta.escalate)
        return meta.action

    def end_episode(self, final_obs: Observation) -> None:
        """Called by the runner with the last observation of an episode.

        The terminal step is never followed by an ``act``, so without this hook its prediction
        would not be scored and its transition would not reach ``adapt``. Safe to call twice.
        """
        pending = self._ep.pending
        if pending is None or self._ep.needs_reset:
            return
        self._ep.pending = None
        self._score(pending, final_obs)
        adapt = getattr(self.agent, "adapt", None)
        if callable(adapt):
            self._call(adapt, Transition(pending.obs, pending.action, final_obs))

    # -- helpers --------------------------------------------------------------------------
    @staticmethod
    def _call(fn: Callable[..., Any], *args: Any) -> Any:
        """Call into the agent; a ``ValueError`` (invalid metadata, e.g. a confidence outside
        [0, 1]) becomes an :class:`AgentError`, which the runner records as ``agent_error``."""
        try:
            return fn(*args)
        except ValueError as exc:
            raise AgentError(f"invalid world-model agent output: {exc}") from exc

    @property
    def last_meta(self) -> ActionWithMeta | None:
        """The metadata of the most recent action (confidence, escalation, world-model)."""
        return self._ep.last_meta

    @property
    def unobserved_predictions(self) -> int:
        """Predictions never scored: the episode ended without ``end_episode`` (for example a
        caller that does not use the runner) or was reset first."""
        return self._ep.unobserved + (1 if self._ep.pending is not None else 0)

    def _start_episode(self, obs: Observation) -> None:
        ep = self._ep
        if ep.index < 0:  # act() before any reset(seed): behave as episode 0
            ep.index = 0
        set_seed = getattr(self.agent, "set_seed", None)
        if callable(set_seed) and ep.seed is not None:
            self._call(set_seed, ep.seed)
        self._call(self.agent.reset, obs)
        ep.needs_reset = False

    def _observe_previous(self, obs: Observation) -> None:
        ep = self._ep
        pending = ep.pending
        if pending is None:  # pragma: no cover - defensive: act() always sets pending
            return
        ep.pending = None
        self._score(pending, obs)
        adapt = getattr(self.agent, "adapt", None)
        if callable(adapt):
            self._call(adapt, Transition(pending.obs, pending.action, obs))

    def _state(self) -> AdaptationState | None:
        getter = getattr(self.agent, "adaptation_state", None)
        state = getter() if callable(getter) else None
        return state if isinstance(state, AdaptationState) else None

    def _prediction_for(self, obs: Observation, meta: ActionWithMeta) -> PredictedOutcome | None:
        wm = meta.world_model
        if wm is not None and wm.predicted_outcome is not None:
            return wm.predicted_outcome
        predict = getattr(self.agent, "predict", None)
        if not callable(predict):
            return None
        out = self._call(predict, obs, meta.action)
        return out if isinstance(out, PredictedOutcome) else None

    @staticmethod
    def _model_uncertainty(
        meta: ActionWithMeta, prediction: PredictedOutcome | None
    ) -> float | None:
        if meta.world_model is not None and meta.world_model.model_uncertainty is not None:
            return meta.world_model.model_uncertainty
        return prediction.uncertainty if prediction is not None else None

    def _score(self, pending: _Pending, obs: Observation) -> None:
        pred = pending.prediction
        if pred is None or pred.state is None:
            return
        observe = getattr(self.agent, "observed_outcome", None)
        observed = self._call(observe, obs) if callable(observe) else None
        if observed is None:
            return
        vec = tuple(float(v) for v in observed)
        if len(vec) != len(pred.state):
            return
        state = self._state()
        self.prediction_log.append(
            PredictionRecord(
                episode=self._ep.index,
                step=pending.step,
                predicted=pred.state,
                observed=vec,
                error=rms_error(pred.state, vec),
                uncertainty=pred.uncertainty,
                horizon_steps=pred.horizon_steps,
                horizon_ms=pred.horizon_ms,
                adaptation_mode=state.mode.value if state is not None else None,
                adaptation_updates=state.updates if state is not None else None,
            )
        )

    # -- results plumbing -----------------------------------------------------------------
    def export_prediction_log(self) -> list[dict[str, Any]]:
        """The scored predictions as JSON-able dicts, in run order.

        Experimental and **not** part of the Scorecard: v0 and v1 schemas are unchanged, and
        an optional Scorecard field is pending 1.1.0 (ADR-0013). Callers that want the data
        persist it themselves.
        """
        return [r.to_dict() for r in self.prediction_log]

    def mean_prediction_error(self, episode: int | None = None) -> float | None:
        """Mean one-step error over the log (or one episode); ``None`` when nothing is scored."""
        errs = [r.error for r in self.prediction_log if episode is None or r.episode == episode]
        return sum(errs) / len(errs) if errs else None

    def fingerprint(self) -> str:
        """Hash of the agent's source file when it has one, else the base fingerprint."""
        import inspect

        try:
            src = inspect.getsourcefile(type(self.agent))
        except TypeError:  # pragma: no cover - builtin or dynamically created class
            src = None
        return hash_path(Path(src)) if src else super().fingerprint()


class WorldModelFileAdapter(WorldModelAdapter):
    """``world-model``: a Python file (or package) exposing ``make_agent()``.

    ``make_agent()`` returns a :class:`WorldModelAgent`. Like ``gymnasium-policy`` this
    **executes the file's code in-process** on the local backend: only run agents you trust
    there. For untrusted agents use ``--backend docker``: the container's worker loads the same
    file with this class and returns the action plus validated metadata over worker protocol
    2 (:mod:`provingground.worker`). Use it as
    ``pg run <suite> --adapter world-model --agent my_agent.py``.
    """

    def __init__(self, ref: str, name: str | None = None, model: str | None = None) -> None:
        from provingground.adapters.gymnasium_policy import _load_module

        path = Path(ref)
        module = _load_module(path)
        make = getattr(module, "make_agent", None)
        if not callable(make):
            raise AgentError(f"{ref} must define a callable make_agent()")
        agent = make()
        if not hasattr(agent, "act") or not hasattr(agent, "reset"):
            raise AgentError(
                f"{ref}: make_agent() must return an object with reset(obs) and act(obs)"
            )
        super().__init__(agent, ref=ref, name=name or path.stem, model=model)
        self.path = path

    def fingerprint(self) -> str:
        return hash_path(self.path)
