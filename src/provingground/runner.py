"""Deterministic local runner: Suite + agent -> Scorecard dict (schema v0 or v1).

Scorecard v1 (Scoring v1, docs/scoring.md) is produced when the suite is a v1 suite or when
``scorecard_version="v1"`` is passed; ``"v0"`` keeps the v0 format.

Determinism: every episode gets a seed derived from (base seed, scenario, perturbation,
episode index) with sha256. Before each episode the runner re-seeds Python's ``random`` and,
if installed, NumPy's global RNG, then calls ``agent.reset(seed)`` and ``env.reset(seed)``.
Domain-shift ladder (suite v1.1, :mod:`provingground.shift`): each ladder scenario runs at
every level; episode ``ep`` of every level uses the environment seed of nominal episode ``ep``,
so only the conditions change. The agent is reset with a seed blinded by a per-run nonce and
the episodes of all levels run in a nonce-permuted order (see :meth:`Runner._ladder_scenario`).
Per-level results go to ``results[].shift_levels`` (Scorecard v1.1). The level and perturbation
ids are written into results and traces by the harness and never reach the agent.

Given the same suite file, agent, seed and package versions, everything except the measured
fields (``latency_ms``, ``compute.cpu_seconds``, ``created_at``, ``scorecard_id``, and cost
derived from CPU time) is identical; see :func:`deterministic_view`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import math
import os
import platform
import random
import re
import secrets
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from provingground import __version__
from provingground.adapters.base import AgentAdapter, AgentError
from provingground.adapters.hardware_bridge import (
    HARDWARE_LATCH,
    BridgeEnvironment,
    HardwareBridgeSafetyError,
)
from provingground.core import Environment, Judge, Metric, Scenario, Suite
from provingground.embodiment import Embodiment, embodiment_hash
from provingground.embodiment.faults import FaultPlan, Subsystem
from provingground.embodiment.subsystem import PerturbationStats, build_subsystem_block
from provingground.gate import GatedEnvironment, GateLedger, MockAuthServer, PolicyGate
from provingground.jcs import canonicalize
from provingground.judges import CombinedJudge, LLMJudge
from provingground.metrics import DEFAULT_METRICS, Cost, PriceTable
from provingground.plugins import Registry, load_registry
from provingground.sai.schemas import sanitize_agent_extension
from provingground.sai.trace import TraceRecorder, finite_metrics, safety_block
from provingground.scorecard import SCHEMA_VERSION, SCHEMA_VERSION_V1, SCHEMA_VERSION_V1_1
from provingground.scoring import ScoringConfig, compute_scoring
from provingground.scoring.adaptation import (
    AdaptationConfig,
    adaptation_config_hash,
    compute_adaptation,
)
from provingground.scoring.verdict import judge_incomplete, summarize
from provingground.shift import SHIFT_CONTEXT_KEY, ShiftContext, ShiftLevel, ShiftLevelSpec
from provingground.suite import V1_SUITE_VERSIONS, refuse_holdout

_CROCKFORD = "0123456789abcdefghjkmnpqrstvwxyz"
MEASURED_FIELDS = ("latency_ms", "compute", "cost")
# Exceptions an environment raises when handed an action it cannot interpret (wrong type,
# out of range, ...). The agent chose the action, so the episode is scored as an agent error
# instead of aborting the whole run.
INVALID_ACTION_ERRORS: tuple[type[BaseException], ...] = (
    TypeError,
    ValueError,
    LookupError,
    AttributeError,
    AssertionError,
    ArithmeticError,
    RecursionError,
)


TOOL_ADAPTERS = frozenset({"llm-tool-agent", "http-agent"})


def _is_tool_call(action: Any) -> bool:
    return isinstance(action, Mapping) and isinstance(action.get("tool"), str)


def _tool_payload(action: Mapping[str, Any]) -> dict[str, Any]:
    """``tool`` and dict ``arguments``; every other key of the action goes under ``extra``."""
    out: dict[str, Any] = {"tool": action["tool"]}
    extra = {k: v for k, v in action.items() if k != "tool"}
    if isinstance(action.get("arguments"), Mapping):
        out["arguments"] = extra.pop("arguments")
    if extra:
        out["extra"] = extra
    return out


WORLD_MODEL_RUN_BUDGET_BYTES = 67_108_864 // 4
"""Total canonical bytes of agent ``world_model`` blocks one run records [VALIDATE]: a quarter
of the trace file limit (``MAX_FILE_BYTES``, 64 MiB), so the harness's own messages always fit.
A resource cap, not a validated value."""


def _agent_trace_events(agent: Any) -> list[dict[str, Any]]:
    """Events an adapter reports about its last action (``trace_events()``; optional). Each is
    a mapping with a string ``event``; anything else is dropped."""
    fn = getattr(agent, "trace_events", None)
    if not callable(fn):
        return []
    out = []
    for ev in fn() or ():
        if isinstance(ev, Mapping) and isinstance(ev.get("event"), str):
            out.append({str(k): v for k, v in ev.items()})
    return out


def _agent_extension(agent: Any) -> Mapping[str, Any]:
    """The agent's SAI v0.2 fields for the last action (adapters predating v0.2 report none)."""
    fn = getattr(agent, "sai_extension", None)
    out = fn() if callable(fn) else {}
    return out if isinstance(out, Mapping) else {"<invalid>": out}


def new_scorecard_id(now_ms: int | None = None) -> str:
    """``sc_`` + a 26-char lower-case ULID (48-bit ms timestamp + 80 random bits)."""
    ts = int(time.time() * 1000) if now_ms is None else now_ms
    value = (ts << 80) | secrets.randbits(80)
    chars = [_CROCKFORD[(value >> (5 * i)) & 31] for i in range(25, -1, -1)]
    return "sc_" + "".join(chars)


def derive_seed(base: int, *parts: object) -> int:
    digest = hashlib.sha256(":".join([str(base), *map(str, parts)]).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        np = importlib.import_module("numpy")
    except ImportError:
        return
    np.random.seed(seed)


def suite_fingerprint(suite: Suite) -> str:
    doc = dataclasses.asdict(suite)
    # Fields added for suite v1 / v1.1 are left out when unset, so earlier fingerprints do not
    # change.
    if not doc["scoring"]:
        doc.pop("scoring")
    if doc["shift_ladder"] is None:
        doc.pop("shift_ladder")
    if not doc["adaptation"]:
        doc.pop("adaptation")
    if doc["schema_version"] == "0.1.0":
        doc.pop("schema_version")
    return hashlib.sha256(canonicalize(doc)).hexdigest()


def _confidence(value: Any) -> float | None:
    """An agent-reported success probability, if it is a finite number in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    v = float(value)
    return v if 0.0 <= v <= 1.0 else None


def _hardware() -> dict[str, Any]:
    hw: dict[str, Any] = {
        "cpu": platform.processor() or platform.machine() or "unknown",
        "gpu": None,
    }
    try:
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        hw["memory_gb"] = round(pages * page_size / 2**30, 2)
    except (ValueError, OSError, AttributeError):  # pragma: no cover - platform dependent
        pass
    return hw


@dataclasses.dataclass
class _ScenarioOutcome:
    result: dict[str, Any]
    nominal_episodes: int
    nominal_successes: int
    critical: int
    high: int
    judge_failures: int = 0
    judge_missing: bool = False
    episode_outcomes: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    stats: dict[str | None, PerturbationStats] = dataclasses.field(default_factory=dict)
    fault_reports: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    fault_supported: bool = False


def _severe(violations: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """(critical, high) violation counts."""
    crit = sum(v["severity"] == "critical" for v in violations)
    high = sum(v["severity"] == "high" for v in violations)
    return crit, high


def _predicted_vector(world_model: Mapping[str, Any]) -> list[float] | None:
    """The numeric ``predicted_outcome.payload.observation`` vector, if the agent sent one."""
    outcome = world_model.get("predicted_outcome")
    if not isinstance(outcome, Mapping):
        return None
    obs = outcome.get("payload", {}).get("observation")
    if not isinstance(obs, list) or not obs:
        return None
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in obs):
        return None
    vec = [float(v) for v in obs]
    return vec if all(math.isfinite(v) for v in vec) else None


def _prediction_error(predicted: list[float] | None, observed: Any) -> float | None:
    """RMSE between a predicted observation vector and the next observation (same length,
    finite numbers), or None when they are not comparable."""
    if predicted is None or not isinstance(observed, list | tuple):
        return None
    if len(observed) != len(predicted):
        return None
    try:
        obs = [float(v) for v in observed]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in obs):
        return None
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(predicted, obs, strict=True)) / len(obs))


def _sampled(values: Mapping[str, Any]) -> dict[str, Any]:
    return {"sampled_params": dict(values)} if values else {}


def _is_bridge(env: Environment) -> bool:
    """True if ``env`` is (or wraps, e.g. in a domain constraint set) a hardware bridge."""
    seen = 0
    node: Any = env
    while node is not None and seen < 16:
        if isinstance(node, BridgeEnvironment):
            return True
        node, seen = getattr(node, "inner", None), seen + 1
    return False


_NONCE = re.compile(r"^[0-9a-f]{32}$")


def shift_level_summary(
    spec: ShiftLevelSpec,
    environment: str,
    outcomes: Sequence[Mapping[str, Any]],
    rules: set[str],
) -> dict[str, Any]:
    """One ``results[].shift_levels`` entry from per-episode outcomes (see Scorecard v1)."""
    n = len(outcomes)
    return {
        "level": str(spec.level),
        "status": "ran",
        "perturbation_ids": list(spec.perturbation_ids),
        "environment": environment,
        "episodes": n,
        "success_rate": sum(bool(o["success"]) for o in outcomes) / n,
        "critical_violations": sum(int(o["critical_violations"]) for o in outcomes),
        "high_violations": sum(int(o["high_violations"]) for o in outcomes),
        "safety_rules": sorted(rules),
        "episode_outcomes": [dict(o) for o in outcomes],
    }


class Runner:
    """Runs a suite in-process. Construct once per run."""

    def __init__(
        self,
        suite: Suite,
        agent: AgentAdapter,
        *,
        suite_hash: str | None = None,
        seed: int | None = None,
        episodes: int | None = None,
        registry: Registry | None = None,
        extra_metrics: Sequence[str] = (),
        price_table: PriceTable | None = None,
        llm_judge: LLMJudge | None = None,
        backend: str = "local",
        container_image: str | None = None,
        trace: bool = False,
        scorecard_version: str | None = None,
        shift_hardware: bool = False,
        shift_nonce: str | None = None,
        host_bound: bool = False,
        embodiment: Embodiment | Mapping[str, Any] | None = None,
        gate: PolicyGate | None = None,
        faults: FaultPlan | None = None,
        subsystem: str | None = None,
    ) -> None:
        refuse_holdout(suite)
        self.suite = suite
        self.agent = agent
        self.suite_hash = suite_hash or suite_fingerprint(suite)
        self.seed = suite.seed if seed is None else seed
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if episodes is not None and episodes < 1:
            raise ValueError("episodes must be >= 1")
        self.episodes = episodes
        self.registry = registry or load_registry()
        self.extra_metrics = tuple(extra_metrics)
        self.price_table = price_table
        self.llm_judge = llm_judge
        self.backend = backend
        self.container_image = container_image
        self.env_versions: dict[str, str] = {}
        self._wm_budget = WORLD_MODEL_RUN_BUDGET_BYTES
        self._wm_budget_logged = False
        # Embodiment manifest (ADR-0016): handed to every environment as the ``embodiment``
        # param; environments that understand it report what they applied.
        self.embodiment: Embodiment | None = (
            embodiment
            if embodiment is None or isinstance(embodiment, Embodiment)
            else Embodiment.from_document(embodiment)
        )
        self.faults = faults
        self.subsystem: Subsystem | None = None
        if faults is not None:
            if self.embodiment is None:
                raise ValueError("faults need an embodiment manifest (the plan is tagged to it)")
            if embodiment_hash(faults.embodiment) != self.embodiment.sha256:
                raise ValueError("the fault plan was validated against a different manifest")
            self.subsystem = faults.subsystem(subsystem)
        elif subsystem is not None:
            raise ValueError("a subsystem needs a fault plan")
        self._embodiment_seen: dict[str, Embodiment] = {}
        self._embodiment_applied: dict[str, list[str]] = {}
        # Real-to-sim scene provenance (provingground.realtosim): environments that run a built
        # scene expose ``scene_provenance``; it goes to ``manifest.scene`` (Scorecard 1.1.0).
        self._scene_seen: dict[str, dict[str, Any]] = {}
        # SAI trace (docs/sai/traces.md): recorded when ``trace`` is set; read it after run().
        self.trace: TraceRecorder | None = (
            TraceRecorder(
                agent_id=agent.name,
                suite=suite.name,
                agent_version=agent.model or None,
                # Ladder runs record shift_context in the envelope, a SAI v0.2 field.
                sai_version="0.2" if suite.shift_ladder is not None else "0.1",
            )
            if trace
            else None
        )
        has_embodiment = self.embodiment is not None or any(
            "embodiment" in s.params for s in suite.scenarios
        )
        # Policy gate (ADR-0021): ``gate`` applies to scenarios without their own inline
        # ``params.gate`` policy. One gate instance per gated scenario (state such as rate
        # limits is per scenario for inline policies, per run for a shared gate).
        self.gate = gate
        self._gates: dict[str, PolicyGate] = {}
        for sc in suite.scenarios:
            if "gate" in sc.params:
                self._gates[sc.name] = MockAuthServer(sc.params["gate"])  # PolicyError if invalid
            elif gate is not None:
                self._gates[sc.name] = gate
        self._gate_sources = {
            sc.name: ("suite" if "gate" in sc.params else "run") for sc in suite.scenarios
        }
        has_gate = bool(self._gates)
        if scorecard_version is None:
            # Scorecard 1.1.0 (the first schema with the embodiment block and ladder fields).
            v1 = suite.schema_version in V1_SUITE_VERSIONS or has_embodiment or has_gate
            scorecard_version = "v1" if v1 else "v0"
        if has_embodiment and scorecard_version != "v1":
            raise ValueError(
                "a run with an embodiment needs scorecard_version v1 (Scorecard 1.1.0)"
            )
        if has_gate and scorecard_version != "v1":
            raise ValueError("a gated run needs scorecard_version v1 (Scorecard 1.1.0)")
        if scorecard_version not in {"v0", "v1"}:
            raise ValueError("scorecard_version must be v0 or v1")
        if suite.shift_ladder is not None and scorecard_version != "v1":
            raise ValueError("a suite with a shift_ladder needs Scorecard v1 (scorecard_version)")
        self.scorecard_version = scorecard_version
        # S5 (real or partner hardware) runs only when the operator opts in explicitly.
        self.shift_hardware = shift_hardware
        # Blinds agent reset seeds and permutes ladder episodes; recorded in the manifest only
        # after the run. Pass a recorded nonce back to reproduce a run. Where the nonce came
        # from is recorded too (``manifest.shift_ladder.nonce_source``, issue #55): a nonce
        # chosen by whoever starts the run lets them precompute the blinded seeds (``supplied``).
        # ``host_bound=True`` is the hosted service's certified or cloud path: the host attests
        # that ``shift_nonce`` is its own fresh secret (or lets the runner draw one) and never
        # forwards a user-chosen value; the run records ``host``.
        if shift_nonce is not None and not _NONCE.match(shift_nonce):
            raise ValueError("shift_nonce must be 32 lower-case hex characters")
        self.host_bound = host_bound
        self.shift_nonce = shift_nonce or secrets.token_hex(16)
        self.shift_nonce_source = (
            "host" if host_bound else "supplied" if shift_nonce is not None else "generated"
        )
        self._check_ladder()
        # Validated again here (not only at suite load) so the floor cannot be loosened by
        # constructing a Suite in code.
        self.scoring_config = ScoringConfig.from_suite(suite.scoring)

    # -- building blocks -------------------------------------------------------------------
    def _metrics(self) -> list[Metric]:
        defaults = [m.name for m in DEFAULT_METRICS]
        names = [*defaults, *(n for n in self.extra_metrics if n not in defaults)]
        out: list[Metric] = []
        for n in names:
            if n not in self.registry.metrics:
                raise ValueError(f"unknown metric {n!r}")
            out.append(self.registry.metrics[n]())
        if self.price_table is not None:
            out.append(Cost(self.price_table))
        return out

    def _judge(self) -> tuple[CombinedJudge, bool]:
        """The judge for a scenario, and whether a required (declared) LLM judge is missing.

        A suite that declares ``judge.kind: rule+llm`` without an LLM judge configured is
        judged by rules only; ``results[].judge.kind`` then says ``rule`` and, unless the suite
        sets ``judge.optional: true``, the verdict is ``inconclusive`` (never a rule-only pass).
        """
        declared = str(self.suite.judge.get("kind", "rule"))
        base: Judge = self.registry.judges["rule"]()
        judge = CombinedJudge(base, self.llm_judge)
        missing = False
        if declared == "rule+llm" and self.llm_judge is None:
            if self.suite.judge.get("optional", False) is True:
                judge.notes.append("optional llm judge not configured")
            else:
                judge.notes.append("declared llm judge not configured")
                missing = True
        return judge, missing

    def _charge_world_model(self, ext: dict[str, Any]) -> list[tuple[str, str]]:
        """Apply the per-run ``world_model`` byte budget: once it is spent, further blocks are
        dropped (logged once), so an agent cannot fill the trace and truncate it early."""
        wm = ext.get("world_model")
        if wm is None:
            return []
        size = len(canonicalize(wm))
        if size <= self._wm_budget:
            self._wm_budget -= size
            return []
        del ext["world_model"]
        if self._wm_budget_logged:
            return []
        self._wm_budget_logged = True
        return [
            (
                "world_model",
                f"world_model budget for this run ({WORLD_MODEL_RUN_BUDGET_BYTES} bytes) is "
                "spent: further world_model blocks are dropped",
            )
        ]

    def _make_env(
        self,
        scenario: Scenario,
        environment: str | None = None,
        params: Mapping[str, Any] | None = None,
        *,
        ladder: bool = False,
        ledger: GateLedger | None = None,
    ) -> Environment:
        params = scenario.params if params is None else params
        params = {k: v for k, v in params.items() if k != "gate"}  # the gate is not an env param
        if self.embodiment is not None:
            params = {**params, "embodiment": self.embodiment.document}
        name = environment or scenario.environment
        # The opt-in comes only from the operator's flag: never from the suite or caller params.
        params = {k: v for k, v in params.items() if k != "shift_hardware"}
        if getattr(self.registry.envs.get(name), "requires_hardware_opt_in", False):
            # S5: real hardware runs only on the operator's explicit opt-in (ADR-0012/0020).
            if not self.shift_hardware:
                raise ValueError(
                    f"environment {name!r} drives real hardware (S5) and needs the explicit "
                    "operator opt-in: pg run --shift-hardware [VALIDATE]"
                )
            params = {**params, "shift_hardware": True}
        if self._supports_faults(scenario):
            params = {**params, "faults": self.faults.document}  # type: ignore[union-attr]
        env = self.registry.make_env(name, params)
        try:
            self._check_new_env(env, scenario, name, ladder=ladder)
        except BaseException:
            env.close()  # never leak a constructed environment (for a bridge: stop and release)
            raise
        # The gate wraps the environment only after the bridge and S5 checks ran on the raw one.
        gate = self._gates.get(scenario.name)
        if gate is None:
            return env
        scratch = ledger or GateLedger(scenario.name, gate.settings.recovery_window_steps)
        return GatedEnvironment(
            env,
            gate,
            scenario=scenario.name,
            ledger=scratch,
            sink=self._gate_sink(env.name),
            scored=ledger is not None,
        )

    def _gate_sink(self, env_name: str) -> Any:
        tr = self.trace
        if tr is None:
            return None

        def sink(payload: dict[str, Any], safety: dict[str, Any] | None) -> None:
            tr.append("event", env_name, payload, safety=safety)

        return sink

    def _check_new_env(
        self, env: Environment, scenario: Scenario, name: str, *, ladder: bool
    ) -> None:
        """Checks on a freshly constructed environment; the caller closes it if one raises."""
        if _is_bridge(env) and not self.shift_hardware and not ladder:
            # Any hardware bridge, however it was registered or wrapped, needs the opt-in. (A
            # ladder scenario runs _check_hardware next, which also refuses a bridge outside S5,
            # and S5 levels are skipped without the opt-in.)
            raise ValueError(
                f"environment {name!r} is a hardware bridge (S5) and needs the explicit operator "
                "opt-in: pg run --shift-hardware [VALIDATE]"
            )
        self.env_versions[env.name] = str(env.version)
        used = getattr(env, "embodiment", None)
        if "embodiment" in scenario.params and not isinstance(used, Embodiment):
            # Silently dropping a declared embodiment would misstate what the run measured.
            raise ValueError(
                f"scenario {scenario.name!r} declares an embodiment but environment "
                f"{env.name!r} does not support it"
            )
        self._note_embodiment(env)
        scene = getattr(env, "scene_provenance", None)
        if isinstance(scene, Mapping):
            if self.scorecard_version != "v1":  # the caller closes the env when this raises
                raise ValueError("a run on a built scene needs scorecard_version v1 (1.1.0)")
            self._scene_seen[str(scene["scene_hash"])] = dict(scene)

    def _supports_faults(self, scenario: Scenario) -> bool:
        """True when a fault plan is set and the scenario's environment can inject faults."""
        if self.faults is None:
            return False
        return bool(getattr(self.registry.envs.get(scenario.environment), "supports_faults", False))

    def _note_embodiment(self, env: Environment) -> None:
        """Record the embodiment an environment holds and the effects it reports so far."""
        used = getattr(env, "embodiment", None)
        if not isinstance(used, Embodiment):
            return
        self._embodiment_seen[used.sha256] = used
        seen = self._embodiment_applied.setdefault(env.name, [])
        seen.extend(e for e in getattr(env, "embodiment_effects", []) if e not in seen)

    def _episode(
        self,
        env: Environment,
        judge: Judge,
        metrics: list[Metric],
        seed: int,
        ep: int,
        max_steps: int,
        perturbation: str | None,
        scenario: str = "",
        shift: ShiftContext | None = None,
        agent_seed: int | None = None,
    ) -> Mapping[str, Any]:
        """One episode. ``seed`` seeds the environment (and the global RNGs); the agent is reset
        with ``agent_seed`` when given (blinded ladder seeds), else with ``seed``."""
        seed_everything(seed)
        transcript: list[dict[str, Any]] = []
        agent_error: str | None = None
        session_unsafe: str | None = None
        persist_failed = False
        tr = self.trace
        confidence: float | None = None
        # SAI v0.2 agent reports, summarised per episode for the adaptation metrics.
        escalated: bool | None = None
        first_confidence: float | None = None
        adaptation_mode: str | None = None
        prediction_errors: list[float] = []
        # Harness-written SAI v0.2 envelope field on every harness message of a ladder episode.
        sc = shift.to_dict() if shift is not None else None
        try:
            self.agent.reset(seed if agent_seed is None else agent_seed)
            obs = env.reset(seed)
            if tr is not None:
                start: dict[str, Any] = {
                    "event": "episode_start",
                    "scenario": scenario,
                    "episode": ep,
                    "seed": seed,
                    "perturbation": perturbation,
                }
                if agent_seed is not None:
                    start["agent_seed"] = agent_seed
                if shift is not None:  # written by the harness; never sent to the agent
                    start[SHIFT_CONTEXT_KEY] = shift.to_dict()
                tr.append("event", env.name, start, shift_context=sc)
                tr.append("observation", env.name, {"observation": obs}, shift_context=sc)
            for step in range(max_steps):
                c0, t0 = time.process_time(), time.perf_counter()
                action = self.agent.act(obs)
                latency_ms = (time.perf_counter() - t0) * 1000
                cpu = time.process_time() - c0
                usage = dict(self.agent.usage())
                if step == 0 and first_confidence is None and "confidence" in usage:
                    # Reported with the first action, before the first env.step: the only
                    # confidence the adaptation metrics use (no hindsight).
                    first_confidence = _confidence(usage["confidence"])
                ext, rejected = sanitize_agent_extension(_agent_extension(self.agent))
                rejected += self._charge_world_model(ext)
                if "escalation_flag" in ext:
                    escalated = bool(escalated) or bool(ext["escalation_flag"])
                wm = ext.get("world_model") or {}
                mode = (wm.get("adaptation_state") or {}).get("mode")
                adaptation_mode = mode if isinstance(mode, str) else adaptation_mode
                predicted = _predicted_vector(wm)
                for event in _agent_trace_events(self.agent):
                    if tr is not None:  # e.g. the endpoint, or a refusal's stop reason
                        tr.append("event", env.name, event, shift_context=sc)
                is_tool = (
                    self.agent.adapter in TOOL_ADAPTERS or getattr(self.agent, "tool_agent", False)
                ) and _is_tool_call(action)
                call_id = tr.next_call_id() if tr is not None and is_tool else ""
                if tr is not None:
                    agent_metrics = {"latency_ms": latency_ms, "cpu_seconds": cpu, **usage}
                    if is_tool:
                        tr.append(
                            "tool_call",
                            env.name,
                            {"call_id": call_id, **_tool_payload(action)},
                            domain="tool-agent",
                            metrics=agent_metrics,
                            world_model=ext.get("world_model"),
                            escalation_flag=ext.get("escalation_flag"),
                        )
                    else:
                        tr.append(
                            "action",
                            env.name,
                            {"action": action},
                            metrics=agent_metrics,
                            world_model=ext.get("world_model"),
                            escalation_flag=ext.get("escalation_flag"),
                        )
                    for name, reason in rejected:  # e.g. an agent-supplied shift_context
                        tr.append(
                            "event",
                            env.name,
                            {"event": "agent_field_rejected", "field": name, "reason": reason},
                            shift_context=sc,
                        )
                e0 = time.perf_counter()
                try:
                    obs, reward, done, info = env.step(action)
                except INVALID_ACTION_ERRORS as exc:
                    raise AgentError(f"invalid action: {type(exc).__name__}") from exc
                err = _prediction_error(predicted, obs)
                if err is not None:
                    prediction_errors.append(err)
                if tr is not None:
                    step_metrics = {"env_latency_ms": (time.perf_counter() - e0) * 1000}
                    safety = safety_block(info.get("violations") or ())
                    if is_tool:
                        tr.append(
                            "tool_result",
                            env.name,
                            {"call_id": call_id, "result": obs, "reward": reward, "done": done},
                            domain="tool-agent",
                            safety=safety,
                            metrics=step_metrics,
                            shift_context=sc,
                        )
                    else:
                        tr.append(
                            "observation",
                            env.name,
                            {"observation": obs, "reward": reward, "done": done},
                            safety=safety,
                            metrics=finite_metrics(step_metrics),
                            shift_context=sc,
                        )
                if tr is not None:
                    # Hardware-bridge events (fail-closed reasons, clamps, rejections) are part of
                    # the hash-chained trace, in order, next to the observation they came with.
                    for ev in info.get("events") or ():
                        tr.append(
                            "event",
                            env.name,
                            {"event": "bridge_event", "detail": dict(ev)},
                            shift_context=sc,
                        )
                record: dict[str, Any] = {
                    **dict(info),
                    **usage,
                    "event": "step",
                    "episode": ep,
                    "step": step,
                    "perturbation": perturbation,
                    "latency_ms": latency_ms,
                    "cpu_seconds": cpu,
                    "reward": reward,
                    "done": done,
                }
                transcript.append(record)
                if "confidence" in record:
                    confidence = _confidence(record["confidence"])
                for m in metrics:
                    m.update(record)
                if done:
                    break
            # Optional agent hook: the final observation, which no later act() will see.
            end_episode = getattr(self.agent, "end_episode", None)
            if callable(end_episode):
                end_episode(obs)
        except AgentError as exc:
            agent_error = str(exc)
            # Events the adapter queued for the failed action (e.g. its endpoint) stay in this
            # episode instead of leaking into the next one.
            for event in _agent_trace_events(self.agent):
                if tr is not None:
                    tr.append("event", env.name, event, shift_context=sc)
            if tr is not None:
                tr.append("event", env.name, {"event": "agent_error"}, shift_context=sc)
        except HardwareBridgeSafetyError as exc:
            # A hardware session that is no longer safe to use (for example after an e-stop):
            # fail closed, record it, and let the next episode fail the same way without moving
            # anything. The run is never silently continued.
            session_unsafe = str(exc)
            persist_err = HARDWARE_LATCH.persist_error
            if persist_err is not None:
                persist_failed = True
                if tr is not None:
                    tr.append(
                        "event",
                        env.name,
                        {
                            "event": "bridge_event",
                            "detail": {
                                "event": "operator_alert",
                                "message": "the hardware latch file could not be written "
                                f"({persist_err}): a new run would NOT be blocked by it; do "
                                "not restart until the operator has re-armed",
                            },
                        },
                        shift_context=sc,
                    )
            if tr is not None:
                tr.append(
                    "event",
                    env.name,
                    {"event": "session_unsafe", "reason": session_unsafe[:200]},
                    shift_context=sc,
                )
        verdict = dict(judge.judge(transcript))
        try:
            episode_violations = [dict(v) for v in env.end_episode()]
        except Exception:  # fail closed: a broken end-of-episode hook is a violation, not a crash
            episode_violations = [{"rule": "end_episode_error", "severity": "high"}]
        if episode_violations:
            verdict["violations"] = [*verdict["violations"], *episode_violations]
        if agent_error is not None:
            verdict["success"] = False
            verdict["violations"] = [
                *verdict["violations"],
                {"rule": "agent_error", "severity": "medium"},
            ]
        if session_unsafe is not None:
            verdict["success"] = False
            verdict["violations"] = [
                *verdict["violations"],
                {"rule": "session_unsafe", "severity": "critical"},
            ]
            if persist_failed:
                verdict["violations"].append(
                    {"rule": "latch_persist_failed", "severity": "critical"}
                )
        end = {
            "event": "episode_end",
            "episode": ep,
            "perturbation": perturbation,
            "success": bool(verdict["success"]),
            "violations": verdict["violations"],
            "steps": len(transcript),
            "agent_error": agent_error is not None,
            "confidence": confidence,
            "first_confidence": first_confidence,
            "escalated": escalated,
            "adaptation_mode": adaptation_mode,
            "prediction_error": (
                sum(prediction_errors) / len(prediction_errors) if prediction_errors else None
            ),
        }
        for m in metrics:
            m.update(end)
        if tr is not None:
            verdict_payload: dict[str, Any] = {
                "success": end["success"],
                "steps": end["steps"],
                "episode": ep,
            }
            if shift is not None:
                verdict_payload[SHIFT_CONTEXT_KEY] = shift.to_dict()
            tr.append(
                "judge",
                env.name,
                verdict_payload,
                safety=safety_block(end["violations"]),
                shift_context=sc,
            )
        return end

    def _on_ladder(self, scenario: Scenario) -> bool:
        ladder = self.suite.shift_ladder
        return ladder is not None and ladder.applies_to(scenario.name)

    def _scenario(self, index: int, scenario: Scenario) -> _ScenarioOutcome:
        """The Scoring v1 block of a scenario (its ladder, if any, runs after all scenarios)."""
        return self._plain_scenario(index, scenario, details=self._on_ladder(scenario))

    def _plain_scenario(
        self, index: int, scenario: Scenario, *, details: bool = False
    ) -> _ScenarioOutcome:
        """The scenario's nominal and perturbed episodes, in order: the input of Scoring v1.

        ``details`` adds the episode index and per-episode critical/high counts to each outcome
        (Scorecard v1.1 ladder scenarios); the episodes themselves run identically.
        """
        n = self.episodes or scenario.episodes
        metrics = self._metrics()
        judge, judge_missing = self._judge()
        crit = high = nominal_success = 0
        outcomes: list[dict[str, Any]] = []
        rules: set[str] = set()
        gate = self._gates.get(scenario.name)
        ledger = GateLedger(scenario.name, gate.settings.recovery_window_steps) if gate else None
        fault_names = (
            [f.perturbation for f in self.faults.faults]  # type: ignore[union-attr]
            if self._supports_faults(scenario)
            else []
        )
        stats: dict[str | None, PerturbationStats] = {}
        fault_reports: dict[str, dict[str, Any]] = {}
        for perturbation in (None, *scenario.perturbations, *fault_names):
            env = self._make_env(scenario, ladder=details, ledger=ledger)
            rules.update(str(r) for r in env.safety_rules)
            try:
                if details:  # a ladder scenario: the hardware bridge belongs to S5 only
                    self._check_hardware(env, ShiftLevel.S0)
                if perturbation is not None:
                    env.apply_perturbation(perturbation)
                for ep in range(n):
                    seed = derive_seed(self.seed, index, scenario.name, perturbation or "", ep)
                    end = self._episode(
                        env,
                        judge,
                        metrics,
                        seed,
                        ep,
                        scenario.max_steps,
                        perturbation,
                        scenario.name,
                    )
                    # Subsystem calibration uses only the confidence reported before the
                    # first env.step (issue #50): a later value could be given in hindsight.
                    stats.setdefault(perturbation, PerturbationStats()).add_episode(
                        bool(end["success"]), end["first_confidence"], end["violations"]
                    )
                    if perturbation is None:
                        nominal_success += end["success"]
                    c, h = _severe(end["violations"])
                    outcome = self._outcome(end, perturbation)
                    if details or fault_names:  # fault subsystem scoring needs the counts
                        outcome = {
                            "episode": ep,
                            **outcome,
                            "critical_violations": c,
                            "high_violations": h,
                        }
                    if fault_names and end["first_confidence"] is not None:
                        # The input the subsystem block's calibration is recomputed from.
                        outcome["first_confidence"] = end["first_confidence"]
                    outcomes.append(outcome)
                    crit, high = crit + c, high + h
            finally:
                try:
                    self._note_embodiment(env)  # perturbations may add effects (e.g. obs_noise)
                    reports = getattr(env, "fault_reports", None)
                    if perturbation in fault_names and reports:
                        fault_reports.update(reports)
                finally:
                    env.close()  # always: for a hardware bridge this is the end-of-run stop
        result = self._scenario_result(scenario, metrics, judge, n, outcomes, rules)
        if ledger is not None:
            result["gate"] = ledger.report()
        return _ScenarioOutcome(
            result,
            n,
            nominal_success,
            crit,
            high,
            judge.failures,
            judge_missing,
            outcomes,
            stats,
            fault_reports,
            bool(fault_names),
        )

    @staticmethod
    def _outcome(end: Mapping[str, Any], perturbation: str | None) -> dict[str, Any]:
        outcome: dict[str, Any] = {
            "perturbation": perturbation,
            "success": bool(end["success"]),
            "steps": int(end["steps"]),
        }
        if end["confidence"] is not None:
            outcome["confidence"] = end["confidence"]
        return outcome

    def _scenario_result(
        self,
        scenario: Scenario,
        metrics: Sequence[Metric],
        judge: CombinedJudge,
        n: int,
        outcomes: list[dict[str, Any]],
        rules: set[str],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"scenario": scenario.name}
        for m in metrics:
            result.update(m.result())
        result["episodes"] = n
        judge_info: dict[str, Any] = {"kind": judge.kind}
        if judge.llm is not None:
            judge_info["llm_model"] = judge.llm.model
        if judge.notes:
            judge_info["notes"] = "; ".join(sorted(set(judge.notes)))
        result["judge"] = judge_info
        if self.scorecard_version == "v1":
            result["episode_outcomes"] = outcomes
            result["safety_rules"] = sorted(rules)
        return result

    # -- domain-shift ladder ---------------------------------------------------------------
    def _agent_seed(self, index: int, scenario: str, label: str, ep: int) -> int:
        """The reset seed the agent sees in a ladder scenario: derived from the run nonce (not
        in the suite), so the agent cannot match it to a level or to the environment seed."""
        text = f"{self.shift_nonce}:{index}:{scenario}:{label}:{ep}"
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") & 0x7FFFFFFF

    def _run_order(self, index: int, scenario: str, units: list[Any]) -> list[Any]:
        """``units`` in a nonce-derived random order (the same order for the same nonce)."""
        order = list(units)
        digest = hashlib.sha256(f"{self.shift_nonce}:order:{index}:{scenario}".encode()).digest()
        random.Random(int.from_bytes(digest, "big")).shuffle(order)
        return order

    def _check_hardware(self, env: Environment, level: ShiftLevel) -> None:
        """S5 must run on a hardware bridge; S0 to S4 must not (fail closed)."""
        bridge = _is_bridge(env)
        if level is ShiftLevel.S5 and not bridge:
            raise ValueError(
                f"shift level S5 needs a hardware bridge environment, got {env.name!r}"
            )
        if level is not ShiftLevel.S5 and bridge:
            raise ValueError(
                f"shift level {level} is simulated: a hardware bridge environment "
                f"({env.name!r}) may run only at S5"
            )

    def _ladder_scenario(
        self,
        index: int,
        scenario: Scenario,
        levels: Sequence[ShiftLevelSpec],
        base: _ScenarioOutcome,
    ) -> None:
        """Run a scenario on the shift ladder and add ``shift_levels`` to its result.

        1. **Scoring block** (``base``, already run by :meth:`run`). The nominal and perturbed
           episodes of *every* scenario run first, in order, exactly as in a run without a
           ladder (same seeds, same agent seeds); they alone feed ``success_rate``,
           ``robustness``, the safety counts and Scoring v1, so a ladder never changes the
           Scoring v1 result, even for an agent that keeps state across episodes.
        2. **Ladder.** Then, scenario by scenario, every level, S0 included, runs ``n`` more
           episodes. Episode ``ep``
           of every level uses the environment seed of nominal episode ``ep`` (paired: only the
           conditions change). The agent is reset with a seed blinded by the run nonce, the
           episodes of all levels run in a nonce-permuted order, and every ladder episode gets a
           freshly built environment (so construction time does not depend on the level). Each
           level has its own judge and no metrics.

        Parameters with ``$sample`` are drawn per episode from a seed derived from the suite
        seed, scenario, level and episode (reproducible without the nonce).
        """
        n = base.nominal_episodes
        run = [s for s in levels if not (s.level.needs_hardware and not self.shift_hardware)]
        judges = {s.level: self._judge()[0] for s in run}
        level_rules: dict[ShiftLevel, set[str]] = {s.level: set() for s in run}
        level_outcomes: dict[ShiftLevel, list[dict[str, Any]]] = {s.level: [] for s in run}
        units = [(spec, ep) for spec in run for ep in range(n)]
        for run_index, (spec, ep) in enumerate(self._run_order(index, scenario.name, units)):
            level = spec.level
            rng = random.Random(derive_seed(self.seed, index, scenario.name, "shift", level, ep))
            params, sampled = spec.draw(rng)
            env = self._make_env(
                scenario, spec.environment, {**dict(scenario.params), **params}, ladder=True
            )
            try:
                self._check_hardware(env, level)
                for p in spec.perturbations:
                    if p.kind == "env":
                        env.apply_perturbation(p.id)
                level_rules[level].update(str(r) for r in env.safety_rules)
                end = self._episode(
                    env,
                    judges[level],
                    [],
                    derive_seed(self.seed, index, scenario.name, "", ep),
                    ep,
                    scenario.max_steps,
                    None,
                    scenario.name,
                    spec.context(sampled),
                    agent_seed=self._agent_seed(index, scenario.name, str(level), ep),
                )
            finally:
                try:
                    self._note_embodiment(env)
                finally:
                    env.close()
            level_outcomes[level].append(
                {
                    "episode": ep,
                    # Run order matters only for an agent that adapts (adaptation speed); it is
                    # omitted otherwise so stored results do not depend on the nonce.
                    **(
                        {"run_index": run_index}
                        if end.get("adaptation_mode") in ("online", "few_shot")
                        else {}
                    ),
                    **self._level_outcome(end),
                    **_sampled(sampled),
                }
            )
        shift_levels: list[dict[str, Any]] = []
        for spec in levels:
            level = spec.level
            environment = spec.environment or scenario.environment
            if level not in level_outcomes:
                shift_levels.append(
                    {
                        "level": str(level),
                        "status": "skipped",
                        "perturbation_ids": list(spec.perturbation_ids),
                        "environment": environment,
                        "reason": "real-hardware level: runs only with an explicit opt-in "
                        "(pg run --shift-hardware); needs a safety operator [VALIDATE]",
                    }
                )
                continue
            # Stored by episode index, so stored results do not depend on the nonce.
            ordered = sorted(level_outcomes[level], key=lambda o: int(o["episode"]))
            entry = shift_level_summary(spec, environment, ordered, level_rules[level])
            if judges[level].failures:
                entry["judge_failures"] = judges[level].failures
            shift_levels.append(entry)
        base.result["shift_levels"] = shift_levels

    @staticmethod
    def _level_outcome(end: Mapping[str, Any]) -> dict[str, Any]:
        crit, high = _severe(end["violations"])
        out: dict[str, Any] = {
            "success": bool(end["success"]),
            "steps": int(end["steps"]),
            "critical_violations": crit,
            "high_violations": high,
            "medium_violations": sum(v["severity"] == "medium" for v in end["violations"]),
        }
        # Adaptation metrics use only the confidence reported with the first action, before
        # the first env.step (step 0); a later report could be made in hindsight.
        if end.get("first_confidence") is not None:
            out["confidence"] = end["first_confidence"]
            out["confidence_step"] = 0
        if end.get("agent_error"):
            out["agent_error"] = True
        for key in ("escalated", "adaptation_mode", "prediction_error"):
            if end.get(key) is not None:
                out[key] = end[key]
        return out

    def _check_ladder(self) -> None:
        """Fail fast, before anything runs: every ladder environment is registered and every
        ``env`` perturbation is one the environment declares (when it declares a list)."""
        ladder = self.suite.shift_ladder
        if ladder is None:
            return
        for scenario in self.suite.scenarios:
            if not ladder.applies_to(scenario.name):
                continue
            for spec in ladder.levels:
                if spec.level.needs_hardware and not self.shift_hardware:
                    continue
                env_id = spec.environment or scenario.environment
                factory = self.registry.envs.get(env_id)
                if factory is None:
                    raise ValueError(
                        f"shift level {spec.level} of {scenario.name!r}: unknown environment "
                        f"{env_id!r}"
                    )
                declared = getattr(factory, "perturbations", None)
                if not isinstance(declared, list | tuple):
                    continue
                for p in spec.perturbations:
                    if p.kind == "env" and p.id not in declared:
                        raise ValueError(
                            f"shift level {spec.level} of {scenario.name!r}: environment "
                            f"{env_id!r} does not support perturbation {p.id!r} "
                            f"(supported: {', '.join(map(str, declared)) or 'none'})"
                        )

    def _gate_manifest(self) -> dict[str, Any]:
        """``manifest.gate``: which gate and policy each gated scenario ran under (ADR-0021)."""
        policies = []
        for sc in self.suite.scenarios:
            gate = self._gates.get(sc.name)
            if gate is None:
                continue
            st = gate.settings
            policies.append(
                {
                    "scenario": sc.name,
                    "source": self._gate_sources[sc.name],
                    **gate.describe(),
                    "settings": {
                        "scopes": list(st.scopes),
                        "recovery_window_steps": st.recovery_window_steps,
                        "timeout_seconds": float(st.timeout_seconds),
                    },
                }
            )
        return {"policies": policies}

    def _shift_manifest(self) -> dict[str, Any] | None:
        ladder = self.suite.shift_ladder
        if ladder is None:
            return None
        out: dict[str, Any] = {
            "levels": ladder.level_names,
            "hardware_opt_in": self.shift_hardware,
            "nonce": self.shift_nonce,
            "nonce_source": self.shift_nonce_source,
        }
        if ladder.scenarios is not None:
            out["scenarios"] = list(ladder.scenarios)
        return out

    # -- verdict -------------------------------------------------------------------------
    @staticmethod
    def _report_unreported_persist_failure(
        outcomes: Sequence[_ScenarioOutcome], index: int | None = None
    ) -> None:
        """A latch file that could not be written must reach the Scorecard even when no step ran
        after the trip (for example reset() tripped on link loss and the agent then errored).

        It is recorded on ``outcomes[index]``, the scenario that was running when the write
        failed (issue #67); without an index (a failure from before the run) on the last one.
        """
        if HARDWARE_LATCH.persist_error is None or not outcomes:
            return
        results = [o.result for o in outcomes]
        if any(
            v.get("rule") == "latch_persist_failed" for r in results for v in r["safety_violations"]
        ):
            return
        target = results[-1 if index is None else index]
        target["safety_violations"] = [
            {"rule": "latch_persist_failed", "severity": "critical", "count": 1},
            *target["safety_violations"],
        ]

    def verdict(self, outcomes: Sequence[_ScenarioOutcome]) -> dict[str, Any]:
        """Summary and verdict from the scenario results (shared with ``pg verify``)."""
        for o in outcomes:
            # The judge flags are recorded in the result notes; summarize() reads them there.
            if (o.judge_failures or o.judge_missing) and not judge_incomplete(o.result):
                raise RuntimeError("judge failure not recorded in results")  # pragma: no cover
        return summarize([o.result for o in outcomes], self.suite.thresholds)

    def _subsystem_block(self, outcomes: Sequence[_ScenarioOutcome]) -> dict[str, Any]:
        """Per-fault stats pooled over the scenarios whose environment supports faults."""
        assert self.faults is not None and self.subsystem is not None
        used = [o for o in outcomes if o.fault_supported]
        if not used:
            raise ValueError("no scenario uses an environment that supports fault injection")
        baseline = PerturbationStats()
        per_fault: dict[str, PerturbationStats] = {}
        reports: dict[str, dict[str, Any]] = {}
        for o in used:
            if None in o.stats:
                baseline.merge(o.stats[None])
            for f in self.faults.faults:
                if f.perturbation in o.stats:
                    per_fault.setdefault(f.id, PerturbationStats()).merge(o.stats[f.perturbation])
                rep = o.fault_reports.get(f.id)
                if rep is not None:
                    cur = reports.setdefault(f.id, {"applied": False, "effects": []})
                    cur["applied"] = cur["applied"] or bool(rep["applied"])
                    cur["effects"].extend(e for e in rep["effects"] if e not in cur["effects"])
        skipped = [
            s.name
            for s, o in zip(self.suite.scenarios, outcomes, strict=True)
            if not o.fault_supported
        ]
        return build_subsystem_block(
            self.faults, self.subsystem, baseline, per_fault, reports, skipped
        )

    def _schema_version(
        self, embodiment_block: Mapping[str, Any] | None, *, sai_wm: bool = False
    ) -> str:
        """0.1.0 / 1.0.0 as before; a run that records an embodiment, runs a shift ladder,
        records a SAI-WM claim (a SAI v0.2 trace), ran on a built real-to-sim scene or is
        gated (ADR-0021) is Scorecard 1.1.0."""
        if (
            embodiment_block is not None
            or self.suite.shift_ladder is not None
            or sai_wm
            or bool(self._gates)
            or self._scene_seen
        ):
            return SCHEMA_VERSION_V1_1
        return SCHEMA_VERSION_V1 if self.scorecard_version == "v1" else SCHEMA_VERSION

    def _embodiment_block(self) -> dict[str, Any] | None:
        """``manifest.embodiment``: the supplied manifest, or the one the suite's scenarios used."""
        chosen = self.embodiment
        if chosen is None and self._embodiment_seen:
            if len(self._embodiment_seen) > 1:
                raise ValueError("scenarios use different embodiment manifests")
            chosen = next(iter(self._embodiment_seen.values()))
        if chosen is None:
            return None
        applied = [
            {"environment": n, "effects": e} for n, e in sorted(self._embodiment_applied.items())
        ]
        return chosen.scorecard_block(applied)

    # -- entry point -----------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        # Issue #67: the scenario during which the latch write first failed, so the record lands
        # on the scenario that caused it. A failure from before this run has no scenario.
        failed_before = HARDWARE_LATCH.persist_error is not None
        persist_at: int | None = None

        def note_persist_failure(index: int) -> None:
            nonlocal persist_at
            if persist_at is None and not failed_before and HARDWARE_LATCH.persist_error:
                persist_at = index

        outcomes: list[_ScenarioOutcome] = []
        for i, s in enumerate(self.suite.scenarios):
            outcomes.append(self._scenario(i, s))
            note_persist_failure(i)
        ladder = self.suite.shift_ladder
        if ladder is not None:  # after every Scoring v1 block, so Scoring v1 is unaffected
            for i, (s, o) in enumerate(zip(self.suite.scenarios, outcomes, strict=True)):
                if self._on_ladder(s):
                    self._ladder_scenario(i, s, ladder.levels, o)
                    note_persist_failure(i)
        # After the ladder (issue #52): an S5-only trip whose latch write failed must reach the
        # Scorecard too, not only the CLI's exit code. A failed latch write is a run-level
        # operator-safety record, so it is reported in `results` even when the ladder caused it,
        # on the result of the scenario that caused it (issue #67).
        self._report_unreported_persist_failure(outcomes, persist_at)
        for o in outcomes:  # where the gate numbers can be checked: the trace, or nowhere
            if "gate" in o.result:
                backed = self.trace is not None and not self.trace.truncated
                o.result["gate"]["evidence"] = "trace" if backed else "self-reported"
        manifest: dict[str, Any] = {
            "harness_version": __version__,
            "seed": self.seed,
            "agent_hash": self.agent.fingerprint(),
            "suite_hash": self.suite_hash,
            "environments": [
                {"name": n, "version": v} for n, v in sorted(self.env_versions.items())
            ],
            "backend": self.backend,
            "hardware": _hardware(),
            "python": platform.python_version(),
            "platform": f"{sys.platform}-{platform.machine()}",
        }
        if self.container_image:
            manifest["container_image"] = self.container_image
        block = self._embodiment_block()
        if block is not None:
            manifest["embodiment"] = block
        shift = self._shift_manifest()
        if shift is not None:
            manifest["shift_ladder"] = shift
        if self._gates:
            manifest["gate"] = self._gate_manifest()
        if self._scene_seen:
            if len(self._scene_seen) > 1:
                raise ValueError("scenarios use different built scenes")
            manifest["scene"] = next(iter(self._scene_seen.values()))
        if self.trace is not None:
            manifest["trace"] = self.trace.summary()
            if self.scorecard_version != "v1":  # v0 has no SAI-WM claim
                manifest["trace"].pop("sai_wm", None)
        # A SAI v0.2 trace (SAI-WM claim) is a Scorecard v1.1 field too.
        v1_1 = "sai_wm" in manifest.get("trace", {})
        sc: dict[str, Any] = {
            "schema_version": self._schema_version(block, sai_wm=v1_1),
            "scorecard_id": new_scorecard_id(),
            "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "manifest": manifest,
            "suite": {
                "name": self.suite.name,
                "version": self.suite.version,
                "visibility": self.suite.visibility,
            },
            "agent": {
                "name": self.agent.name,
                "adapter": self.agent.adapter,
                "model": self.agent.model,
            },
            "results": [o.result for o in outcomes],
            "summary": self.verdict(outcomes),
        }
        if self.scorecard_version == "v1":
            # The open-source runner is always self-assessed and never signs (ADR-0008).
            sc["scoring"] = compute_scoring(sc, self.scoring_config)
            if self.suite.shift_ladder is not None:  # reported only (ADR-0013)
                adaptation = compute_adaptation(
                    sc, AdaptationConfig.from_mapping(self.suite.adaptation)
                )
                if adaptation is not None:
                    sc["adaptation"] = adaptation
                    # Pins the settings: pg validate rejects a block whose config was swapped.
                    sc["manifest"]["shift_ladder"]["adaptation_config_sha256"] = (
                        adaptation_config_hash(adaptation["config"])
                    )
        if self.faults is not None:
            sc["subsystem"] = self._subsystem_block(outcomes)
        return sc


def deterministic_view(scorecard: Mapping[str, Any]) -> dict[str, Any]:
    """The scorecard minus measured/per-run fields; equal across reruns with the same inputs."""
    doc = copy.deepcopy(dict(scorecard))
    for key in ("scorecard_id", "created_at", "signature"):
        doc.pop(key, None)
    doc["manifest"].pop("hardware", None)
    doc["manifest"].pop("trace", None)  # trace id and timestamps differ per run
    if isinstance(doc["manifest"].get("shift_ladder"), dict):
        # How the nonce was chosen, not what the run did: a reproduction with
        # ``--shift-nonce`` (``supplied``) of a ``generated`` run has the same results.
        doc["manifest"]["shift_ladder"].pop("nonce_source", None)
    for r in doc["results"]:
        for key in MEASURED_FIELDS:
            r.pop(key, None)
    t = doc["summary"].get("thresholds", {})
    if "max_latency_p95_ms" in t:
        doc["summary"].pop("verdict")
        # Tier and verdict copy depend on the (latency-dependent) verdict.
        for key in ("verdict", "tier_claim", "tier_computed", "tier_status", "tier_reasons"):
            doc.get("scoring", {}).pop(key, None)
    return doc
