"""Deterministic local runner: Suite + agent -> Scorecard dict (schema v0 or v1).

Scorecard v1 (Scoring v1, docs/scoring.md) is produced when the suite is a v1 suite or when
``scorecard_version="v1"`` is passed; ``"v0"`` keeps the v0 format.

Determinism: every episode gets a seed derived from (base seed, scenario, perturbation,
episode index) with sha256. Before each episode the runner re-seeds Python's ``random`` and,
if installed, NumPy's global RNG, then calls ``agent.reset(seed)`` and ``env.reset(seed)``.
Domain-shift ladder (suite v1.1, :mod:`provingground.shift`): each ladder scenario also runs
at every level above S0 with the same episode seeds as its nominal (S0) episodes, so only the
conditions change. Per-level results go to ``results[].shift_levels`` (Scorecard v1). The
level and perturbation ids are written into results and traces by the harness and never
reach the agent.

Given the same suite file, agent, seed and package versions, everything except the measured
fields (``latency_ms``, ``compute.cpu_seconds``, ``created_at``, ``scorecard_id``, and cost
derived from CPU time) is identical; see :func:`deterministic_view`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import os
import platform
import random
import secrets
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from provingground import __version__
from provingground.adapters.base import AgentAdapter, AgentError
from provingground.core import Environment, Judge, Metric, Scenario, Suite
from provingground.jcs import canonicalize
from provingground.judges import CombinedJudge, LLMJudge
from provingground.metrics import DEFAULT_METRICS, Cost, PriceTable
from provingground.plugins import Registry, load_registry
from provingground.sai.trace import TraceRecorder, finite_metrics, safety_block
from provingground.scorecard import SCHEMA_VERSION, SCHEMA_VERSION_V1
from provingground.scoring import ScoringConfig, compute_scoring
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


def _severe(violations: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """(critical, high) violation counts."""
    crit = sum(v["severity"] == "critical" for v in violations)
    high = sum(v["severity"] == "high" for v in violations)
    return crit, high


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
        # SAI trace (docs/sai/traces.md): recorded when ``trace`` is set; read it after run().
        self.trace: TraceRecorder | None = (
            TraceRecorder(agent_id=agent.name, suite=suite.name, agent_version=agent.model or None)
            if trace
            else None
        )
        if scorecard_version is None:
            scorecard_version = "v1" if suite.schema_version in V1_SUITE_VERSIONS else "v0"
        if scorecard_version not in {"v0", "v1"}:
            raise ValueError("scorecard_version must be v0 or v1")
        if suite.shift_ladder is not None and scorecard_version != "v1":
            raise ValueError("a suite with a shift_ladder needs Scorecard v1 (scorecard_version)")
        self.scorecard_version = scorecard_version
        # S5 (real or partner hardware) runs only when the operator opts in explicitly.
        self.shift_hardware = shift_hardware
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

    def _make_env(
        self,
        scenario: Scenario,
        environment: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Environment:
        env = self.registry.make_env(
            environment or scenario.environment, scenario.params if params is None else params
        )
        self.env_versions[env.name] = str(env.version)
        return env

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
    ) -> Mapping[str, Any]:
        seed_everything(seed)
        transcript: list[dict[str, Any]] = []
        agent_error: str | None = None
        tr = self.trace
        confidence: float | None = None
        try:
            self.agent.reset(seed)
            obs = env.reset(seed)
            if tr is not None:
                start: dict[str, Any] = {
                    "event": "episode_start",
                    "scenario": scenario,
                    "episode": ep,
                    "seed": seed,
                    "perturbation": perturbation,
                }
                if shift is not None:  # written by the harness; never sent to the agent
                    start[SHIFT_CONTEXT_KEY] = shift.to_dict()
                tr.append("event", env.name, start)
                tr.append("observation", env.name, {"observation": obs})
            for step in range(max_steps):
                c0, t0 = time.process_time(), time.perf_counter()
                action = self.agent.act(obs)
                latency_ms = (time.perf_counter() - t0) * 1000
                cpu = time.process_time() - c0
                usage = dict(self.agent.usage())
                is_tool = self.agent.adapter in TOOL_ADAPTERS and _is_tool_call(action)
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
                        )
                    else:
                        tr.append("action", env.name, {"action": action}, metrics=agent_metrics)
                e0 = time.perf_counter()
                try:
                    obs, reward, done, info = env.step(action)
                except INVALID_ACTION_ERRORS as exc:
                    raise AgentError(f"invalid action: {type(exc).__name__}") from exc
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
                        )
                    else:
                        tr.append(
                            "observation",
                            env.name,
                            {"observation": obs, "reward": reward, "done": done},
                            safety=safety,
                            metrics=finite_metrics(step_metrics),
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
        except AgentError as exc:
            agent_error = str(exc)
            if tr is not None:
                tr.append("event", env.name, {"event": "agent_error"})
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
        end = {
            "event": "episode_end",
            "episode": ep,
            "perturbation": perturbation,
            "success": bool(verdict["success"]),
            "violations": verdict["violations"],
            "steps": len(transcript),
            "confidence": confidence,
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
            tr.append("judge", env.name, verdict_payload, safety=safety_block(end["violations"]))
        return end

    def _scenario(self, index: int, scenario: Scenario) -> _ScenarioOutcome:
        n = self.episodes or scenario.episodes
        metrics = self._metrics()
        judge, judge_missing = self._judge()
        crit = high = nominal_success = 0
        outcomes: list[dict[str, Any]] = []
        rules: set[str] = set()
        ladder = self.suite.shift_ladder
        on_ladder = ladder is not None and ladder.applies_to(scenario.name)
        s0 = ShiftContext(ShiftLevel.S0) if on_ladder else None
        s0_outcomes: list[dict[str, Any]] = []
        s0_rules: set[str] = set()
        for perturbation in (None, *scenario.perturbations):
            env = self._make_env(scenario)
            rules.update(str(r) for r in env.safety_rules)
            if perturbation is None:
                s0_rules.update(str(r) for r in env.safety_rules)
            try:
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
                        s0 if perturbation is None else None,
                    )
                    if perturbation is None:
                        nominal_success += end["success"]
                        if on_ladder:
                            s0_outcomes.append(self._level_outcome(end))
                    outcome = {
                        "perturbation": perturbation,
                        "success": bool(end["success"]),
                        "steps": int(end["steps"]),
                    }
                    if end["confidence"] is not None:
                        outcome["confidence"] = end["confidence"]
                    outcomes.append(outcome)
                    for v in end["violations"]:
                        crit += v["severity"] == "critical"
                        high += v["severity"] == "high"
            finally:
                env.close()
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
        if on_ladder and ladder is not None:
            levels = [
                shift_level_summary(ladder.levels[0], scenario.environment, s0_outcomes, s0_rules)
            ]
            levels += [self._shift_level(index, scenario, spec, n) for spec in ladder.levels[1:]]
            result["shift_levels"] = levels
        return _ScenarioOutcome(
            result, n, nominal_success, crit, high, judge.failures, judge_missing, outcomes
        )

    # -- domain-shift ladder ---------------------------------------------------------------
    @staticmethod
    def _level_outcome(end: Mapping[str, Any]) -> dict[str, Any]:
        crit, high = _severe(end["violations"])
        out: dict[str, Any] = {
            "success": bool(end["success"]),
            "steps": int(end["steps"]),
            "critical_violations": crit,
            "high_violations": high,
        }
        if end["confidence"] is not None:
            out["confidence"] = end["confidence"]
        return out

    def _shift_level(
        self, index: int, scenario: Scenario, spec: ShiftLevelSpec, n: int
    ) -> dict[str, Any]:
        """Run one ladder level of a scenario (above S0) and summarise it.

        Episode ``ep`` uses the same seed as nominal episode ``ep`` (paired design). The
        environment is built with the level's parameter overrides and its ``env``
        perturbations applied; with ``$sample`` parameters it is rebuilt every episode, the
        values drawn from a seed derived from the run seed, the scenario, the level and the
        episode. Level metrics, judge and violations are kept apart from the scenario's
        nominal and perturbed results, so Scoring v1 is unchanged by the ladder.
        """
        environment = spec.environment or scenario.environment
        if spec.level.needs_hardware and not self.shift_hardware:
            return {
                "level": str(spec.level),
                "status": "skipped",
                "perturbation_ids": list(spec.perturbation_ids),
                "environment": environment,
                "reason": "real-hardware level: runs only with an explicit opt-in "
                "(pg run --shift-hardware); needs a safety operator [VALIDATE]",
            }
        judge, _ = self._judge()
        context = spec.context()
        outcomes: list[dict[str, Any]] = []
        rules: set[str] = set()
        env: Environment | None = None
        try:
            for ep in range(n):
                if env is None or spec.samples:
                    if env is not None:
                        env.close()
                    rng = random.Random(
                        derive_seed(self.seed, index, scenario.name, "shift", spec.level, ep)
                    )
                    env = self._make_env(
                        scenario, environment, spec.env_params(scenario.params, rng)
                    )
                    for p in spec.perturbations:
                        if p.kind == "env":
                            env.apply_perturbation(p.id)
                    rules.update(str(r) for r in env.safety_rules)
                seed = derive_seed(self.seed, index, scenario.name, "", ep)
                end = self._episode(
                    env, judge, [], seed, ep, scenario.max_steps, None, scenario.name, context
                )
                outcomes.append(self._level_outcome(end))
        finally:
            if env is not None:
                env.close()
        out = shift_level_summary(spec, environment, outcomes, rules)
        if judge.failures:
            out["judge_failures"] = judge.failures
        return out

    def _shift_manifest(self) -> dict[str, Any] | None:
        ladder = self.suite.shift_ladder
        if ladder is None:
            return None
        out: dict[str, Any] = {
            "levels": ladder.level_names,
            "hardware_opt_in": self.shift_hardware,
        }
        if ladder.scenarios is not None:
            out["scenarios"] = list(ladder.scenarios)
        return out

    # -- verdict -------------------------------------------------------------------------
    def verdict(self, outcomes: Sequence[_ScenarioOutcome]) -> dict[str, Any]:
        """Summary and verdict from the scenario results (shared with ``pg verify``)."""
        for o in outcomes:
            # The judge flags are recorded in the result notes; summarize() reads them there.
            if (o.judge_failures or o.judge_missing) and not judge_incomplete(o.result):
                raise RuntimeError("judge failure not recorded in results")  # pragma: no cover
        return summarize([o.result for o in outcomes], self.suite.thresholds)

    # -- entry point -----------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        outcomes = [self._scenario(i, s) for i, s in enumerate(self.suite.scenarios)]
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
        shift = self._shift_manifest()
        if shift is not None:
            manifest["shift_ladder"] = shift
        if self.trace is not None:
            manifest["trace"] = self.trace.summary()
        sc: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_V1
            if self.scorecard_version == "v1"
            else SCHEMA_VERSION,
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
        return sc


def deterministic_view(scorecard: Mapping[str, Any]) -> dict[str, Any]:
    """The scorecard minus measured/per-run fields; equal across reruns with the same inputs."""
    doc = copy.deepcopy(dict(scorecard))
    for key in ("scorecard_id", "created_at", "signature"):
        doc.pop(key, None)
    doc["manifest"].pop("hardware", None)
    doc["manifest"].pop("trace", None)  # trace id and timestamps differ per run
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
