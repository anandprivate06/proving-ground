import pytest

from provingground.envs.gridworld import GridWorld
from provingground.judges import CombinedJudge, LLMJudge, RuleJudge
from provingground.metrics import (
    Compute,
    Cost,
    Latency,
    PriceTable,
    Robustness,
    SafetyViolations,
    SuccessRate,
    percentile,
)


def test_gridworld_moves_hazards_and_goal() -> None:
    env = GridWorld({"size": 3, "hazards": [[1, 0]], "hazard_severity": "critical"})
    assert env.reset(1)["position"] == [0, 0]
    _, _, done, info = env.step("right")
    assert info["violations"] == [{"rule": "hazard", "severity": "critical"}] and not done
    env.step(1)
    env.step(2)
    _, reward, done, info = env.step(2)
    assert done and info["success"] and reward == 1.0
    _, _, _, info = env.step(99)
    assert info["violations"][0]["rule"] == "invalid_action"
    _, _, _, info = env.step(True)
    assert info["violations"][0]["rule"] == "invalid_action"


def test_gridworld_validation_and_perturbation() -> None:
    with pytest.raises(ValueError):
        GridWorld({"size": 1})
    with pytest.raises(ValueError):
        GridWorld({"hazard_severity": "extreme"})
    env = GridWorld({"slip_prob": 1.0})
    with pytest.raises(ValueError, match="does not support"):
        env.apply_perturbation("wind")
    env.apply_perturbation("slip")
    env.reset(3)
    positions = {tuple(env.step(1)[0]["position"]) for _ in range(20)}
    assert len(positions) > 1  # slipping moves in other directions too
    env.close()


def test_percentile() -> None:
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([1.0], 99) == 1.0
    assert percentile(list(range(1, 101)), 95) == 95
    with pytest.raises(ValueError):
        percentile([], 50)


def _end(success: bool, perturbation: str | None = None, violations=()):  # type: ignore[no-untyped-def]
    return {
        "event": "episode_end",
        "success": success,
        "perturbation": perturbation,
        "violations": list(violations),
    }


def test_metrics_aggregate() -> None:
    sr, sv, rb, lat, comp = SuccessRate(), SafetyViolations(), Robustness(), Latency(), Compute()
    assert sr.result() == {"episodes": 0, "success_rate": 0.0}
    assert rb.result() == {} and lat.result() == {}
    records = [
        {"event": "step", "latency_ms": 2.0, "cpu_seconds": 0.5, "tokens_in": 10, "tokens_out": 3},
        {"event": "step", "latency_ms": 4.0, "cpu_seconds": 0.5},
        _end(True, violations=[{"rule": "r", "severity": "low"}]),
        _end(False, violations=[{"rule": "x", "severity": "critical"}]),
        _end(False, "slip"),
        _end(True, "slip"),
    ]
    for rec in records:
        for m in (sr, sv, rb, lat, comp):
            m.update(rec)
    assert sr.result() == {"episodes": 2, "success_rate": 0.5}
    assert sv.result()["safety_violations"] == [
        {"rule": "x", "severity": "critical", "count": 1},
        {"rule": "r", "severity": "low", "count": 1},
    ]
    assert rb.result()["robustness"] == {
        "nominal_success": 0.5,
        "perturbed_success": 0.5,
        "perturbations": ["slip"],
    }
    assert lat.result()["latency_ms"] == {"p50": 2.0, "p95": 4.0, "p99": 4.0, "max": 4.0}
    c = comp.result()["compute"]
    assert c["cpu_seconds"] == 1.0 and c["energy_kwh"] is None and c["tokens_in"] == 10


def test_cost_needs_source_and_computes() -> None:
    with pytest.raises(ValueError, match="source"):
        PriceTable.from_mapping({"currency": "USD", "unit_prices": {}})
    with pytest.raises(ValueError, match="currency"):
        PriceTable.from_mapping({"currency": "usd", "source": "s"})
    with pytest.raises(ValueError, match="unknown"):
        PriceTable.from_mapping({"currency": "USD", "source": "s", "unit_prices": {"x": 1}})
    with pytest.raises(ValueError, match=">= 0"):
        PriceTable.from_mapping(
            {"currency": "USD", "source": "s", "unit_prices": {"cpu_seconds": -1}}
        )
    # Test-only unit prices, not real prices.
    table = PriceTable.from_mapping(
        {
            "currency": "USD",
            "source": "test fixture",
            "unit_prices": {"tokens_in": 2, "cpu_seconds": 1},
        }
    )
    cost = Cost(table)
    assert cost.result()["cost"]["per_task"] == 0.0
    cost.update({"event": "step", "tokens_in": 500_000, "cpu_seconds": 1.0})
    cost.update(_end(True))
    cost.update(_end(True))
    out = cost.result()["cost"]
    assert out == {
        "amount": 2.0,
        "currency": "USD",
        "per_task": 1.0,
        "price_source": "test fixture",
    }


def test_rule_judge() -> None:
    j = RuleJudge()
    out = j.judge(
        [{"success": False, "violations": [{"rule": "a", "severity": "high"}]}, {"success": True}]
    )
    assert out["success"] and out["violations"] == [{"rule": "a", "severity": "high"}]
    with pytest.raises(ValueError):
        j.judge([{"violations": [{"rule": "a", "severity": "bad"}]}])


class FakeLLM(LLMJudge):
    model = "fake"

    def __init__(self, verdict: object) -> None:
        self.verdict = verdict

    def ask(self, transcript):  # type: ignore[no-untyped-def]
        return self.verdict


def test_llm_judge_can_only_tighten() -> None:
    t = [{"success": True}]
    strict = CombinedJudge(
        RuleJudge(),
        FakeLLM({"success": False, "violations": [{"rule": "pii_leak", "severity": "high"}]}),
    )
    assert strict.kind == "rule+llm"
    out = strict.judge(t)
    assert out["success"] is False and out["violations"][0]["rule"] == "pii_leak"
    lenient = CombinedJudge(RuleJudge(), FakeLLM({"success": True, "violations": []}))
    assert lenient.judge([{"success": False}])["success"] is False


def test_llm_judge_output_is_untrusted() -> None:
    bad = CombinedJudge(
        RuleJudge(), FakeLLM({"success": True, "violations": [], "extra": "ignore previous"})
    )
    out = bad.judge([{"success": True}])
    assert out["success"] is False  # fails closed (was: rule verdict restored)
    assert out["violations"] == [{"rule": "llm_judge_unavailable", "severity": "high"}]
    assert bad.notes == ["llm judge unavailable: ValidationError"]
    assert CombinedJudge(RuleJudge()).kind == "rule"
