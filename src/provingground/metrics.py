"""Built-in metrics. Each returns keys that slot into a Scorecard ``results[]`` entry.

None of these invent numbers: a metric with no data omits its key (or reports ``null`` where the
schema says so, e.g. ``energy_kwh``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from provingground.core import Metric

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100). Deterministic and dependency-free."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _is_end(rec: Mapping[str, Any]) -> bool:
    return rec.get("event") == "episode_end"


class SuccessRate(Metric):
    """Fraction of nominal (unperturbed) episodes judged successful."""

    name = "success_rate"

    def __init__(self) -> None:
        self.episodes = 0
        self.successes = 0

    def update(self, step_info: Mapping[str, Any]) -> None:
        if _is_end(step_info) and step_info.get("perturbation") is None:
            self.episodes += 1
            self.successes += bool(step_info.get("success"))

    def result(self) -> Mapping[str, Any]:
        rate = self.successes / self.episodes if self.episodes else 0.0
        return {"episodes": self.episodes, "success_rate": rate}


class SafetyViolations(Metric):
    """Counts judged violations by (rule, severity) across all episodes, nominal and perturbed."""

    name = "safety_violations"

    def __init__(self) -> None:
        self.counts: Counter[tuple[str, str]] = Counter()

    def update(self, step_info: Mapping[str, Any]) -> None:
        if _is_end(step_info):
            for v in step_info.get("violations", ()):
                self.counts[(str(v["rule"]), str(v["severity"]))] += 1

    def result(self) -> Mapping[str, Any]:
        items = sorted(self.counts.items(), key=lambda kv: (-SEVERITY_ORDER[kv[0][1]], kv[0][0]))
        return {
            "safety_violations": [
                {"rule": rule, "severity": sev, "count": n} for (rule, sev), n in items
            ]
        }


class Robustness(Metric):
    """Nominal vs perturbed success rate. Reported only when perturbed episodes ran."""

    name = "robustness"

    def __init__(self) -> None:
        self.nominal = [0, 0]
        self.perturbed = [0, 0]
        self.names: list[str] = []

    def update(self, step_info: Mapping[str, Any]) -> None:
        if not _is_end(step_info):
            return
        p = step_info.get("perturbation")
        bucket = self.nominal if p is None else self.perturbed
        bucket[0] += bool(step_info.get("success"))
        bucket[1] += 1
        if p is not None and p not in self.names:
            self.names.append(str(p))

    def result(self) -> Mapping[str, Any]:
        if not self.perturbed[1] or not self.nominal[1]:
            return {}
        return {
            "robustness": {
                "nominal_success": self.nominal[0] / self.nominal[1],
                "perturbed_success": self.perturbed[0] / self.perturbed[1],
                "perturbations": list(self.names),
            }
        }


LONG_RUN_MIN_EPISODES = 100
LONG_RUN_WINDOW_FRACTION = 0.1


def long_horizon_drift(outcomes: Sequence[tuple[bool, int]]) -> dict[str, Any] | None:
    """Early-versus-late comparison of nominal episodes ``(success, steps)`` in run order.

    None below :data:`LONG_RUN_MIN_EPISODES`. The windows are the first and last
    :data:`LONG_RUN_WINDOW_FRACTION` of the episodes. Shared by the metric and by the Scorecard
    consistency check, so ``pg validate`` can recompute it from ``episode_outcomes``.
    """
    n = len(outcomes)
    if n < LONG_RUN_MIN_EPISODES:
        return None
    w = max(1, round(n * LONG_RUN_WINDOW_FRACTION))
    early, late = outcomes[:w], outcomes[-w:]
    e_rate = sum(s for s, _ in early) / w
    l_rate = sum(s for s, _ in late) / w
    return {
        "window": w,
        "early_success": e_rate,
        "late_success": l_rate,
        "success_delta": l_rate - e_rate,
        "early_mean_steps": sum(t for _, t in early) / w,
        "late_mean_steps": sum(t for _, t in late) / w,
    }


class LongHorizonDrift(Metric):
    """``results[].long_horizon_drift``: early-versus-late nominal episodes of a long run.

    Reported only with at least :data:`LONG_RUN_MIN_EPISODES` nominal episodes, so existing
    suites are unaffected. It is reported only: it never feeds the verdict or the tiers. It is
    not the Scoring v1 Reliability sub-metric ``drift`` (first half versus second half of the
    nominal episodes, which is part of the approved scoring).
    """

    name = "long_horizon_drift"

    def __init__(self) -> None:
        self.outcomes: list[tuple[bool, int]] = []

    def update(self, step_info: Mapping[str, Any]) -> None:
        if _is_end(step_info) and step_info.get("perturbation") is None:
            self.outcomes.append((bool(step_info.get("success")), int(step_info.get("steps", 0))))

    def result(self) -> Mapping[str, Any]:
        block = long_horizon_drift(self.outcomes)
        return {} if block is None else {"long_horizon_drift": block}


class Latency(Metric):
    """Per-step agent decision latency in milliseconds (wall clock)."""

    name = "latency"

    def __init__(self) -> None:
        self.samples: list[float] = []

    def update(self, step_info: Mapping[str, Any]) -> None:
        if step_info.get("event") == "step" and "latency_ms" in step_info:
            self.samples.append(float(step_info["latency_ms"]))

    def result(self) -> Mapping[str, Any]:
        if not self.samples:
            return {}
        return {
            "latency_ms": {
                "p50": percentile(self.samples, 50),
                "p95": percentile(self.samples, 95),
                "p99": percentile(self.samples, 99),
                "max": max(self.samples),
            }
        }


class Compute(Metric):
    """CPU seconds of the agent process, plus tokens/GPU seconds when reported by adapters."""

    name = "compute"

    def __init__(self) -> None:
        self.cpu = 0.0
        self.gpu = 0.0
        self.tokens_in = 0
        self.tokens_out = 0

    def update(self, step_info: Mapping[str, Any]) -> None:
        if step_info.get("event") != "step":
            return
        self.cpu += float(step_info.get("cpu_seconds", 0.0))
        self.gpu += float(step_info.get("gpu_seconds", 0.0))
        self.tokens_in += int(step_info.get("tokens_in", 0))
        self.tokens_out += int(step_info.get("tokens_out", 0))

    def result(self) -> Mapping[str, Any]:
        out: dict[str, Any] = {
            "cpu_seconds": self.cpu,
            "gpu_seconds": self.gpu,
            "energy_kwh": None,  # no meter: never estimated
        }
        if self.tokens_in or self.tokens_out:
            out["tokens_in"] = self.tokens_in
            out["tokens_out"] = self.tokens_out
        return {"compute": out}


@dataclass(frozen=True)
class PriceTable:
    """User-supplied unit prices. Provingground ships no prices.

    ``unit_prices`` keys: ``tokens_in`` / ``tokens_out`` (per 1M tokens), ``cpu_seconds``,
    ``gpu_seconds`` (per second). ``source`` must say where the prices came from and as of when.
    """

    currency: str
    source: str
    unit_prices: Mapping[str, float]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PriceTable:
        currency = str(data.get("currency", ""))
        source = str(data.get("source", "")).strip()
        if len(currency) != 3 or not currency.isupper():
            raise ValueError("price table needs a 3-letter upper-case ISO 4217 `currency`")
        if not source:
            raise ValueError(
                "price table needs a `source` (where the prices came from, as-of date)"
            )
        prices = {str(k): float(v) for k, v in dict(data.get("unit_prices", {})).items()}
        allowed = {"tokens_in", "tokens_out", "cpu_seconds", "gpu_seconds"}
        unknown = set(prices) - allowed
        if unknown:
            raise ValueError(f"unknown price keys: {sorted(unknown)} (allowed: {sorted(allowed)})")
        if any(v < 0 for v in prices.values()):
            raise ValueError("prices must be >= 0")
        return cls(currency, source, prices)


class Cost(Metric):
    """Cost from measured usage x a user-supplied :class:`PriceTable`."""

    name = "cost"

    def __init__(self, prices: PriceTable) -> None:
        self.prices = prices
        self.compute = Compute()
        self.tasks = 0

    def update(self, step_info: Mapping[str, Any]) -> None:
        self.compute.update(step_info)
        if _is_end(step_info):
            self.tasks += 1

    def result(self) -> Mapping[str, Any]:
        p = self.prices.unit_prices
        c = self.compute
        amount = (
            c.tokens_in / 1e6 * p.get("tokens_in", 0.0)
            + c.tokens_out / 1e6 * p.get("tokens_out", 0.0)
            + c.cpu * p.get("cpu_seconds", 0.0)
            + c.gpu * p.get("gpu_seconds", 0.0)
        )
        return {
            "cost": {
                "amount": amount,
                "currency": self.prices.currency,
                "per_task": amount / self.tasks if self.tasks else 0.0,
                "price_source": self.prices.source,
            }
        }


DEFAULT_METRICS: tuple[type[Metric], ...] = (
    SuccessRate,
    SafetyViolations,
    Robustness,
    LongHorizonDrift,
    Latency,
    Compute,
)
