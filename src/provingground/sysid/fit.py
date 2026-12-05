"""Per-joint actuator fit (ADR-0023 section 2): first order, dead time, Coulomb friction.

``y[k+1] = a*y[k] + b*u[k-d] - c*sgn(y[k]) + e[k]``, fitted by ordinary least squares for every
whole-sample delay ``d`` in ``0 .. max_delay_steps`` over one common window of rows; the delay
with the smallest residual sum of squares wins (ties: the smaller delay). Standard library
only, deterministic. Reported: strength ``K = b/(1-a)``, friction ``F = c/(1-a)``, delay
``d*dt`` and time constant ``-dt/ln(a)``, with Wald / delta-method intervals and a
profile-likelihood interval for the delay. The intervals assume white residuals and are
optimistic otherwise [VALIDATE].

Review of #72 (additive): Wald intervals use the Student t quantile on ``n - 3`` degrees of
freedom (the delta-method and profile-likelihood intervals stay asymptotic); the delay interval
is widened by half a sample on each side because the delay is only searched on whole samples;
friction is reported only when the response takes both signs often enough to separate Coulomb
friction from an offset, and a negative friction is flagged as non-physical.
"""

from __future__ import annotations

import itertools
import math
import operator
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MODEL_NAME = "first-order-dead-time-coulomb"
MODEL_VERSION = "0.1.0"
EQUATION = "y[k+1] = a*y[k] + b*u[k-d] - c*sgn(y[k]) + e[k]"
PARAMETERS = ("strength", "friction", "delay", "time_constant")
MIN_ROWS = 5
"""A fit needs more rows than its 3 coefficients plus 1 for the residual variance (n - 3 > 1).
Also the fewest rows with a positive and with a negative response for friction to be
reported (otherwise ``sgn(y)`` is nearly constant and absorbs any offset) [VALIDATE]."""
MAX_DELAY_STEPS = 1000
"""Largest delay searched per joint, in samples (so at most 1,001 candidate delays, 0 to
1,000): a cost cap, every candidate delay is one least-squares pass over the series. An
engineering limit [VALIDATE]."""
MAX_FIT_WORK = 50_000_000
"""Largest ``rows x candidate delays`` per joint (about 15 s at the roughly 0.3 us each
measured on an 8-vCPU Azure VM: one machine-specific local measurement, not a benchmark
[VALIDATE]), a cost cap on top of :data:`MAX_DELAY_STEPS`; a joint over it is
reported without a fit. An engineering limit [VALIDATE]."""
MAX_REPORT_WORK = 200_000_000
"""Largest estimated ``rows x candidate delays`` over all joints of one report; a larger job
is refused before fitting. An engineering limit [VALIDATE]."""


def estimated_work(t_s: Sequence[float], max_delay_s: float) -> int:
    """Rows x candidate delays of one joint, estimated from its mean sample period."""
    if len(t_s) < 2 or not t_s[-1] > t_s[0]:
        return 0
    dt = (t_s[-1] - t_s[0]) / (len(t_s) - 1)
    ratio = max_delay_s / dt
    delays = (
        MAX_DELAY_STEPS + 1
        if not math.isfinite(ratio)
        else min(int(ratio) + 1, MAX_DELAY_STEPS + 1)
    )
    return len(t_s) * delays


class FitError(ValueError):
    """The series cannot be fitted (for example irregular sampling)."""


@dataclass(frozen=True)
class FitSettings:
    confidence_level: float
    max_delay_s: float
    max_jitter_fraction: float


def _sgn(x: float) -> float:
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0


def round_sig(x: float | None, digits: int = 9) -> float | None:
    """Round to ``digits`` significant digits so reports are stable across platforms."""
    if x is None:
        return None
    if x == 0 or not math.isfinite(x):
        return 0.0 if x == 0 else None
    return float(f"{x:.{digits}g}")


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularised incomplete beta function (modified Lentz)."""
    tiny = sys.float_info.min / sys.float_info.epsilon
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= sys.float_info.epsilon:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_front + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Student t cumulative distribution (standard library only)."""
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Inverse of :func:`t_cdf` for ``0.5 <= p < 1`` by bisection (deterministic)."""
    if not 0.5 <= p < 1.0 or df <= 0:
        raise ValueError("t_quantile needs 0.5 <= p < 1 and df > 0")
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return (lo + hi) / 2.0


def sample_period(t_s: Sequence[float], max_jitter_fraction: float) -> float:
    """The median sample period; every step must be within ``max_jitter_fraction`` of it."""
    if len(t_s) < 2:
        raise FitError("needs at least two samples")
    steps = [b - a for a, b in itertools.pairwise(t_s)]
    dt = statistics.median(steps)
    if not dt > 0 or not math.isfinite(dt):
        raise FitError("non-positive sample period")
    worst = max(abs(s - dt) for s in steps)
    if worst > max_jitter_fraction * dt:
        raise FitError(
            f"irregular sampling: a step differs from the median period {dt:.6g} s by "
            f"{worst:.6g} s (more than max_jitter_fraction {max_jitter_fraction}); gaps are "
            "not interpolated"
        )
    return dt


def _solve_normal(
    xtx: list[list[float]], xty: list[float]
) -> tuple[list[float], list[list[float]]] | None:
    """Solve the 3x3 normal equations with column scaling and Cholesky; ``None`` if singular.

    Singular means a pivot of the unit-diagonal (scaled) matrix at or below machine precision
    times the size, not a tuned tolerance.
    """
    m = len(xty)
    diag = [xtx[i][i] for i in range(m)]
    if any(v <= 0 for v in diag):
        return None
    s = [math.sqrt(v) for v in diag]
    a = [[xtx[i][j] / (s[i] * s[j]) for j in range(m)] for i in range(m)]
    tol = m * sys.float_info.epsilon
    low = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1):
            acc = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if acc <= tol:
                    return None
                low[i][i] = math.sqrt(acc)
            else:
                low[i][j] = acc / low[j][j]

    def solve(rhs: list[float]) -> list[float]:
        z = [0.0] * m
        for i in range(m):
            z[i] = (rhs[i] - sum(low[i][k] * z[k] for k in range(i))) / low[i][i]
        x = [0.0] * m
        for i in reversed(range(m)):
            x[i] = (z[i] - sum(low[k][i] * x[k] for k in range(i + 1, m))) / low[i][i]
        return x

    scaled = solve([xty[i] / s[i] for i in range(m)])
    theta = [scaled[i] / s[i] for i in range(m)]
    inv_cols = [solve([1.0 if r == c else 0.0 for r in range(m)]) for c in range(m)]
    inv = [[inv_cols[j][i] / (s[i] * s[j]) for j in range(m)] for i in range(m)]
    return theta, inv


@dataclass(frozen=True)
class _DelayFit:
    d: int
    theta: list[float]
    inv: list[list[float]]
    sse: float


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(map(operator.mul, a, b))


def _fit_delay(
    y_now: Sequence[float],
    signs: Sequence[float],
    target: Sequence[float],
    u_d: Sequence[float],
    d: int,
    shared: Mapping[str, float],
) -> _DelayFit | None:
    """Least squares for one delay from the normal equations (no per-row lists).

    ``shared`` holds the sums that do not depend on the delay. The residual sum of squares is
    computed exactly in a second pass, so near-zero residuals are not lost to cancellation.
    """
    neg = [-v for v in signs]
    yu, uu, su = _dot(y_now, u_d), _dot(u_d, u_d), _dot(neg, u_d)
    xtx = [
        [shared["yy"], yu, shared["ys"]],
        [yu, uu, su],
        [shared["ys"], su, shared["ss"]],
    ]
    xty = [shared["yt"], _dot(u_d, target), shared["st"]]
    solved = _solve_normal(xtx, xty)
    if solved is None:
        return None
    theta, inv = solved
    if not all(math.isfinite(v) for v in theta):
        return None
    a, b, c = theta
    sse = math.fsum(
        (t - (a * y + b * u + c * s)) ** 2
        for t, y, u, s in zip(target, y_now, u_d, neg, strict=True)
    )
    if not math.isfinite(sse):
        return None
    return _DelayFit(d, theta, inv, sse)


def simulate(
    a: float, b: float, c: float, d: int, u: Sequence[float], y: Sequence[float], start: int
) -> list[float]:
    """Free run from the measured ``y[start]`` with the logged commands only."""
    out = [y[start]]
    for k in range(start, len(y) - 1):
        prev = out[-1]
        out.append(a * prev + b * u[k - d] - c * _sgn(prev))
    return out


def _rmse(pred: Sequence[float], meas: Sequence[float]) -> float:
    return math.sqrt(math.fsum((p - m) ** 2 for p, m in zip(pred, meas, strict=True)) / len(meas))


def _nrmse(rmse: float, meas: Sequence[float]) -> float | None:
    sd = statistics.pstdev(meas)
    return rmse / sd if sd > 0 else None


def _interval(value: float, var: float, z: float) -> list[float | None]:
    half = z * math.sqrt(max(var, 0.0))
    return [round_sig(value - half), round_sig(value + half)]


def _quad(g: Sequence[float], cov: Sequence[Sequence[float]]) -> float:
    return sum(g[i] * cov[i][j] * g[j] for i in range(3) for j in range(3))


def physical_to_raw(params: Mapping[str, float], dt: float) -> tuple[float, float, float, int]:
    """Nominal (strength, friction, delay_s, time_constant_s) to ``(a, b, c, d)``."""
    tau = params["time_constant_s"]
    a = math.exp(-dt / tau) if tau > 0 else 0.0
    return (
        a,
        params["strength"] * (1 - a),
        params["friction"] * (1 - a),
        round(params["delay_s"] / dt),
    )


def fit_joint(
    t_s: Sequence[float],
    command: Sequence[float],
    measured: Sequence[float],
    settings: FitSettings,
    nominal: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Fit one joint and return the report entry's ``fit``, ``errors`` and ``sim`` parts."""
    dt = sample_period(t_s, settings.max_jitter_fraction)
    ratio = settings.max_delay_s / dt
    if not math.isfinite(ratio) or ratio > MAX_DELAY_STEPS + 1:
        raise FitError(
            f"max_delay_s / sample period is more than {MAX_DELAY_STEPS} delay steps: "
            "lower max_delay_s"
        )
    max_d = int(ratio + 1e-9)
    if max_d > MAX_DELAY_STEPS:
        raise FitError(
            f"max_delay_s / sample period = {max_d} delay steps, more than {MAX_DELAY_STEPS}: "
            "lower max_delay_s"
        )
    n_rows = len(measured) - 1 - max_d
    if n_rows > 0 and n_rows * (max_d + 1) > MAX_FIT_WORK:
        raise FitError(
            f"{n_rows} rows x {max_d + 1} delays is more than {MAX_FIT_WORK}: lower max_delay_s "
            "or split the log"
        )
    out: dict[str, Any] = {
        "samples": len(measured),
        "rows": max(n_rows, 0),
        "sample_period_s": round_sig(dt),
        "delays_searched": max_d + 1,
    }
    unavailable: dict[str, Any] = {
        "available": False,
        "physical": None,
        "raw": None,
        "parameters": None,
        "notes": [],
    }
    if n_rows < MIN_ROWS:
        out["fit"] = {
            **unavailable,
            "reason": f"needs at least {MIN_ROWS} rows after the delay window",
        }
        out["errors"] = None
        out["sim"] = _sim_unavailable("no fit")
        return out
    y_now = list(measured[max_d : len(measured) - 1])
    target = list(measured[max_d + 1 :])
    signs = [_sgn(v) for v in y_now]
    neg = [-v for v in signs]
    shared = {
        "yy": _dot(y_now, y_now),
        "ys": _dot(y_now, neg),
        "ss": _dot(neg, neg),
        "yt": _dot(y_now, target),
        "st": _dot(neg, target),
    }
    # Re-review of #72: every delay's command sums are bounded by the sum of squares over the
    # whole command window (Cauchy-Schwarz), so a finite total means no delay overflows and a
    # non-finite one is reported as overflow, not as singular regressors.
    window = command[: len(measured) - 1]
    if not all(math.isfinite(v) for v in shared.values()) or not math.isfinite(
        _dot(window, window)
    ):
        out["fit"] = {**unavailable, "reason": "numerical overflow: values too large to fit"}
        out["errors"] = None
        out["sim"] = _sim_unavailable("no fit")
        return out
    fits = [
        _fit_delay(y_now, signs, target, command[max_d - d : len(measured) - 1 - d], d, shared)
        for d in range(max_d + 1)
    ]
    valid = [f for f in fits if f is not None]
    if not valid:
        out["fit"] = {
            **unavailable,
            "reason": "singular regressors: the command or response does not vary enough",
        }
        out["errors"] = None
        out["sim"] = _sim_unavailable("no fit")
        return out
    best = valid[0]
    for f in valid[1:]:
        if f.sse < best.sse:
            best = f
    n = n_rows
    # Wald intervals: Student t on n - 3 dof. The delay profile likelihood stays chi-square
    # (1 dof, asymptotic), with the normal quantile as before.
    t_q = t_quantile((1 + settings.confidence_level) / 2, n - 3)
    z = statistics.NormalDist().inv_cdf((1 + settings.confidence_level) / 2)
    if best.sse == 0:
        accepted = [f.d for f in valid if f.sse == 0]
    else:
        accepted = [f.d for f in valid if f.sse > 0 and n * math.log(f.sse / best.sse) <= z * z]
    a, b, c = best.theta
    sigma2 = best.sse / (n - 3)
    cov = [[sigma2 * best.inv[i][j] for j in range(3)] for i in range(3)]
    notes: list[str] = []
    stable = 0 < a < 1
    positive = sum(1 for v in signs if v > 0)
    negative = sum(1 for v in signs if v < 0)
    friction_identifiable = positive >= MIN_ROWS and negative >= MIN_ROWS
    if not friction_identifiable:
        notes.append(
            f"friction not identifiable: the response is positive in {positive} and negative "
            f"in {negative} rows (needs at least {MIN_ROWS} of each); sgn(y) then absorbs any "
            "offset, so friction is null"
        )
    negative_friction = friction_identifiable and c < 0
    if negative_friction:
        notes.append("negative Coulomb friction (c < 0) is non-physical: friction is null")
    physical = stable and not negative_friction
    params: dict[str, Any] = {
        "delay": {
            "value": round_sig(best.d * dt),
            "ci": [
                round_sig(max(0.0, (min(accepted) - 0.5) * dt)),
                round_sig((max(accepted) + 0.5) * dt),
            ],
            "grid_ci": [round_sig(min(accepted) * dt), round_sig(max(accepted) * dt)],
            "unit": "s",
            "steps": best.d,
        }
    }
    if stable:
        one = 1 - a
        k_val, f_val, tau = b / one, c / one, -dt / math.log(a)
        params["strength"] = {
            "value": round_sig(k_val),
            "ci": _interval(k_val, _quad([b / one**2, 1 / one, 0.0], cov), t_q),
        }
        params["friction"] = (
            {
                "value": round_sig(f_val),
                "ci": _interval(f_val, _quad([c / one**2, 0.0, 1 / one], cov), t_q),
            }
            if friction_identifiable and not negative_friction
            else None
        )
        params["time_constant"] = {
            "value": round_sig(tau),
            "ci": _interval(tau, _quad([dt / (a * math.log(a) ** 2), 0.0, 0.0], cov), t_q),
            "unit": "s",
        }
    else:
        params.update({"strength": None, "friction": None, "time_constant": None})
    if stable:
        reason = None if physical else "; ".join(notes[-1:])
    else:
        reason = (
            "a is outside (0, 1): not a stable first-order actuator; derived parameters are null"
        )
    out["fit"] = {
        "available": True,
        "reason": reason,
        "physical": physical,
        "raw": {
            "a": round_sig(a),
            "b": round_sig(b),
            "c": round_sig(c),
            "d_steps": best.d,
            "sse": round_sig(best.sse),
        },
        "parameters": params,
        "notes": notes,
    }
    one_rmse = math.sqrt(best.sse / n)
    free = simulate(a, b, c, best.d, command, measured, max_d)[1:]
    free_rmse = _rmse(free, target)
    out["errors"] = {
        "one_step_rmse": round_sig(one_rmse),
        "one_step_nrmse": round_sig(_nrmse(one_rmse, target)),
        "free_run_rmse": round_sig(free_rmse),
        "free_run_nrmse": round_sig(_nrmse(free_rmse, target)),
    }
    out["sim"] = _sim_block(nominal, params, physical, dt, max_d, command, measured, target)
    return out


def _sim_unavailable(reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "nominal": None,
        "free_run_rmse": None,
        "free_run_nrmse": None,
        "parameters": None,
    }


_NOMINAL_KEY = {
    "strength": "strength",
    "friction": "friction",
    "delay": "delay_s",
    "time_constant": "time_constant_s",
}


def _sim_block(
    nominal: Mapping[str, float] | None,
    params: Mapping[str, Any],
    physical: bool,
    dt: float,
    max_d: int,
    command: Sequence[float],
    measured: Sequence[float],
    target: Sequence[float],
) -> dict[str, Any]:
    if not nominal:
        return _sim_unavailable("no nominal simulator parameters in the fit config")
    compare: dict[str, Any] = {}
    for name in PARAMETERS:
        key = _NOMINAL_KEY[name]
        if key not in nominal:
            continue
        nom = float(nominal[key])
        fitted = params.get(name)
        if fitted is None:
            compare[name] = {
                "nominal": round_sig(nom),
                "fitted": None,
                "difference": None,
                "ratio": None,
                "nominal_in_ci": None,
            }
            continue
        lo, hi = fitted["ci"]
        compare[name] = {
            "nominal": round_sig(nom),
            "fitted": fitted["value"],
            "difference": round_sig(fitted["value"] - nom),
            "ratio": round_sig(fitted["value"] / nom) if nom != 0 else None,
            "nominal_in_ci": None if lo is None or hi is None else bool(lo <= nom <= hi),
        }
    block: dict[str, Any] = {
        "available": True,
        "reason": None,
        "nominal": {k: round_sig(float(v)) for k, v in sorted(nominal.items())},
        "free_run_rmse": None,
        "free_run_nrmse": None,
        "parameters": compare,
    }
    missing = [k for k in _NOMINAL_KEY.values() if k not in nominal]
    if missing:
        block["reason"] = f"free run needs every nominal parameter; missing {missing}"
        return block
    a, b, c, d = physical_to_raw(nominal, dt)
    if d > max_d:
        block["reason"] = "the nominal delay exceeds max_delay_s; free run not computed"
        return block
    free = simulate(a, b, c, d, command, measured, max_d)[1:]
    rmse = _rmse(free, target)
    block["free_run_rmse"] = round_sig(rmse)
    block["free_run_nrmse"] = round_sig(_nrmse(rmse, target))
    return block
