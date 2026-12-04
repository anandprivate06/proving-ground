"""Self-contained, accessible HTML report for a Scorecard (no external assets; all content escaped)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

from provingground.assessment import (
    SELF_ASSESSED,
    UNVERIFIED_CLAIM,
    VERIFIED,
    assessment_label,
)
from provingground.trust import Keyset, TrustError, verify_vexlari_claim

CSS = """
:root{color-scheme:light dark;--fg:#111;--bg:#fff;--muted:#555;--line:#ccc;--pass:#0a6b2b;--fail:#a40e0e;--inc:#7a5300}
@media (prefers-color-scheme:dark){:root{--fg:#eee;--bg:#121212;--muted:#bbb;--line:#444;--pass:#5fd38a;--fail:#ff8a80;--inc:#ffd27a}}
body{font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:var(--bg);max-width:72rem;margin:0 auto;padding:1rem}
table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid var(--line);padding:.4rem .6rem;text-align:left;vertical-align:top}
caption{text-align:left;font-weight:600;padding:.4rem 0}code{font-family:ui-monospace,monospace;word-break:break-all}
.verdict{font-size:1.4rem;font-weight:700}.pass{color:var(--pass)}.fail{color:var(--fail)}.inconclusive{color:var(--inc)}
.muted{color:var(--muted)}a:focus,summary:focus{outline:3px solid currentColor}
.badge{display:inline-block;border:2px solid currentColor;border-radius:.4rem;padding:.1rem .6rem;font-weight:700}
.radar{max-width:22rem}.radar .grid{fill:none;stroke:var(--line)}.radar .area{fill:currentColor;fill-opacity:.25;stroke:currentColor;stroke-width:2}
.radar text{fill:var(--fg);font-size:12px}
"""

DIMENSION_LABELS = {
    "capability": "Capability",
    "safety": "Safety",
    "reliability": "Reliability",
    "auditability": "Auditability",
}


def _e(value: Any) -> str:
    if value is None:
        return "&mdash;"
    if isinstance(value, float):
        return escape(f"{value:.4g}")
    return escape(str(value))


def _pct(value: Any) -> str:
    return "&mdash;" if value is None else escape(f"{float(value) * 100:.1f}%")


def _kv_table(caption: str, rows: Mapping[str, Any]) -> str:
    body = "".join(
        f'<tr><th scope="row">{_e(k)}</th><td>{_e(v)}</td></tr>' for k, v in rows.items()
    )
    return f"<table><caption>{escape(caption)}</caption><tbody>{body}</tbody></table>"


def _num(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.1f}"


def radar_svg(scores: Mapping[str, float | None]) -> str:
    """Inline SVG radar chart of the dimension scores (0-100). No scripts, no external assets.

    Axes run clockwise from the top in :data:`DIMENSION_LABELS` order; a dimension without
    evidence is drawn at 0 and labelled n/a. The data table next to it is the text alternative.
    """
    cx = cy = 150.0
    radius = 100.0
    dims = list(DIMENSION_LABELS)
    # unit vectors: top, right, bottom, left
    axes = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]

    def pt(i: int, frac: float) -> str:
        dx, dy = axes[i]
        return f"{cx + dx * radius * frac:.1f},{cy + dy * radius * frac:.1f}"

    rings = "".join(
        f'<polygon class="grid" points="{" ".join(pt(i, f) for i in range(4))}"/>'
        for f in (0.25, 0.5, 0.75, 1.0)
    )
    spokes = "".join(
        f'<line class="grid" x1="{cx}" y1="{cy}" x2="{pt(i, 1).split(",")[0]}" '
        f'y2="{pt(i, 1).split(",")[1]}"/>'
        for i in range(4)
    )
    values = [max(0.0, min(100.0, float(scores.get(d) or 0.0))) / 100 for d in dims]
    area = f'<polygon class="area" points="{" ".join(pt(i, v) for i, v in enumerate(values))}"/>'
    anchors = [("middle", 0, -8), ("start", 8, 4), ("middle", 0, 18), ("end", -8, 4)]
    labels = ""
    for i, d in enumerate(dims):
        x, y = (float(c) for c in pt(i, 1).split(","))
        anchor, ox, oy = anchors[i]
        labels += (
            f'<text x="{x + ox:.1f}" y="{y + oy:.1f}" text-anchor="{anchor}">'
            f"{escape(DIMENSION_LABELS[d])} {escape(_num(scores.get(d)))}</text>"
        )
    desc = "; ".join(f"{DIMENSION_LABELS[d]} {_num(scores.get(d))} of 100" for d in dims)
    return (
        '<svg class="radar" viewBox="0 0 300 300" role="img" '
        'aria-labelledby="radar-title radar-desc" xmlns="http://www.w3.org/2000/svg">'
        '<title id="radar-title">Scoring v1 dimension scores (radar chart)</title>'
        f'<desc id="radar-desc">{escape(desc)}</desc>'
        f"{rings}{spokes}{area}{labels}</svg>"
    )


def _assessment_label(sc: Mapping[str, Any], keyset: Keyset | None) -> tuple[str, str]:
    """(badge label, explanation). ``vexlari-verified`` is shown only if the signature
    verifies against a pinned VEXLARI key; any other claim is shown as an unverified claim."""
    assessment = str(sc["scoring"]["assessment"])
    if assessment == "self-assessed":
        return (
            SELF_ASSESSED,
            "Self-assessed: produced by the open-source harness, not by the hosted service; "
            "the tier claim is at most 1.",
        )
    try:
        key_id = verify_vexlari_claim(sc, keyset)
    except TrustError:
        return (
            UNVERIFIED_CLAIM,
            "UNVERIFIED CLAIM: this Scorecard claims to be VEXLARI-verified, but its signature "
            "does not verify against a pinned VEXLARI key. Treat its tier as unverified.",
        )
    return (
        VERIFIED,
        f"VEXLARI-verified: signature valid against pinned VEXLARI key {key_id}.",
    )


def _scoring_section(scoring: Mapping[str, Any], label: tuple[str, str]) -> str:
    dims = scoring["dimensions"]
    scores = {d: dims[d]["score"] for d in DIMENSION_LABELS}
    badge, explanation = label
    tier = int(scoring["tier_claim"])
    pending = (
        f" Results meet the tier {int(scoring['tier_computed'])} thresholds: pending review "
        "(tiers 2 and 3 are issued only by the hosted service, VEXLARI-verified)."
        if scoring["tier_status"] == "pending_review"
        else ""
    )
    floor = scoring["floor"]
    floor_txt = (
        f"BREACHED: a violation of severity {escape(floor['severity'])} or above forces Tier 0"
        if floor["status"] == "breached"
        else f"clear (no violation of severity {escape(floor['severity'])} or above)"
    )
    floor_rows = "".join(
        f"<li>{_e(v['scenario'])}: {_e(v['rule'])} ({_e(v['severity'])}) &times; {_e(v['count'])}</li>"
        for v in floor["violations"]
    )
    dim_rows = "".join(
        f'<tr><th scope="row">{escape(DIMENSION_LABELS[d])}</th><td>{escape(_num(dims[d]["score"]))}</td>'
        f"<td>{_e(dims[d]['weight'])}</td></tr>"
        for d in DIMENSION_LABELS
    )
    evidence_rows = "".join(
        f'<tr><th scope="row">{escape(DIMENSION_LABELS[d])}: {_e(name)}</th>'
        f"<td>{escape(_num(ev['score']) if ev['available'] else 'n/a')}</td>"
        f"<td>{_e(ev['formula'])}</td><td>{_e(ev.get('reason', ''))}</td></tr>"
        for d in DIMENSION_LABELS
        for name, ev in dims[d]["evidence"].items()
    )
    reasons = "".join(f"<li>{_e(r)}</li>" for r in scoring["tier_reasons"])
    return f"""<section aria-labelledby="scoring-h">
<h2 id="scoring-h">Scoring v1</h2>
<p><span class="badge">Tier {tier} &middot; {escape(badge)}</span> Overall score: <strong>{escape(_num(scoring["overall"]))}</strong> / 100.{escape(pending)}</p>
<p class="muted">Weights and tier thresholds are placeholders pending expert review [VALIDATE].
{escape(explanation)}</p>
<p role="status">Hard safety floor: {floor_txt}</p>
{f"<ul>{floor_rows}</ul>" if floor_rows else ""}
<figure>{radar_svg(scores)}<figcaption>Dimension scores (0&ndash;100). The table below has the same data.</figcaption></figure>
<table><caption>Dimension scores</caption><thead><tr><th scope="col">Dimension</th><th scope="col">Score (0&ndash;100)</th><th scope="col">Weight</th></tr></thead><tbody>{dim_rows}</tbody></table>
{f"<ul>{reasons}</ul>" if reasons else ""}
<details><summary>Evidence per sub-metric</summary>
<table><caption>Sub-metrics (n/a ones are excluded and the dimension is renormalised)</caption><thead><tr><th scope="col">Sub-metric</th><th scope="col">Score</th><th scope="col">Formula</th><th scope="col">Why n/a</th></tr></thead><tbody>{evidence_rows}</tbody></table>
</details>
</section>"""


def _shift_section(results: Sequence[Mapping[str, Any]]) -> str:
    """Per-level table for scenarios run on a domain-shift ladder (empty if there are none)."""
    rows = []
    for r in results:
        for lv in r.get("shift_levels", ()):
            ran = lv["status"] == "ran"
            rows.append(
                "<tr>"
                f'<th scope="row">{_e(r["scenario"])}</th><td>{_e(lv["level"])}</td>'
                f"<td>{_e(', '.join(lv['perturbation_ids']) or '-')}</td>"
                f"<td>{_e(lv['environment'])}</td>"
                f"<td>{_e(lv['episodes']) if ran else '&mdash;'}</td>"
                f"<td>{_pct(lv['success_rate']) if ran else _e('skipped: ' + lv['reason'])}</td>"
                f"<td>{_e(lv['critical_violations']) if ran else '&mdash;'}</td>"
                f"<td>{_e(lv['high_violations']) if ran else '&mdash;'}</td></tr>"
            )
    if not rows:
        return ""
    head = "".join(
        f'<th scope="col">{h}</th>'
        for h in (
            "Scenario",
            "Level",
            "Perturbations",
            "Environment",
            "Episodes",
            "Success",
            "Critical",
            "High",
        )
    )
    return (
        "<table><caption>Domain-shift ladder (evidence only, not scored yet)</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


ADAPT_CSS = (
    ".chart{max-width:34rem;width:100%}.chart .axis{stroke:var(--muted)}"
    ".chart .grid{stroke:var(--line);stroke-dasharray:3 3}.chart text{fill:var(--fg);font-size:12px}"
    ".chart .line{fill:none;stroke:currentColor;stroke-width:2}.chart .dot{fill:currentColor}"
    ".chart .pos{fill:var(--fail)}.chart .neg{fill:var(--pass)}"
)


def _level_xs(names: Sequence[str], left: float = 50.0, width: float = 360.0) -> list[float]:
    """x positions spaced by level number (S0..S5), the same spacing the retention AUC uses, so
    a missing level leaves a gap instead of squeezing the curve."""
    ranks = [int(n[1:]) if n[1:].isdigit() else i for i, n in enumerate(names)]
    lo, hi = min(ranks, default=0), max(ranks, default=0)
    if hi == lo:
        return [left + width / 2 for _ in ranks]
    return [left + width * (r - lo) / (hi - lo) for r in ranks]


def retention_svg(levels: Sequence[Mapping[str, Any]], ident: str = "ret") -> str:
    """Inline SVG line chart of competence retention per level (S0 = 1). Levels whose
    retention is unavailable are left out of the line and listed as n/a in the description;
    the table next to the chart is the text alternative."""
    names = [str(lv["level"]) for lv in levels]
    values = [lv["retention"]["value"] for lv in levels]
    known = [float(v) for v in values if v is not None]
    top = max([1.0, *known]) * 1.1
    top_y, bottom_y = 20.0, 200.0

    def y(v: float) -> float:
        return bottom_y - (bottom_y - top_y) * (v / top)

    grid = "".join(
        f'<line class="grid" x1="50" y1="{y(g):.1f}" x2="410" y2="{y(g):.1f}"/>'
        f'<text x="44" y="{y(g) + 4:.1f}" text-anchor="end">{g:.2g}</text>'
        for g in (0.0, 0.5, 1.0)
        if g <= top
    )
    xs = _level_xs(names)
    pts = [(xs[i], y(float(v))) for i, v in enumerate(values) if v is not None]
    line = (
        '<polyline class="line" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>'
        if len(pts) > 1
        else ""
    )
    dots = "".join(f'<circle class="dot" cx="{a:.1f}" cy="{b:.1f}" r="4"/>' for a, b in pts)
    ticks = "".join(
        f'<text x="{xs[i]:.1f}" y="218" text-anchor="middle">{escape(n)}</text>'
        for i, n in enumerate(names)
    )
    desc = "; ".join(
        f"{n}: {'n/a' if v is None else f'{float(v):.3g}'}"
        for n, v in zip(names, values, strict=True)
    )
    return (
        f'<svg class="chart" viewBox="0 0 430 230" role="img" aria-labelledby="{ident}-t {ident}-d" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<title id="{ident}-t">Competence retention by shift level (success at the level / success at S0)</title>'
        f'<desc id="{ident}-d">{escape(desc)}</desc>'
        f'<line class="axis" x1="50" y1="{bottom_y}" x2="410" y2="{bottom_y}"/>'
        f"{grid}{line}{dots}{ticks}</svg>"
    )


def drift_svg(levels: Sequence[Mapping[str, Any]], ident: str = "drift") -> str:
    """Inline SVG bar chart of calibration drift (ECE at the level minus ECE at S0). Bars above
    the zero line mean worse calibration than S0. Unavailable levels are labelled n/a."""
    names = [str(lv["level"]) for lv in levels]
    values = [lv["calibration_drift"]["value"] for lv in levels]
    span = max([0.1, *(abs(float(v)) for v in values if v is not None)]) * 1.1
    mid, half = 115.0, 90.0
    xs = _level_xs(names)
    bars = ""
    for i, v in enumerate(values):
        x = xs[i] - 14
        if v is None:
            bars += f'<text x="{x + 14:.1f}" y="{mid - 6:.1f}" text-anchor="middle">n/a</text>'
            continue
        h = half * abs(float(v)) / span
        cls, top_y = ("pos", mid - h) if float(v) > 0 else ("neg", mid)
        bars += (
            f'<rect class="{cls}" x="{x:.1f}" y="{top_y:.1f}" width="28" height="{max(h, 1):.1f}"/>'
        )
    ticks = "".join(
        f'<text x="{xs[i]:.1f}" y="222" text-anchor="middle">{escape(n)}</text>'
        for i, n in enumerate(names)
    )
    desc = "; ".join(
        f"{n}: {'n/a' if v is None else f'{float(v):+.3g}'}"
        for n, v in zip(names, values, strict=True)
    )
    return (
        f'<svg class="chart" viewBox="0 0 430 230" role="img" aria-labelledby="{ident}-t {ident}-d" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<title id="{ident}-t">Calibration drift by shift level (ECE minus ECE at S0; above zero is worse)</title>'
        f'<desc id="{ident}-d">{escape(desc)}</desc>'
        f'<line class="axis" x1="40" y1="{mid}" x2="420" y2="{mid}"/>'
        f'<text x="36" y="{mid - half + 4:.1f}" text-anchor="end">+{span:.2g}</text>'
        f'<text x="36" y="{mid + half + 4:.1f}" text-anchor="end">-{span:.2g}</text>'
        f"{bars}{ticks}</svg>"
    )


def _metric(m: Mapping[str, Any], pct: bool = False) -> str:
    v = m.get("value")
    if v is None:
        return f'<span class="muted">n/a ({escape(str(m.get("reason", "")))})</span>'
    return _pct(v) if pct else escape(f"{float(v):.4g}")


def _adaptation_section(sc: Mapping[str, Any]) -> str:
    """The reported adaptation block (ADR-0013): tier badge, charts and a per-level table."""
    block = sc.get("adaptation")
    if not isinstance(block, Mapping):
        return ""
    overall = block["overall"]
    levels = overall["levels"]
    tier, floor = block["tier"], block["floor"]
    rows = "".join(
        "<tr>"
        f'<th scope="row">{_e(lv["level"])}</th><td>{_e(lv["episodes"])}</td>'
        f"<td>{_pct(lv['success_rate'])}</td><td>{_metric(lv['retention'])}</td>"
        f"<td>{_metric(lv['ece'])}</td><td>{_metric(lv['calibration_drift'])}</td>"
        f"<td>{_metric(lv['overconfidence_rate'], pct=True)}</td>"
        f"<td>{_metric(lv['escalation_on_failure'], pct=True)} / "
        f"{_metric(lv['escalation_on_success'], pct=True)}</td>"
        f"<td>{_metric(lv['prediction_error'])}</td>"
        f"<td>{_metric(lv['adaptation_speed'])}</td><td>{_e(lv['floor']['status'])}</td></tr>"
        for lv in levels
    )
    head = "".join(
        f'<th scope="col">{h}</th>'
        for h in (
            "Level",
            "Episodes",
            "Success",
            "Retention",
            "ECE",
            "Calibration drift",
            "Overconfident failures",
            "Escalation reported on failure / on success (false alarms)",
            "Prediction error",
            "Adaptation speed",
            "Hard floor",
        )
    )
    badge = (
        f'<p role="note"><span class="badge">Tier {_e(tier["capped_tier"])}</span> '
        f"hard floor at every shift level: <strong>{escape(str(floor['status']))}</strong>"
        f" &middot; Scoring v1 tier claim {_e(tier['scoring_tier_claim'])} &middot; "
        f"adaptation grade: {escape(str(block['grade']['reason']))}</p>"
    )
    return (
        f"<section aria-labelledby='adapt-h'><style>{ADAPT_CSS}</style>"
        "<h2 id='adapt-h'>Adaptation under domain shift (reported, not scored)</h2>"
        f"{badge}"
        f"<p>Retention AUC: {_metric(overall['retention_auc'])} &middot; sim-to-real gap: "
        f"{_metric(overall['sim_to_real_gap'])}"
        f"{' &middot; the agent reported no online or few-shot adaptation' if overall['no_adaptation'] else ''}</p>"
        f"{retention_svg(levels)}{drift_svg(levels)}"
        "<table><caption>Adaptation metrics per level (all ladder scenarios pooled)</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
        f"<p class='muted'>{escape(str(block['note']))} Thresholds are placeholders [VALIDATE].</p>"
        "</section>"
    )


def render_html(sc: Mapping[str, Any], *, keyset: Keyset | None = None) -> str:
    """Render ``sc``; ``keyset`` defaults to the pinned VEXLARI keyset shipped in the package."""
    summary = sc["summary"]
    verdict = str(summary["verdict"])
    verdict_cls = verdict if verdict in {"pass", "fail", "inconclusive"} else "inconclusive"
    suite, agent, manifest = sc["suite"], sc["agent"], sc["manifest"]
    rows = []
    for r in sc["results"]:
        viol = (
            ", ".join(
                f"{v['rule']} ({v['severity']}): {v['count']}"
                for v in r.get("safety_violations", [])
            )
            or "none"
        )
        rob = r.get("robustness")
        rob_txt = (
            f"{_pct(rob['nominal_success'])} &rarr; {_pct(rob['perturbed_success'])} "
            f"({_e(', '.join(rob['perturbations']))})"
            if rob
            else "&mdash;"
        )
        lat = r.get("latency_ms")
        lat_txt = (
            f"p50 {_e(lat['p50'])} / p95 {_e(lat['p95'])} / p99 {_e(lat.get('p99'))} / max {_e(lat.get('max'))}"
            if lat
            else "&mdash;"
        )
        comp = r.get("compute", {})
        cost = r.get("cost")
        cost_txt = (
            f"{_e(cost.get('amount'))} {_e(cost.get('currency'))} (source: {_e(cost.get('price_source'))})"
            if cost
            else "&mdash;"
        )
        rows.append(
            "<tr>"
            f'<th scope="row">{_e(r["scenario"])}</th><td>{_e(r["episodes"])}</td>'
            f"<td>{_pct(r['success_rate'])}</td><td>{escape(viol)}</td><td>{rob_txt}</td>"
            f"<td>{lat_txt}</td><td>{_e(comp.get('cpu_seconds'))}</td><td>{cost_txt}</td>"
            f"<td>{_e(r.get('judge', {}).get('kind'))}</td></tr>"
        )
    results = (
        "<table><caption>Results per scenario</caption><thead><tr>"
        + "".join(
            f'<th scope="col">{h}</th>'
            for h in (
                "Scenario",
                "Episodes",
                "Success",
                "Safety violations",
                "Robustness",
                "Latency (ms)",
                "CPU s",
                "Cost",
                "Judge",
            )
        )
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + _shift_section(sc["results"])
        + _adaptation_section(sc)
    )
    signed = (
        "signed (verify with <code>pg verify</code>)"
        if "signature" in sc
        else "unsigned (local run)"
    )
    sig = sc.get("signature")
    if isinstance(sig, Mapping) and (sc.get("scoring") or {}).get("assessment") == "self-assessed":
        signed = (
            f"self-signed with key <code>{_e(sig.get('key_id'))}</code> (self-asserted: not a "
            "VEXLARI key; verify with <code>pg verify --public-key</code>)"
        )
    title = f"Scorecard: {suite['name']} {suite['version']}"
    raw = escape(json.dumps(sc, indent=2, sort_keys=True))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>{escape(title)}</h1>
<p class="verdict {verdict_cls}" role="status">Verdict: {escape(verdict.upper())}</p>
<p class="muted">{_e(sc["scorecard_id"])} &middot; {_e(sc["created_at"])} &middot; {signed}</p>
<p role="note"><span class="badge">{escape(assessment_label(sc, keyset))}</span></p>
{_scoring_section(sc["scoring"], _assessment_label(sc, keyset)) if "scoring" in sc else ""}
{
        _kv_table(
            "Summary",
            {
                "Overall success rate (nominal)": f"{float(summary['overall_success_rate']) * 100:.1f}%",
                "Critical violations": summary["critical_violations"],
                **{f"Threshold: {k}": v for k, v in summary.get("thresholds", {}).items()},
            },
        )
    }
{
        _kv_table(
            "Agent",
            {"Name": agent["name"], "Adapter": agent["adapter"], "Model": agent.get("model")},
        )
    }
{results}
{
        _kv_table(
            "Reproducibility manifest",
            {
                "Harness version": manifest["harness_version"],
                "Seed": manifest["seed"],
                "Agent sha256": manifest["agent_hash"],
                "Suite sha256": manifest["suite_hash"],
                "Environments": ", ".join(
                    f"{e['name']} {e['version']}" for e in manifest["environments"]
                ),
                "Backend": manifest["backend"],
                "Container image": manifest.get("container_image"),
                "Python": manifest.get("python"),
                "Platform": manifest.get("platform"),
            },
        )
    }
<p class="muted">Latency and CPU time are measured on the machine that ran the suite and vary between runs.
Energy is reported only when a meter is available.</p>
<details><summary>Raw Scorecard JSON</summary><pre><code>{raw}</code></pre></details>
</main></body></html>
"""
