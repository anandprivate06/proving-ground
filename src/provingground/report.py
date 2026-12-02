"""Self-contained, accessible HTML report for a Scorecard (no external assets; all content escaped)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from html import escape
from typing import Any

CSS = """
:root{color-scheme:light dark;--fg:#111;--bg:#fff;--muted:#555;--line:#ccc;--pass:#0a6b2b;--fail:#a40e0e;--inc:#7a5300}
@media (prefers-color-scheme:dark){:root{--fg:#eee;--bg:#121212;--muted:#bbb;--line:#444;--pass:#5fd38a;--fail:#ff8a80;--inc:#ffd27a}}
body{font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:var(--bg);max-width:72rem;margin:0 auto;padding:1rem}
table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid var(--line);padding:.4rem .6rem;text-align:left;vertical-align:top}
caption{text-align:left;font-weight:600;padding:.4rem 0}code{font-family:ui-monospace,monospace;word-break:break-all}
.verdict{font-size:1.4rem;font-weight:700}.pass{color:var(--pass)}.fail{color:var(--fail)}.inconclusive{color:var(--inc)}
.muted{color:var(--muted)}a:focus,summary:focus{outline:3px solid currentColor}
"""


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


def render_html(sc: Mapping[str, Any]) -> str:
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
    )
    signed = (
        "signed (verify with <code>pg verify</code>)"
        if "signature" in sc
        else "unsigned (local run)"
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
