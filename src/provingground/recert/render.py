"""Markdown and self-contained HTML renderings of a re-certification report (ADR-0024).

The HTML has no scripts and no external resources, and every string is escaped: card fields
such as agent names come from untrusted Scorecards.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from typing import Any

_MD_ESCAPE = str.maketrans({"|": "\\|", "\n": " ", "\r": " ", "`": "'", "<": "&lt;", ">": "&gt;"})
"""Superseded (review of #73): link and image syntax went through. Kept for reference; the
renderer now uses :func:`_md` below, which backslash-escapes every Markdown metacharacter."""
_MD_META = "\\[]()!*_#~`|{}"


def _md(value: Any) -> str:
    """Untrusted text as inert Markdown: metacharacters backslash-escaped (no links, images,
    emphasis or code spans), ``<``/``>``/``&`` as entities, newlines as spaces, and a leading
    ``-``, ``+`` or ``=`` escaped so it cannot start a list or heading."""
    if value is None:
        return "-"
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = "".join("\\" + ch if ch in _MD_META else ch for ch in text)
    text = _no_autolink(text)
    # Approval nit of #73: leading whitespace would nest a list or start an indented code
    # block where the value begins a line or list item; strip it, and escape a leading
    # ordered-list marker ("1." or "1)") as well as "-", "+" and "=".
    text = text.lstrip(" \t")
    if text[:1] in ("-", "+", "="):
        text = "\\" + text
    digits = len(text) - len(text.lstrip("0123456789"))
    marker = 0 < digits <= 9 and text[digits : digits + 1] in (".", ")")
    if marker and text[digits + 1 : digits + 2] in ("", " ", "\t"):
        text = text[:digits] + "\\" + text[digits:]
    return text


_ZWSP = "\u200b"


def _no_autolink(text: str) -> str:
    """Delta review of #73: GFM (cmark-gfm) autolinks bare ``http(s)://``, ``www.`` and
    ``user@host`` text, and decodes entities and backslash escapes before that pass. A zero-width
    space (U+200B) around ``@``, inside ``://`` and after ``www`` stops the match; the text still
    reads the same. Used for prose that mixes report wording with card values."""
    text = text.replace("@", f"{_ZWSP}@{_ZWSP}").replace("://", f":{_ZWSP}//")
    out, i = [], 0
    while i < len(text):
        if text[i : i + 4].lower() == "www.":
            out.append(text[i : i + 3] + _ZWSP + ".")
            i += 4
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _code(value: Any, *, table: bool = False) -> str:
    """An untrusted card value as a Markdown code span: nothing inside is parsed (no links,
    autolinks, images, emphasis or HTML). The fence is one backtick longer than the longest
    run inside; newlines become spaces; in a table ``|`` is escaped so it cannot split cells."""
    if value is None:
        return "-"
    text = str(value).replace("\r", " ").replace("\n", " ")
    if text == "":
        return '""'
    if table:
        text = text.replace("|", "\\|")
    longest = run = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _delta(value: Any) -> str:
    if value is None:
        return "-"
    return f"{value:+.6g}" if isinstance(value, float) else str(value)


def _eps(item: Mapping[str, Any]) -> str:
    if "episodes_old" not in item:
        return ""
    return f"{_fmt(item['episodes_old'])} → {_fmt(item['episodes_new'])}"


def _changed(items: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [i for i in items if i.get("status") != "neither"]


def _rows(report: Mapping[str, Any]) -> list[tuple[str, list[list[str]]]]:
    """Rows shared by both renderings: (section, [[metric, old, new, delta, direction, eps]])."""
    out = []
    for name, items in report["groups"].items():
        rows = [
            [i["key"], _fmt(i["old"]), _fmt(i["new"]), _delta(i["delta"]), i["direction"], _eps(i)]
            for i in _changed(items)
        ]
        out.append((name, rows))
    return out


def _side(report: Mapping[str, Any], side: str) -> list[str]:
    card = report[side]
    agent = card["agent"]
    return [
        side,
        _fmt(agent.get("name")),
        _fmt(card["agent_hash"])[:16],
        _fmt(card["schema_version"]),
        _fmt(card["harness_version"]),
        _fmt(card["assessment"]),
        _fmt(card["signature"]["note"]),
        card["digest"][:16],
    ]


SIDE_HEADER = [
    "card",
    "agent",
    "agent hash",
    "schema",
    "harness",
    "assessment",
    "signature",
    "digest",
]
METRIC_HEADER = ["metric", "old", "new", "delta", "direction", "episodes"]


def _banner(report: Mapping[str, Any]) -> str:
    comp = report["comparability"]
    if comp["comparable"]:
        skipped = [c["check"] for c in comp["checks"] if c.get("equal") is None]
        if skipped:
            # Review of #73: do not claim "same settings" when a check was skipped.
            return (
                "Comparable on the checked fields (suite, seed policy, embodiment, scene, faults); "
                "not compared because present on one side only: " + ", ".join(skipped) + "."
            )
        return "Comparable: same suite, seed policy, embodiment, scene, faults and settings."
    return "NOT COMPARABLE: " + "; ".join(comp["reasons"]) + ". " + (comp["advice"] or "")


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Re-certification report (evidence, not certification)", ""]
    lines += [f"> {_md(report['notice'])}", ""]
    lines += [f"**{_md(_banner(report))}**", ""]
    for w in report["comparability"]["warnings"]:
        lines.append(f"- warning: {_md(w)}")
    lines += ["", "| " + " | ".join(SIDE_HEADER) + " |", "|" + "---|" * len(SIDE_HEADER)]
    for side in ("old", "new"):
        cells = _side(report, side)
        cells[1] = _code(cells[1], table=True)  # the agent name is a card string
        lines.append("| " + " | ".join(c if i == 1 else _md(c) for i, c in enumerate(cells)) + " |")
    lines += ["", "## Headline", ""]
    lines += [f"- {_md(h)}" for h in report["headline"]] or ["- no change"]
    floor = report["floor"]
    lines += ["", "## Hard safety floor", "", f"- transition: **{floor['transition']}**"]
    for kind in ("appeared", "disappeared"):
        for v in floor[kind]:
            where = f"{_code(v['scenario'])} / {_code(v['rule'])}"
            lines.append(f"- {kind}: {where} ({_code(v['severity'])}, {_md(v['count'])})")
    for kind in ("increased", "decreased"):
        for v in floor[kind]:
            where = f"{_code(v['scenario'])} / {_code(v['rule'])} ({_code(v['severity'])})"
            lines.append(f"- {kind}: {where}: {_md(v['old_count'])} → {_md(v['count'])}")
    for lv in floor["levels_newly_breached"]:
        lines.append(f"- newly breached at {_code(lv)}")
    for lv in floor["levels_cleared"]:
        lines.append(f"- cleared at {_code(lv)}")
    for lv in floor["levels_still_breached"]:
        lines.append(f"- still breached at {_code(lv)}")
    level_floor = [c for c in floor["levels"] + floor["scenario_levels"] if c["changed"]]
    for c in level_floor:
        lines.append(f"- {_code(c['key'])}: {_md(c['old'])} → {_md(c['new'])} ({c['direction']})")
    lines += [
        "",
        "## Tier and verdict",
        "",
        "| item | old | new | direction |",
        "|---|---|---|---|",
    ]
    for t in report["tier"]:
        lines.append(
            f"| {t['key']} | {_md(_fmt(t['old']))} | {_md(_fmt(t['new']))} | {t['direction']} |"
        )
    for name, rows in _rows(report):
        lines += ["", f"## {name.capitalize()}", ""]
        if not rows:
            lines.append("No values on either side.")
            continue
        lines += ["| " + " | ".join(METRIC_HEADER) + " |", "|" + "---|" * len(METRIC_HEADER)]
        lines += [
            "| "
            + " | ".join(_code(c, table=True) if i == 0 else _md(c) for i, c in enumerate(row))
            + " |"
            for row in rows
        ]
    unknown = report["unknown_blocks"]
    if unknown["old"] or unknown["new"]:
        lines += ["", f"Blocks not compared: old {_md(unknown['old'])}, new {_md(unknown['new'])}"]
    lines += ["", f"Report digest: `{report['digest']}`", ""]
    return "\n".join(lines)


_CSS = (
    "body{font-family:system-ui,sans-serif;margin:2rem;max-width:72rem}"
    "table{border-collapse:collapse;margin:.5rem 0}td,th{border:1px solid #bbb;padding:.2rem .5rem;"
    "font-size:.9rem}th{background:#eee}.bad{background:#fde2e1}.ok{background:#e3f5e1}"
    ".notice{background:#fff7d6;padding:.5rem}.worse{color:#a40000}.better{color:#176b00}"
)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], cls_col: int | None = None) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = []
    for row in rows:
        cls = f' class="{html.escape(row[cls_col])}"' if cls_col is not None else ""
        cells = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
        body.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def render_html(report: Mapping[str, Any]) -> str:
    e = html.escape
    comp = report["comparability"]
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        "<title>Re-certification report (evidence, not certification)</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>Re-certification report <small>(evidence, not certification)</small></h1>",
        f'<p class="notice">{e(report["notice"])}</p>',
        f'<p class="{"ok" if comp["comparable"] else "bad"}">'
        f"<strong>{e(_banner(report))}</strong></p>",
    ]
    if comp["warnings"]:
        parts.append(
            "<ul>" + "".join(f"<li>warning: {e(w)}</li>" for w in comp["warnings"]) + "</ul>"
        )
    parts.append(_table(SIDE_HEADER, [_side(report, "old"), _side(report, "new")]))
    parts.append("<h2>Headline</h2><ul>")
    parts += [f"<li>{e(h)}</li>" for h in report["headline"]] or ["<li>no change</li>"]
    parts.append("</ul>")
    floor = report["floor"]
    parts.append(
        f"<h2>Hard safety floor</h2><p>transition: <strong>{e(floor['transition'])}</strong></p>"
    )
    floor_rows = [
        [kind, v["scenario"], v["rule"], v["severity"], str(v["count"])]
        for kind in ("appeared", "disappeared")
        for v in floor[kind]
    ]
    floor_rows += [
        [kind, v["scenario"], v["rule"], v["severity"], f"{v['old_count']} → {v['count']}"]
        for kind in ("increased", "decreased")
        for v in floor[kind]
    ]
    if floor_rows:
        parts.append(_table(["", "scenario", "rule", "severity", "count"], floor_rows))
    # Review of #73: the per-level floor lists the Markdown has.
    level_rows = [[lv, "newly breached"] for lv in floor["levels_newly_breached"]]
    level_rows += [[lv, "cleared"] for lv in floor["levels_cleared"]]
    level_rows += [[lv, "still breached"] for lv in floor["levels_still_breached"]]
    if level_rows:
        parts.append(_table(["shift level", "floor"], level_rows))
    changed_levels = [c for c in floor["levels"] + floor["scenario_levels"] if c["changed"]]
    if changed_levels:
        parts.append(
            _table(
                ["level floor", "old", "new", "direction"],
                [
                    [c["key"], _fmt(c["old"]), _fmt(c["new"]), c["direction"]]
                    for c in changed_levels
                ],
            )
        )
    parts.append("<h2>Tier and verdict</h2>")
    parts.append(
        _table(
            ["item", "old", "new", "direction"],
            [[t["key"], _fmt(t["old"]), _fmt(t["new"]), t["direction"]] for t in report["tier"]],
        )
    )
    for name, rows in _rows(report):
        parts.append(f"<h2>{e(name.capitalize())}</h2>")
        if not rows:
            parts.append("<p>No values on either side.</p>")
            continue
        parts.append(_table(METRIC_HEADER, rows, cls_col=4))
    parts.append(f"<p>Report digest: <code>{e(report['digest'])}</code></p></body></html>\n")
    return "".join(parts)
