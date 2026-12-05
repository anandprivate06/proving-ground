"""``pg recert OLD NEW``: the Scorecard diff / re-certification report (ADR-0024)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from provingground._json import loads_bounded
from provingground.recert.diff import compare_scorecards
from provingground.recert.render import render_html, render_markdown

MAX_SCORECARD_BYTES = 64 * 2**20
SCORECARD_MAX_DEPTH = 32
MAX_KEY_BYTES = 64 * 1024
"""Largest public-key file read (review of #73) [VALIDATE]."""
EXIT_NOT_COMPARABLE = 3
"""Exit status when the report was written but the cards are not comparable."""


def _load(path: Path) -> dict[str, Any]:
    """Read an untrusted Scorecard: size-capped, nesting-capped, finite numbers only."""
    with path.open("rb") as fh:
        raw = fh.read(MAX_SCORECARD_BYTES + 1)
    doc = loads_bounded(
        raw, max_bytes=MAX_SCORECARD_BYTES, max_depth=SCORECARD_MAX_DEPTH, finite_only=True
    )
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: a Scorecard must be a JSON object")
    return doc


def _read_key(path: Path | None) -> bytes | None:
    if path is None:
        return None
    with path.open("rb") as fh:
        raw = fh.read(MAX_KEY_BYTES + 1)
    if len(raw) > MAX_KEY_BYTES:
        raise ValueError(f"{path}: a public key file exceeds {MAX_KEY_BYTES} bytes")
    return raw


def cmd_recert(args: argparse.Namespace) -> int:
    report = compare_scorecards(
        _load(args.old),
        _load(args.new),
        old_public_key=_read_key(args.public_key_old),
        new_public_key=_read_key(args.public_key_new),
        created_at=args.created_at,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.md:
        Path(args.md).write_text(render_markdown(report), encoding="utf-8")
    if args.html:
        Path(args.html).write_text(render_html(report), encoding="utf-8")
    if not (args.json or args.md or args.html):
        sys.stdout.write(render_markdown(report))
    comp = report["comparability"]
    if comp["comparable"]:
        print("comparable; evidence, not certification", file=sys.stderr)
    else:
        print("NOT COMPARABLE: " + "; ".join(comp["reasons"]), file=sys.stderr)
    for line in report["headline"]:
        print(f"  {line}", file=sys.stderr)
    return 0 if comp["comparable"] else EXIT_NOT_COMPARABLE


def add_recert_commands(sub: Any) -> None:
    rc = sub.add_parser(
        "recert",
        help="compare two Scorecards of two policy versions (re-certification report, ADR-0024)",
    )
    rc.add_argument("old", type=Path, help="Scorecard of the earlier policy")
    rc.add_argument("new", type=Path, help="Scorecard of the new policy")
    rc.add_argument("--public-key-old", type=Path, help="PEM key to check the old card's signature")
    rc.add_argument("--public-key-new", type=Path, help="PEM key to check the new card's signature")
    rc.add_argument("--json", help="write the JSON report here")
    rc.add_argument("--md", help="write the Markdown report here")
    rc.add_argument("--html", help="write the self-contained HTML report here")
    rc.add_argument(
        "--created-at",
        metavar="TIMESTAMP",
        help="record this RFC 3339 time (omitted by default: reproducible)",
    )
    rc.set_defaults(func=cmd_recert)
