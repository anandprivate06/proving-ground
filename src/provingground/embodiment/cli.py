"""``pg embodiment`` commands: ``check`` (validate + hash) and ``import`` (URDF/MJCF skeleton)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from provingground.embodiment.importers import (
    MAX_XML_BYTES,
    import_mjcf,
    import_schematic,
    import_urdf,
)
from provingground.embodiment.manifest import EmbodimentError, load_embodiment

_IMPORTERS = {"urdf": import_urdf, "mjcf": import_mjcf, "schematic": import_schematic}


def cmd_check(args: argparse.Namespace) -> int:
    try:
        emb = load_embodiment(args.path)
    except EmbodimentError as exc:
        for line in exc.errors[:20]:
            print(f"error: {line}", file=sys.stderr)
        return 1
    doc = emb.document
    summary: dict[str, Any] = {
        "name": emb.name,
        "version": emb.version,
        "source": doc["source"],
        "components": len(doc["components"]),
        "connections": len(doc.get("connections", [])),
        "sha256": emb.sha256,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"{args.path}: valid embodiment manifest {emb.name} {emb.version} "
            f"({summary['components']} components, {summary['connections']} connections); "
            f"sha256={emb.sha256}"
        )
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    with Path(args.path).open("rb") as fh:
        raw = fh.read(MAX_XML_BYTES + 1)
    doc = _IMPORTERS[args.source](raw)
    text = json.dumps(doc, indent=2) + "\n"
    if args.out in (None, "-"):
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} (skeleton: review every value, [VALIDATE])", file=sys.stderr)
    return 0


def add_embodiment_commands(sub: Any) -> None:
    em = sub.add_parser("embodiment", help="embodiment manifest commands (ADR-0016)")
    em_sub = em.add_subparsers(dest="embodiment_cmd", required=True)
    ck = em_sub.add_parser("check", help="validate a manifest and print its canonical hash")
    ck.add_argument("path", type=Path)
    ck.add_argument("--json", action="store_true", help="machine-readable output")
    ck.set_defaults(func=cmd_check)
    im = em_sub.add_parser(
        "import", help="build a manifest skeleton from URDF or MJCF (review it: [VALIDATE])"
    )
    im.add_argument("--from", dest="source", required=True, choices=sorted(_IMPORTERS))
    im.add_argument("path", type=Path)
    im.add_argument("--out", help="write here instead of stdout")
    im.set_defaults(func=cmd_import)
