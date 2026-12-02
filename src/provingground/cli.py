"""`pg` command line (Phase 1: version + schema validation only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from provingground import __version__
from provingground.scorecard import validate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pg", description="VEXLARI Proving Ground")
    parser.add_argument("--version", action="version", version=f"pg {__version__}")
    sub = parser.add_subparsers(dest="cmd")
    v = sub.add_parser("validate", help="validate a Scorecard JSON file against schema v0")
    v.add_argument("path", type=Path)
    sub.add_parser("run", help="run a suite (implemented in Phase 2)")
    args = parser.parse_args(argv)

    if args.cmd == "validate":
        validate(json.loads(args.path.read_text()))
        print(f"{args.path}: valid Scorecard v0")
        return 0
    if args.cmd == "run":
        print("pg run is implemented in Phase 2.", file=sys.stderr)
        return 2
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
