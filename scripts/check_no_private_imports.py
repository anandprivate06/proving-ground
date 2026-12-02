"""Fail if the public repo references the private cloud package or private paths."""

import pathlib
import re
import sys

FORBIDDEN = re.compile(r"provingground_cloud|proving-ground-cloud|from\s+cloud\b|import\s+cloud\b")
bad = [
    f"{p}:{i}"
    for p in pathlib.Path("src").rglob("*.py")
    for i, line in enumerate(p.read_text().splitlines(), 1)
    if FORBIDDEN.search(line)
]
if bad:
    print("Private code referenced from the public package:\n" + "\n".join(bad))
    sys.exit(1)
print("ok: no private imports")
