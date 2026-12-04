"""Hostile-input handling for capture bundles and scene files (ADR-0017 decision 2 and 5).

Everything in a customer bundle is untrusted. Files are addressed only by a strict relative
path (no absolute paths, no ``..``, no drive letters or URL schemes, no symlinks anywhere on
the path, regular files only), read with a size cap, and handed to MuJoCo as in-memory assets
so the simulator never touches the file system itself. XML is size-capped, must be UTF-8 and
is rejected if it has any markup declaration other than a comment or CDATA section
(``<!DOCTYPE``, ``<!ENTITY`` ...) before it is parsed. This is the same pre-screen the
embodiment importer uses; parsing then goes through ``defusedxml`` (DTDs forbidden) as a
second layer. The limits are engineering limits **[VALIDATE]**.

No function in this package opens a network connection.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DET

Element = Any  # a parsed element (defusedxml returns standard library elements)
MAX_XML_BYTES = 2 * 1024 * 1024
MAX_XML_ELEMENTS = 50_000
MAX_ASSET_BYTES = 64 * 1024 * 1024
MAX_TOTAL_ASSET_BYTES = 256 * 1024 * 1024
MAX_INPUT_BYTES = 4 * 1024 * 1024 * 1024
MAX_ASSET_COUNT = 512
_RELPATH = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$")
_DECL = re.compile(rb"<!(?!--|\[CDATA\[)")
_ENCODING = re.compile(rb"^\s*<\?xml[^>]*encoding\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
_CHUNK = 1024 * 1024


class BundleError(ValueError):
    """A bundle, scene file or reference is unsafe, too large, malformed or inconsistent."""


def check_relpath(path: object) -> str:
    """Return ``path`` if it is a safe bundle-relative path, else raise :class:`BundleError`."""
    if not isinstance(path, str) or not path or len(path) > 255:
        raise BundleError("path must be a non-empty string of at most 255 characters")
    if path.startswith("/") or "\\" in path or ":" in path or "\x00" in path:
        raise BundleError(f"absolute or non-portable path refused: {path[:80]!r}")
    if any(part in {"", ".", ".."} for part in path.split("/")):
        raise BundleError(f"path with '.', '..' or empty parts refused: {path[:80]!r}")
    if not _RELPATH.match(path):
        raise BundleError(f"path has characters outside [A-Za-z0-9._-/]: {path[:80]!r}")
    return path


def bundle_root(root: Path) -> Path:
    """The bundle directory itself (the user's own argument may be reached through a link)."""
    p = Path(root)
    if not p.is_dir():
        raise BundleError(f"bundle is not a directory: {p}")
    return p.resolve()


def _open_regular(root: Path, rel: str) -> int:
    """Open ``rel`` under ``root`` read-only; refuse symlinks on any component and non-files."""
    check_relpath(rel)
    cur = root
    parts = rel.split("/")
    for i, part in enumerate(parts):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError as exc:
            raise BundleError(f"file not found in bundle: {rel}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise BundleError(f"symlink refused: {rel}")
        last = i == len(parts) - 1
        if last and not stat.S_ISREG(st.st_mode):
            raise BundleError(f"not a regular file: {rel}")
        if not last and not stat.S_ISDIR(st.st_mode):
            raise BundleError(f"not a directory on path: {rel}")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(cur, flags)
    except OSError as exc:
        raise BundleError(f"cannot open {rel}: {exc.strerror}") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):  # swapped between lstat and open
        os.close(fd)
        raise BundleError(f"not a regular file: {rel}")
    return fd


def read_file(root: Path, rel: str, *, max_bytes: int = MAX_ASSET_BYTES) -> bytes:
    """Read a bundle file fully, refusing files larger than ``max_bytes``."""
    fd = _open_regular(root, rel)
    with os.fdopen(fd, "rb") as fh:
        if os.fstat(fh.fileno()).st_size > max_bytes:
            raise BundleError(f"file exceeds {max_bytes} bytes: {rel}")
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise BundleError(f"file exceeds {max_bytes} bytes: {rel}")
    return data


def hash_file(root: Path, rel: str, *, max_bytes: int = MAX_INPUT_BYTES) -> tuple[str, int]:
    """Stream-hash a bundle file (SHA-256 hex, size) without loading it into memory."""
    fd = _open_regular(root, rel)
    digest, size = hashlib.sha256(), 0
    with os.fdopen(fd, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            size += len(chunk)
            if size > max_bytes:
                raise BundleError(f"file exceeds {max_bytes} bytes: {rel}")
            digest.update(chunk)
    return digest.hexdigest(), size


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_xml(raw: bytes, *, max_bytes: int = MAX_XML_BYTES) -> Element:
    """Parse untrusted XML after the pre-screen described in the module docstring."""
    if len(raw) > max_bytes:
        raise BundleError(f"XML file exceeds {max_bytes} bytes")
    data = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    if data.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in data:
        raise BundleError("only UTF-8 XML is accepted")
    enc = _ENCODING.match(data)
    if enc and enc.group(1).decode("ascii", "replace").lower() not in {"utf-8", "utf8"}:
        raise BundleError("only UTF-8 XML is accepted")
    if _DECL.search(data):
        raise BundleError(
            "XML markup declarations (DOCTYPE, ENTITY, ...) are not allowed: "
            "rejected to prevent XXE and entity expansion"
        )
    try:
        root = DET.fromstring(data, forbid_dtd=True)
    except DET.ParseError as exc:
        raise BundleError(f"malformed XML: {str(exc)[:200]}") from exc
    except ValueError as exc:  # defusedxml's DTD / entity / external reference errors
        raise BundleError(f"unsafe XML rejected: {type(exc).__name__}") from exc
    for count, _ in enumerate(root.iter(), 1):
        if count > MAX_XML_ELEMENTS:
            raise BundleError(f"XML has more than {MAX_XML_ELEMENTS} elements")
    return root
