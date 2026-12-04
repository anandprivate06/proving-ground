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
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DET

Element = Any  # a parsed element (defusedxml returns standard library elements)
MAX_XML_BYTES = 2 * 1024 * 1024
MAX_XML_ELEMENTS = 50_000
MAX_ASSET_BYTES = 64 * 1024 * 1024
MAX_TOTAL_ASSET_BYTES = 256 * 1024 * 1024
MAX_INPUT_BYTES = 4 * 1024 * 1024 * 1024
MAX_TOTAL_INPUT_BYTES = 16 * 1024 * 1024 * 1024
MAX_ASSET_COUNT = 256  # equals maxItems of ``inputs`` in schema/capture.v0.schema.json
_RELPATH = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$")
_DECL = re.compile(rb"<!(?!--|\[CDATA\[)")
_ENCODING = re.compile(rb"^\s*<\?xml[^>]*encoding\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
_CHUNK = 1024 * 1024
_RESERVED = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


class BundleError(ValueError):
    """A bundle, scene file or reference is unsafe, too large, malformed or inconsistent."""


def check_relpath(path: object) -> str:
    """Return ``path`` if it is a safe bundle-relative path, else raise :class:`BundleError`.

    Beyond the character allowlist, parts may not end in a dot (Windows silently drops it, so
    ``a.obj.`` and ``a.obj`` would be the same file) and may not be Windows device names.
    """
    if not isinstance(path, str) or not path or len(path) > 255:
        raise BundleError("path must be a non-empty string of at most 255 characters")
    if path.startswith("/") or "\\" in path or ":" in path or "\x00" in path:
        raise BundleError(f"absolute or non-portable path refused: {path[:80]!r}")
    if any(part in {"", ".", ".."} for part in path.split("/")):
        raise BundleError(f"path with '.', '..' or empty parts refused: {path[:80]!r}")
    if not _RELPATH.match(path):
        raise BundleError(f"path has characters outside [A-Za-z0-9._-/]: {path[:80]!r}")
    for part in path.split("/"):
        if part.endswith(".") or part.split(".")[0].lower() in _RESERVED:
            raise BundleError(
                f"non-portable path part refused (trailing dot or device name): {part!r}"
            )
    return path


def check_unique_paths(paths: Iterable[str]) -> None:
    """Refuse paths that differ only by case: they are one file on case-insensitive systems."""
    seen: dict[str, str] = {}
    for p in paths:
        folded = p.casefold()
        if folded in seen and seen[folded] != p:
            raise BundleError(f"paths differ only by case: {seen[folded]!r} and {p!r}")
        seen[folded] = p


def bundle_root(root: Path) -> Path:
    """The bundle directory itself (the user's own argument may be reached through a link)."""
    p = Path(root)
    if not p.is_dir():
        raise BundleError(f"bundle is not a directory: {p}")
    return p.resolve()


def _require_dir_fd() -> None:
    if os.open not in os.supports_dir_fd:  # pragma: no cover - non-POSIX platforms
        raise BundleError("this platform lacks dir_fd support; refusing to read bundles")


def _open_dir_component(dir_fd: int, part: str, rel: str) -> int:
    """Open sub-directory ``part`` of ``dir_fd`` without following links."""
    try:
        return os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except FileNotFoundError as exc:
        raise BundleError(f"file not found in bundle: {rel}") from exc
    except OSError as exc:
        try:
            st = os.stat(part, dir_fd=dir_fd, follow_symlinks=False)
        except OSError:
            st = None
        if st is not None and stat.S_ISLNK(st.st_mode):
            raise BundleError(f"symlink refused: {rel}") from exc
        raise BundleError(f"not a directory on path: {rel}") from exc


def _open_regular(root: Path, rel: str) -> int:
    """Open ``rel`` under ``root`` read-only through a ``dir_fd`` walk.

    Every component is opened relative to its parent with ``O_NOFOLLOW`` (and ``O_DIRECTORY``
    for directories), so a symlink swapped in after the check cannot redirect the walk outside
    the bundle (no check-then-open race). The final file must be a regular file with a single
    hard link (a hard link to a file outside the bundle is refused).
    """
    check_relpath(rel)
    _require_dir_fd()
    parts = rel.split("/")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            nxt = _open_dir_component(fd, part, rel)
            os.close(fd)
            fd = nxt
        try:
            out = os.open(
                parts[-1],
                os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0),
                dir_fd=fd,
            )
        except FileNotFoundError as exc:
            raise BundleError(f"file not found in bundle: {rel}") from exc
        except OSError as exc:
            try:
                st = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
            except OSError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise BundleError(f"symlink refused: {rel}") from exc
            raise BundleError(f"cannot open {rel}: {exc.strerror}") from exc
    finally:
        os.close(fd)
    st = os.fstat(out)
    if not stat.S_ISREG(st.st_mode):
        os.close(out)
        raise BundleError(f"not a regular file: {rel}")
    if st.st_nlink > 1:
        os.close(out)
        raise BundleError(f"hard-linked file refused: {rel}")
    return out


def write_file(root: Path, rel: str, data: bytes) -> None:
    """Write ``data`` to ``rel`` under ``root`` without following symlinks.

    ``root`` itself must not be a symlink (it is created if missing). Directories are created
    and walked with ``dir_fd``/``O_NOFOLLOW``; an existing symlink, non-regular file or
    hard-linked file at the target is refused instead of being written through.
    """
    check_relpath(rel)
    _require_dir_fd()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if stat.S_ISLNK(os.lstat(root).st_mode):
        raise BundleError(f"output directory is a symlink: {root}")
    parts = rel.split("/")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, 0o700, dir_fd=fd)
            except FileExistsError:
                pass
            nxt = _open_dir_component(fd, part, rel)
            os.close(fd)
            fd = nxt
        try:
            out = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        except OSError as exc:
            raise BundleError(
                f"cannot write {rel} (symlink or not writable): {exc.strerror}"
            ) from exc
    finally:
        os.close(fd)
    with os.fdopen(out, "wb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise BundleError(f"refusing to overwrite a non-regular or hard-linked file: {rel}")
        fh.truncate(0)
        fh.write(data)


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


REFUSED_ELEMENTS = frozenset({"include", "model", "attach"})
REFUSED_ATTRS = frozenset({"meshdir", "texturedir", "assetdir", "library"})


def file_references(root: Element) -> list[str]:
    """Validated relative paths of every file a scene (MJCF or URDF) refers to.

    Any attribute named ``file...`` (MJCF) or ``filename`` (URDF) is a reference. Constructs
    that make MuJoCo open further files with their own path rules are refused outright:
    ``<include>``, ``<model>`` (an asset holding a nested model) and ``<attach>`` (which
    instantiates one), and the ``meshdir``, ``texturedir``, ``assetdir`` and ``library``
    attributes (which re-root or add lookup paths). A nested MJCF would otherwise be compiled
    without these checks, and could name absolute paths.
    """
    refs: list[str] = []
    for el in root.iter():
        if el.tag in REFUSED_ELEMENTS:
            raise BundleError(f"<{el.tag}> is not supported: flatten the scene into one file")
        bad = REFUSED_ATTRS & set(el.attrib)
        if bad:
            raise BundleError(f"{sorted(bad)[0]} is not supported: use paths relative to the file")
        for key, value in el.attrib.items():
            if key.startswith("file"):
                refs.append(check_relpath(value))
    return refs
