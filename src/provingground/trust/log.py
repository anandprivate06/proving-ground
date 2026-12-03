"""Append-only transparency log: RFC 6962 / RFC 9162 Merkle tree hashing and proof checks.

Hashing (RFC 6962 section 2.1, unchanged in RFC 9162 section 2.1.1), with SHA-256:

- empty tree: ``SHA-256("")``;
- leaf: ``SHA-256(0x00 || leaf_input)``;
- interior node: ``SHA-256(0x01 || left || right)``.

The distinct prefixes (domain separation) stop a leaf from being passed off as an interior
node (second-preimage attack on the tree).

Verification follows the algorithms in RFC 9162 section 2.1.3.2 (inclusion) and 2.1.4.2
(consistency). Tree construction and proof generation (``merkle_root``, ``inclusion_proof``,
``consistency_proof``) are the reference definitions of RFC 6962 sections 2.1, 2.1.1 and
2.1.2, provided for tests and for anyone running their own log; they hold leaf hashes in
memory.

A signed tree head (STH) commits to the whole log at one size. Format ``vexlari-sth/1``::

    {"format": "vexlari-sth/1", "log": "vexlari-proving-log-1",
     "origin": "proving.vexlari.tech/log/1", "tree_size": 42,
     "root_hash": "<64 hex>", "timestamp": "2026-12-03T00:00:00Z",
     "signature": {"alg": "ES256", "key_id": "...", "value": "<base64url>"}}

The signature uses the Scorecard envelope: it covers the RFC 8785 canonical JSON of the
document without ``signature`` and is checked against the pinned VEXLARI keyset.

Log entries (leaf inputs) carry hashes and identifiers only, never Scorecards, traces or
personal data (format ``vexlari-log-entry/1``, see docs/trust/transparency-log.md); the leaf
input is the RFC 8785 canonical JSON of the entry. v1 changes are additive only: unknown
members are allowed and hashed with the rest.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from provingground.jcs import canonicalize
from provingground.trust import (
    ALGS,
    PURPOSE_STH,
    Keyset,
    TrustError,
    verify_pinned_document,
)
from provingground.trust._codec import parse_datetime_stamp, parse_hex32

STH_FORMAT = "vexlari-sth/1"
ENTRY_FORMAT = "vexlari-log-entry/1"
# The VEXLARI log: its name (the STH ``log`` member) and origin.
LOG_NAME = "vexlari-proving-log-1"
LOG_ORIGIN = "proving.vexlari.tech/log/1"
LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
MAX_TREE_SIZE = 2**63 - 1
# A proof for a tree of fewer than 2**63 leaves has at most 63 hashes (inclusion) or
# 2 * 63 (consistency, a loose bound); anything longer is malformed.
MAX_PATH = 128
MAX_LOG_NAME = 256
EMPTY_ROOT = hashlib.sha256(b"").digest()


class LogError(ValueError):
    """A malformed or failing proof, or a bad signed tree head."""


def leaf_hash(leaf_input: bytes) -> bytes:
    return hashlib.sha256(LEAF_PREFIX + leaf_input).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def check_entry(entry: Mapping[str, Any]) -> None:
    """Check the required members of a ``vexlari-log-entry/1`` entry (extra members allowed)."""
    if not isinstance(entry, Mapping) or entry.get("format") != ENTRY_FORMAT:
        raise LogError(f"log entry must declare format {ENTRY_FORMAT!r}")
    try:
        for name in ("scorecard_sha256", "agent_hash"):
            parse_hex32(entry.get(name), name)
        suite = entry.get("suite")
        if not isinstance(suite, Mapping):
            raise ValueError("suite must be an object with name, version and sha256")
        parse_hex32(suite.get("sha256"), "suite.sha256")
        for name in ("name", "version"):
            if not isinstance(suite.get(name), str) or not suite[name]:
                raise ValueError(f"suite.{name} must be a non-empty string")
        for name in ("credential_id", "assessment"):
            if not isinstance(entry.get(name), str) or not entry[name]:
                raise ValueError(f"{name} must be a non-empty string")
        tier = entry.get("tier")
        if isinstance(tier, bool) or not isinstance(tier, int) or not 0 <= tier <= 3:
            raise ValueError("tier must be an integer from 0 to 3")
        issued = entry.get("issued")
        if not isinstance(issued, str) or not issued.endswith("Z"):
            raise ValueError("issued must be an RFC 3339 UTC date-time ending in Z")
        parse_datetime_stamp(issued, "issued")
        index = entry.get("status_list_index")
        if not isinstance(index, str) or not index.isascii() or not index.isdigit():
            raise ValueError("status_list_index must be a base-10 integer string")
    except ValueError as exc:
        raise LogError(f"log entry: {exc}") from None


def entry_leaf_hash(entry: Mapping[str, Any]) -> bytes:
    """Leaf hash of a ``vexlari-log-entry/1`` entry (RFC 8785 canonical JSON as leaf input)."""
    check_entry(entry)
    return leaf_hash(canonicalize(dict(entry)))


# --- reference construction (RFC 6962 section 2.1) -------------------------------------


def _split(n: int) -> int:
    """Largest power of two strictly less than ``n`` (n >= 2)."""
    return 1 << ((n - 1).bit_length() - 1)


def merkle_root(leaf_hashes: Sequence[bytes]) -> bytes:
    n = len(leaf_hashes)
    if n == 0:
        return EMPTY_ROOT
    if n == 1:
        return leaf_hashes[0]
    k = _split(n)
    return node_hash(merkle_root(leaf_hashes[:k]), merkle_root(leaf_hashes[k:]))


def inclusion_proof(leaf_hashes: Sequence[bytes], index: int) -> list[bytes]:
    """PATH(m, D[n]) of RFC 6962 section 2.1.1."""
    n = len(leaf_hashes)
    if not 0 <= index < n:
        raise LogError("leaf index out of range")
    if n == 1:
        return []
    k = _split(n)
    if index < k:
        return [*inclusion_proof(leaf_hashes[:k], index), merkle_root(leaf_hashes[k:])]
    return [*inclusion_proof(leaf_hashes[k:], index - k), merkle_root(leaf_hashes[:k])]


def consistency_proof(leaf_hashes: Sequence[bytes], first: int) -> list[bytes]:
    """PROOF(m, D[n]) of RFC 6962 section 2.1.2 (empty when m is 0 or n)."""
    n = len(leaf_hashes)
    if not 0 <= first <= n:
        raise LogError("first tree size out of range")
    if first in (0, n):
        return []
    return _subproof(first, leaf_hashes, True)


def _subproof(m: int, leaves: Sequence[bytes], complete: bool) -> list[bytes]:
    n = len(leaves)
    if m == n:
        return [] if complete else [merkle_root(leaves)]
    k = _split(n)
    if m <= k:
        return [*_subproof(m, leaves[:k], complete), merkle_root(leaves[k:])]
    return [*_subproof(m - k, leaves[k:], False), merkle_root(leaves[:k])]


# --- verification (RFC 9162 sections 2.1.3.2 and 2.1.4.2) ------------------------------


def _check_size(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_TREE_SIZE:
        raise LogError(f"{what} must be an integer between 0 and 2**63-1")
    return value


def _check_path(path: Sequence[bytes]) -> None:
    if len(path) > MAX_PATH:
        raise LogError(f"proof has more than {MAX_PATH} hashes")
    if any(not isinstance(p, bytes) or len(p) != 32 for p in path):
        raise LogError("proof hashes must be 32 bytes")


def root_from_inclusion_proof(
    leaf_index: int, tree_size: int, leaf: bytes, path: Sequence[bytes]
) -> bytes:
    """The root implied by an inclusion proof, or :class:`LogError` if it is malformed."""
    _check_size(leaf_index, "leaf_index")
    _check_size(tree_size, "tree_size")
    _check_path(path)
    if len(leaf) != 32:
        raise LogError("leaf hash must be 32 bytes")
    if leaf_index >= tree_size:
        raise LogError("leaf_index must be smaller than tree_size")
    fn, sn, r = leaf_index, tree_size - 1, leaf
    for p in path:
        if sn == 0:
            raise LogError("inclusion proof is too long")
        if fn & 1 or fn == sn:
            r = node_hash(p, r)
            while not fn & 1 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    if sn != 0:
        raise LogError("inclusion proof is too short")
    return r


def verify_inclusion(
    leaf_index: int, tree_size: int, leaf: bytes, path: Sequence[bytes], root: bytes
) -> None:
    """Raise :class:`LogError` unless ``leaf`` is at ``leaf_index`` in the tree with ``root``."""
    if root_from_inclusion_proof(leaf_index, tree_size, leaf, path) != root:
        raise LogError("inclusion proof does not lead to the root hash")


def verify_consistency(
    first_size: int,
    second_size: int,
    first_root: bytes,
    second_root: bytes,
    path: Sequence[bytes],
) -> None:
    """Raise :class:`LogError` unless the tree at ``second_size`` extends the one at
    ``first_size`` (append-only: no entry of the first tree was changed or removed)."""
    _check_size(first_size, "tree_size_1")
    _check_size(second_size, "tree_size_2")
    _check_path(path)
    if len(first_root) != 32 or len(second_root) != 32:
        raise LogError("root hashes must be 32 bytes")
    if first_size > second_size:
        raise LogError("tree_size_1 must not exceed tree_size_2")
    if first_size == 0 and first_root != EMPTY_ROOT:
        raise LogError("a tree of size 0 must have the empty-tree root hash")
    if first_size == second_size:
        if path:
            raise LogError("consistency proof between equal sizes must be empty")
        if first_root != second_root:
            raise LogError("equal tree sizes with different root hashes")
        return
    if first_size == 0:
        if path:
            raise LogError("consistency proof from the empty tree must be empty")
        return  # every tree extends the empty tree
    if not path:
        raise LogError("consistency proof is empty")
    hashes = list(path)
    if first_size & (first_size - 1) == 0:  # exact power of two
        hashes.insert(0, first_root)
    fn, sn = first_size - 1, second_size - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = hashes[0]
    for c in hashes[1:]:
        if sn == 0:
            raise LogError("consistency proof is too long")
        if fn & 1 or fn == sn:
            fr = node_hash(c, fr)
            sr = node_hash(c, sr)
            while not fn & 1 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    if sn != 0:
        raise LogError("consistency proof is too short")
    if fr != first_root:
        raise LogError("consistency proof does not lead to the first root hash")
    if sr != second_root:
        raise LogError("consistency proof does not lead to the second root hash")


# --- documents --------------------------------------------------------------------------


@dataclass(frozen=True)
class SignedTreeHead:
    log: str
    tree_size: int
    root_hash: bytes
    timestamp: datetime
    key_id: str
    key_source: str  # "pinned" or "supplied"


def parse_path(value: object, what: str) -> list[bytes]:
    if not isinstance(value, list) or len(value) > MAX_PATH:
        raise LogError(f"{what} must be a list of at most {MAX_PATH} hex hashes")
    try:
        return [parse_hex32(v, what) for v in value]
    except ValueError as exc:
        raise LogError(str(exc)) from None


def verify_sth(
    doc: Mapping[str, Any],
    *,
    keyset: Keyset | None = None,
    public_key_pem: bytes | None = None,
) -> SignedTreeHead:
    """Check an STH's shape and signature (pinned keyset unless ``public_key_pem`` is given)."""
    from provingground.verify import SignatureError, verify_scorecard

    if not isinstance(doc, Mapping) or doc.get("format") != STH_FORMAT:
        raise LogError(f"signed tree head must declare format {STH_FORMAT!r}")
    allowed = {"format", "log", "origin", "tree_size", "root_hash", "timestamp", "signature"}
    extra = set(doc) - allowed
    if extra:
        raise LogError(f"unknown STH members: {', '.join(sorted(extra))[:200]}")
    log, origin = doc.get("log"), doc.get("origin")
    for name, value in (("log", log), ("origin", origin)):
        if not isinstance(value, str) or not 0 < len(value) <= MAX_LOG_NAME:
            raise LogError(
                f"STH {name} must be a non-empty string of at most {MAX_LOG_NAME} characters"
            )
    log = str(log)
    size = _check_size(doc.get("tree_size"), "tree_size")
    try:
        root = parse_hex32(doc.get("root_hash"), "root_hash")
        ts = parse_datetime_stamp(doc.get("timestamp"), "timestamp")
    except ValueError as exc:
        raise LogError(str(exc)) from None
    if size == 0 and root != EMPTY_ROOT:
        raise LogError("an STH of size 0 must carry the empty-tree root hash")
    sig = doc.get("signature")
    if not isinstance(sig, Mapping) or sig.get("alg") not in ALGS:
        raise LogError(f"STH signature alg must be one of {', '.join(ALGS)}")
    if public_key_pem is None:
        if (log, origin) != (LOG_NAME, LOG_ORIGIN):
            raise LogError(f"a VEXLARI STH must be for log {LOG_NAME!r} with origin {LOG_ORIGIN!r}")
        try:
            key_id = verify_pinned_document(
                doc, keyset, what="a signed tree head", purpose=PURPOSE_STH
            )
        except TrustError as exc:
            raise LogError(str(exc)) from None
        source = "pinned"
    else:
        try:
            key_id = verify_scorecard(doc, public_key_pem)
        except (SignatureError, ValueError, TypeError) as exc:
            raise LogError(f"STH signature does not verify: {exc}") from None
        source = "supplied"
    return SignedTreeHead(log, size, root, ts, key_id, source)


def parse_inclusion_proof(doc: Mapping[str, Any]) -> tuple[int, int, list[bytes]]:
    """``{"leaf_index", "tree_size", "inclusion_path"}`` (RFC 9162 section 4.12 names)."""
    if not isinstance(doc, Mapping):
        raise LogError("inclusion proof must be a JSON object")
    return (
        _check_size(doc.get("leaf_index"), "leaf_index"),
        _check_size(doc.get("tree_size"), "tree_size"),
        parse_path(doc.get("inclusion_path"), "inclusion_path"),
    )


def parse_consistency_proof(doc: Mapping[str, Any]) -> tuple[int, int, list[bytes]]:
    """``{"tree_size_1", "tree_size_2", "consistency_path"}`` (RFC 9162 section 4.11 names)."""
    if not isinstance(doc, Mapping):
        raise LogError("consistency proof must be a JSON object")
    return (
        _check_size(doc.get("tree_size_1"), "tree_size_1"),
        _check_size(doc.get("tree_size_2"), "tree_size_2"),
        parse_path(doc.get("consistency_path"), "consistency_path"),
    )
