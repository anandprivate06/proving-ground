"""Pinned VEXLARI verification keys (``vexlari_keys.json``, shipped in the package).

A Scorecard with ``scoring.assessment: vexlari-verified`` is accepted only if its signature
verifies against a key in this keyset whose ``key_id`` matches the signature's ``key_id``.
Anyone can sign with their own key; only these keys back a VEXLARI-verified claim.

Format (``format: vexlari-keyset/1``)::

    {"format": "vexlari-keyset/1", "issuer": "...", "keys": [
        {"key_id": "vexlari-prod-1", "alg": "ES256",
         "public_key_pem": "-----BEGIN PUBLIC KEY-----\\n...", "status": "active"}]}

``status`` is ``active`` or ``retired`` (retired keys still verify Scorecards they signed).
The keyset ships **empty** until the hosted service's production key exists; it is changed
only by a reviewed release. There is deliberately no environment variable or config file
override: tests and tools pass a keyset explicitly (the ``keyset`` parameters).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any

KEYSET_FORMAT = "vexlari-keyset/1"
ALGS = ("ES256", "PS256")


class TrustError(ValueError):
    """A VEXLARI-verified claim that is not backed by a pinned key, or a malformed keyset."""


@dataclass(frozen=True)
class PinnedKey:
    key_id: str
    alg: str
    public_key_pem: bytes
    status: str = "active"


Keyset = Mapping[str, PinnedKey]


def parse_keyset(doc: Mapping[str, Any]) -> dict[str, PinnedKey]:
    """Validate a keyset document and return ``key_id -> PinnedKey``."""
    if not isinstance(doc, Mapping) or doc.get("format") != KEYSET_FORMAT:
        raise TrustError(f"keyset must declare format {KEYSET_FORMAT!r}")
    keys = doc.get("keys")
    if not isinstance(keys, list):
        raise TrustError("keyset needs a keys list")
    out: dict[str, PinnedKey] = {}
    for k in keys:
        if not isinstance(k, Mapping):
            raise TrustError("keyset entries must be objects")
        key_id, alg, pem = k.get("key_id"), k.get("alg"), k.get("public_key_pem")
        status = k.get("status", "active")
        if not isinstance(key_id, str) or not key_id or key_id in out:
            raise TrustError("each key needs a unique non-empty key_id")
        if alg not in ALGS:
            raise TrustError(f"key {key_id}: alg must be one of {', '.join(ALGS)}")
        if not isinstance(pem, str) or "BEGIN PUBLIC KEY" not in pem:
            raise TrustError(f"key {key_id}: public_key_pem must be a PEM public key")
        if status not in {"active", "retired"}:
            raise TrustError(f"key {key_id}: status must be active or retired")
        out[key_id] = PinnedKey(key_id, str(alg), pem.encode(), str(status))
    return out


def pinned_keys() -> dict[str, PinnedKey]:
    """The keyset shipped with this package."""
    raw = (resources.files("provingground") / "trust" / "vexlari_keys.json").read_text()
    return parse_keyset(json.loads(raw))


def verify_vexlari_claim(scorecard: Mapping[str, Any], keyset: Keyset | None = None) -> str:
    """Return the key_id if ``scorecard`` is signed by a pinned VEXLARI key; else raise.

    Fails closed: no signature, an unknown key_id, an algorithm that differs from the pinned
    key's, a missing ``cryptography`` package or a bad signature all raise :class:`TrustError`.
    """
    return verify_pinned_document(scorecard, keyset, what="a VEXLARI-verified Scorecard")


def verify_pinned_document(
    doc: Mapping[str, Any], keyset: Keyset | None = None, *, what: str = "the document"
) -> str:
    """Verify the ``signature`` member of ``doc`` (JCS signing input) against a pinned key.

    Same envelope as Scorecards: ``{"alg", "key_id", "value"}``. Returns the key_id.
    """
    from provingground.verify import SignatureError, verify_scorecard

    keys = pinned_keys() if keyset is None else keyset
    sig = doc.get("signature")
    if not isinstance(sig, Mapping):
        raise TrustError(f"{what} must be signed")
    key_id = sig.get("key_id")
    pinned = keys.get(key_id) if isinstance(key_id, str) else None
    if pinned is None:
        raise TrustError(
            f"key_id {key_id!r} is not a pinned VEXLARI key ({len(keys)} pinned in this release)"
        )
    if sig.get("alg") != pinned.alg:
        raise TrustError(f"signature alg does not match pinned key {pinned.key_id}")
    try:
        verify_scorecard(doc, pinned.public_key_pem)
    except (SignatureError, ValueError, TypeError) as exc:
        raise TrustError(f"signature does not verify against pinned key {key_id}: {exc}") from exc
    return pinned.key_id


def is_pinned_public_key(public_key_pem: bytes, keyset: Keyset | None = None) -> bool:
    """True if ``public_key_pem`` is the same public key as one in the keyset."""
    from cryptography.hazmat.primitives import serialization

    def der(pem: bytes) -> bytes:
        key = serialization.load_pem_public_key(pem)
        return key.public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    keys = pinned_keys() if keyset is None else keyset
    target = der(public_key_pem)
    return any(der(k.public_key_pem) == target for k in keys.values())
