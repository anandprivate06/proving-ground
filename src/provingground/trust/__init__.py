"""Pinned VEXLARI verification keys (``vexlari_keys.json``, shipped in the package).

A Scorecard with ``scoring.assessment: vexlari-verified`` is accepted only if its signature
verifies against a key in this keyset whose ``key_id`` matches the signature's ``key_id``.
Anyone can sign with their own key; only these keys back a VEXLARI-verified claim.

Format (``format: vexlari-keyset/1``)::

    {"format": "vexlari-keyset/1", "issuer": "...", "keys": [
        {"key_id": "vexlari-prod-1", "alg": "ES256",
         "public_key_pem": "-----BEGIN PUBLIC KEY-----\\n...", "status": "active",
         "purposes": ["credential", "scorecard"]}]}

``status`` is ``active`` or ``retired`` (retired keys still verify Scorecards they signed).
``purposes`` says what a key may sign: ``scorecard`` (Scorecard signatures), ``credential``
(Scorecard and status list credentials) and ``sth`` (transparency-log signed tree heads).
``sth`` is exclusive: a log key signs nothing else, and no public key may appear under two
``key_id``s. An entry without ``purposes`` means ``["scorecard"]`` (keysets of 0.2.0 to
0.3.x); in code a purpose is never implied (``PinnedKey.purposes`` and the ``purpose`` of
:func:`verify_pinned_document` are required). Every lookup names the purpose it needs, and a
key without that purpose is treated exactly like an unknown key, so a log key can never make
a Scorecard VEXLARI-verified.

The keyset shipped **empty** up to 0.4.3; from 0.4.4 it carries the hosted service's
production keys (``vexlari-prod-1``, ``vexlari-log-1``, ``vexlari-cred-1``). It is changed
only by a reviewed release. There is deliberately no environment variable or config file
override: tests and tools pass a keyset explicitly (the ``keyset`` parameters).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

KEYSET_FORMAT = "vexlari-keyset/1"
ALGS = ("ES256", "PS256")
PURPOSE_SCORECARD = "scorecard"
PURPOSE_CREDENTIAL = "credential"
PURPOSE_STH = "sth"
PURPOSES = (PURPOSE_SCORECARD, PURPOSE_CREDENTIAL, PURPOSE_STH)
# Only for a keyset entry without ``purposes`` (0.2.0/0.3.x keysets).
LEGACY_PURPOSES = [PURPOSE_SCORECARD]


class TrustError(ValueError):
    """A VEXLARI-verified claim that is not backed by a pinned key, or a malformed keyset."""


@dataclass(frozen=True)
class PinnedKey:
    key_id: str
    alg: str
    public_key_pem: bytes
    status: str = "active"
    # Keyword-only and required: a key never gets a purpose by default.
    purposes: frozenset[str] = field(kw_only=True)


Keyset = Mapping[str, PinnedKey]


def parse_keyset(doc: Mapping[str, Any]) -> dict[str, PinnedKey]:
    """Validate a keyset document and return ``key_id -> PinnedKey``."""
    if not isinstance(doc, Mapping) or doc.get("format") != KEYSET_FORMAT:
        raise TrustError(f"keyset must declare format {KEYSET_FORMAT!r}")
    keys = doc.get("keys")
    if not isinstance(keys, list):
        raise TrustError("keyset needs a keys list")
    out: dict[str, PinnedKey] = {}
    seen: dict[bytes, str] = {}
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
        purposes = _parse_purposes(key_id, k.get("purposes", LEGACY_PURPOSES))
        der = _public_key_der(key_id, str(alg), pem.encode())
        if der in seen:
            raise TrustError(f"key {key_id}: same public key as {seen[der]}")
        seen[der] = key_id
        out[key_id] = PinnedKey(key_id, str(alg), pem.encode(), str(status), purposes=purposes)
    return out


def _public_key_der(key_id: str, alg: str, pem: bytes) -> bytes:
    """SubjectPublicKeyInfo DER of ``pem``, checking the key type matches ``alg``."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec, rsa
    except ImportError:  # pragma: no cover - the [verify] extra provides it
        raise TrustError("a non-empty keyset needs the cryptography package") from None
    try:
        loaded = serialization.load_pem_public_key(pem)
    except (ValueError, TypeError) as exc:
        raise TrustError(f"key {key_id}: public_key_pem does not load: {exc}") from None
    is_p256 = isinstance(loaded, ec.EllipticCurvePublicKey) and loaded.curve.name == "secp256r1"
    if alg == "ES256" and not is_p256:
        raise TrustError(f"key {key_id}: ES256 needs an EC P-256 public key")
    if alg == "PS256" and not isinstance(loaded, rsa.RSAPublicKey):
        raise TrustError(f"key {key_id}: PS256 needs an RSA public key")
    return loaded.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )


def _parse_purposes(key_id: str, value: object) -> frozenset[str]:
    if not isinstance(value, list) or not value:
        raise TrustError(f"key {key_id}: purposes must be a non-empty list")
    for p in value:
        if p not in PURPOSES:
            raise TrustError(f"key {key_id}: purposes must be among {', '.join(PURPOSES)}")
    purposes = frozenset(value)
    if len(purposes) != len(value):
        raise TrustError(f"key {key_id}: purposes must not repeat")
    if PURPOSE_STH in purposes and len(purposes) > 1:
        raise TrustError(f"key {key_id}: a {PURPOSE_STH!r} key must have no other purpose")
    return purposes


def pinned_key(keyset: Keyset, key_id: object, purpose: str) -> PinnedKey | None:
    """The pinned key ``key_id`` if it may sign ``purpose``; else None, as for an unknown key."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown key purpose {purpose!r}")
    key = keyset.get(key_id) if isinstance(key_id, str) else None
    return key if key is not None and purpose in key.purposes else None


def pinned_keys() -> dict[str, PinnedKey]:
    """The keyset shipped with this package."""
    raw = (resources.files("provingground") / "trust" / "vexlari_keys.json").read_text()
    return parse_keyset(json.loads(raw))


def verify_vexlari_claim(scorecard: Mapping[str, Any], keyset: Keyset | None = None) -> str:
    """Return the key_id if ``scorecard`` is signed by a pinned VEXLARI key; else raise.

    Fails closed: no signature, an unknown key_id, an algorithm that differs from the pinned
    key's, a missing ``cryptography`` package or a bad signature all raise :class:`TrustError`.
    """
    return verify_pinned_document(
        scorecard, keyset, what="a VEXLARI-verified Scorecard", purpose=PURPOSE_SCORECARD
    )


def verify_pinned_document(
    doc: Mapping[str, Any],
    keyset: Keyset | None = None,
    *,
    what: str = "the document",
    purpose: str,
) -> str:
    """Verify the ``signature`` member of ``doc`` (JCS signing input) against a pinned key.

    Same envelope as Scorecards: ``{"alg", "key_id", "value"}``. Only keys whose purposes
    include ``purpose`` (required: ``scorecard``, ``credential`` or ``sth``) are
    considered. Returns the key_id.
    """
    from provingground.verify import SignatureError, verify_scorecard

    keys = pinned_keys() if keyset is None else keyset
    sig = doc.get("signature")
    if not isinstance(sig, Mapping):
        raise TrustError(f"{what} must be signed")
    key_id = sig.get("key_id")
    pinned = pinned_key(keys, key_id, purpose)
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


def is_pinned_public_key(
    public_key_pem: bytes, keyset: Keyset | None = None, *, purpose: str = PURPOSE_SCORECARD
) -> bool:
    """True if ``public_key_pem`` is the same public key as a keyset key with ``purpose``.

    ``purpose`` defaults to ``scorecard`` for compatibility with 0.3.x callers.
    """
    from cryptography.hazmat.primitives import serialization

    def der(pem: bytes) -> bytes:
        key = serialization.load_pem_public_key(pem)
        return key.public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    if purpose not in PURPOSES:
        raise ValueError(f"unknown key purpose {purpose!r}")
    keys = pinned_keys() if keyset is None else keyset
    target = der(public_key_pem)
    return any(purpose in k.purposes and der(k.public_key_pem) == target for k in keys.values())
