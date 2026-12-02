"""Verify a cloud-issued Scorecard signature (issuing stays with the hosted service).

The signature covers the RFC 8785 canonical JSON of the Scorecard without its ``signature``
member. ``value`` is base64url (no padding). ES256 values are JWS-style raw ``r||s`` (64 bytes).
Needs the optional extra: ``pip install 'provingground[verify]'``.
"""

from __future__ import annotations

import base64
import importlib
import re
from collections.abc import Mapping
from typing import Any

from provingground.jcs import canonicalize


class SignatureError(ValueError):
    """Missing, malformed or invalid signature."""


def signing_input(scorecard: Mapping[str, Any]) -> bytes:
    return canonicalize({k: v for k, v in scorecard.items() if k != "signature"})


_B64URL = re.compile(r"[A-Za-z0-9_-]+")


def _b64url(value: str) -> bytes:
    """Strict unpadded base64url: one accepted encoding per byte string.

    Rejects characters outside ``[A-Za-z0-9_-]`` (the lenient stdlib decoder skips them),
    ``=`` padding, impossible lengths and non-zero trailing bits.
    """
    if not isinstance(value, str) or not _B64URL.fullmatch(value) or len(value) % 4 == 1:
        raise SignatureError("signature value is not unpadded base64url")
    raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode() != value:
        raise SignatureError("signature value is not canonical base64url")
    return raw


def verify_scorecard(scorecard: Mapping[str, Any], public_key_pem: bytes) -> str:
    """Return the ``key_id`` if the signature is valid; raise :class:`SignatureError` otherwise."""
    try:
        hashes = importlib.import_module("cryptography.hazmat.primitives.hashes")
        serialization = importlib.import_module("cryptography.hazmat.primitives.serialization")
        ec = importlib.import_module("cryptography.hazmat.primitives.asymmetric.ec")
        padding = importlib.import_module("cryptography.hazmat.primitives.asymmetric.padding")
        rsa = importlib.import_module("cryptography.hazmat.primitives.asymmetric.rsa")
        utils = importlib.import_module("cryptography.hazmat.primitives.asymmetric.utils")
        exceptions = importlib.import_module("cryptography.exceptions")
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise SignatureError(
            "install the verify extra: pip install 'provingground[verify]'"
        ) from exc
    sig = scorecard.get("signature")
    if not isinstance(sig, Mapping):
        raise SignatureError("scorecard has no signature (local runs are unsigned)")
    alg = sig.get("alg")
    raw = _b64url(str(sig.get("value", "")))
    data = signing_input(scorecard)
    key = serialization.load_pem_public_key(public_key_pem)
    try:
        if alg == "ES256":
            if not isinstance(key, ec.EllipticCurvePublicKey) or key.curve.name != "secp256r1":
                raise SignatureError("ES256 needs a P-256 public key")
            if len(raw) != 64:
                raise SignatureError("ES256 signature must be 64 bytes (r||s)")
            der = utils.encode_dss_signature(
                int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
            )
            key.verify(der, data, ec.ECDSA(hashes.SHA256()))
        elif alg in {"RS256", "PS256"}:
            if not isinstance(key, rsa.RSAPublicKey):
                raise SignatureError(f"{alg} needs an RSA public key")
            pad = (
                padding.PKCS1v15()
                if alg == "RS256"
                else padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256.digest_size
                )
            )
            key.verify(raw, data, pad, hashes.SHA256())
        else:
            raise SignatureError(f"unsupported alg {alg!r}")
    except exceptions.InvalidSignature as exc:
        raise SignatureError("signature does not match") from exc
    return str(sig.get("key_id"))
