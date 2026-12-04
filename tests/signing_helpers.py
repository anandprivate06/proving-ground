"""Test-only Scorecard signing helpers shared by several test modules.

Moved from ``tests/test_scoring.py`` (where they were private, ``_es256``, ``_sign`` and
``_keyset``), so other test modules no longer import private names from a test module.
``test_scoring`` keeps the old names as aliases.
"""

from __future__ import annotations

import base64
from typing import Any

import pytest

from provingground.trust import parse_keyset


def es256() -> tuple[Any, bytes]:
    """A fresh P-256 private key and its public key as PEM (skips without ``cryptography``)."""
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return key, pem


def sign(sc: dict[str, Any], key: Any, key_id: str) -> dict[str, Any]:
    """Sign a Scorecard in place with ES256 (as the hosted service would) and return it."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    from provingground.verify import signing_input

    sc["signature"] = {
        "alg": "ES256",
        "key_id": key_id,
        "value": "",
        "verify_url": "https://proving.vexlari.tech/keys/test.pem",
    }
    r, s_ = decode_dss_signature(key.sign(signing_input(sc), ec.ECDSA(hashes.SHA256())))
    raw = r.to_bytes(32, "big") + s_.to_bytes(32, "big")
    sc["signature"]["value"] = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    return sc


def keyset(pem: bytes, key_id: str = "vexlari-test-1") -> dict[str, Any]:
    """A one-key pinned keyset for ``pem``."""
    return parse_keyset(
        {
            "format": "vexlari-keyset/1",
            "keys": [{"key_id": key_id, "alg": "ES256", "public_key_pem": pem.decode()}],
        }
    )
