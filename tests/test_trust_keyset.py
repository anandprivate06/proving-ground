"""Keyset ``purposes``: a key verifies only what it is pinned for (fail closed)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from provingground.trust import (
    PinnedKey,
    TrustError,
    is_pinned_public_key,
    parse_keyset,
    pinned_key,
    verify_pinned_document,
    verify_vexlari_claim,
)
from provingground.trust.log import LOG_NAME, LOG_ORIGIN, LogError, verify_sth
from provingground.trust.vc import CredentialError, verify_credential
from tests.trust_helpers import credential, es_signer, ps_signer, scorecard

ES = es_signer("vexlari-prod-1")
LOG = ps_signer("vexlari-log-1")
NOW = datetime(2026, 12, 3, tzinfo=UTC)
UNKNOWN = "is not a pinned VEXLARI key"


def entry(signer: Any, purposes: Any = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "key_id": signer.key_id,
        "alg": signer.alg,
        "public_key_pem": signer.pem.decode(),
        **extra,
    }
    if purposes is not None:
        out["purposes"] = purposes
    return out


def keyset(*entries: dict[str, Any]) -> dict[str, Any]:
    return parse_keyset({"format": "vexlari-keyset/1", "keys": list(entries)})


# The shape the hosted /v1/signing-key/keyset endpoint serves.
CLOUD = keyset(entry(ES, ["credential", "scorecard"]), entry(LOG, ["sth"]))


def signed_scorecard(signer: Any) -> dict[str, Any]:
    sc = scorecard()
    sc["signature"]["alg"] = signer.alg
    sc["signature"]["key_id"] = signer.key_id
    return signer.sign_doc(sc)  # type: ignore[no-any-return]


def sth(signer: Any) -> dict[str, Any]:
    doc = {
        "format": "vexlari-sth/1",
        "log": LOG_NAME,
        "origin": LOG_ORIGIN,
        "tree_size": 1,
        "root_hash": "00" * 32,
        "timestamp": "2026-12-03T00:00:00Z",
    }
    return signer.sign_doc(doc)  # type: ignore[no-any-return]


def test_keyset_with_purposes() -> None:
    assert CLOUD["vexlari-prod-1"].purposes == frozenset({"credential", "scorecard"})
    assert CLOUD["vexlari-log-1"].purposes == frozenset({"sth"})
    assert keyset(entry(ES, ["sth"]))["vexlari-prod-1"].purposes == {"sth"}


def test_missing_purposes_default_to_scorecard() -> None:
    """0.2.0/0.3.x keysets have no purposes: the key signs Scorecards only."""
    ks = keyset(entry(ES))
    assert ks["vexlari-prod-1"].purposes == frozenset({"scorecard"})
    assert verify_vexlari_claim(signed_scorecard(ES), ks) == "vexlari-prod-1"
    with pytest.raises(LogError, match=UNKNOWN):
        verify_sth(sth(ES), keyset=ks)
    with pytest.raises(CredentialError, match=UNKNOWN):
        verify_credential(ES.jws(credential()), keyset=ks, now=NOW)


@pytest.mark.parametrize(
    ("purposes", "match"),
    [
        ([], "non-empty list"),
        ("scorecard", "non-empty list"),
        (None, "non-empty list"),
        (["scorecard", "admin"], "among"),
        (["Scorecard"], "among"),
        ([1], "among"),
        ([["sth"]], "among"),
        (["scorecard", "scorecard"], "not repeat"),
        (["sth", "sth"], "not repeat"),
        (["sth", "scorecard"], "no other purpose"),
        (["credential", "sth"], "no other purpose"),
    ],
)
def test_bad_purposes_rejected(purposes: Any, match: str) -> None:
    doc = entry(ES)
    doc["purposes"] = purposes
    with pytest.raises(TrustError, match=match):
        keyset(doc)


def test_sth_key_cannot_verify_a_scorecard() -> None:
    sc = signed_scorecard(LOG)
    with pytest.raises(TrustError, match=UNKNOWN):
        verify_vexlari_claim(sc, CLOUD)
    # Same as for a key that is not pinned at all.
    with pytest.raises(TrustError, match=UNKNOWN):
        verify_vexlari_claim(sc, {})
    assert verify_sth(sth(LOG), keyset=CLOUD).key_id == "vexlari-log-1"


def test_scorecard_key_cannot_verify_an_sth() -> None:
    with pytest.raises(LogError, match=UNKNOWN):
        verify_sth(sth(ES), keyset=CLOUD)
    with pytest.raises(LogError, match=UNKNOWN):
        verify_sth(sth(ES), keyset=keyset(entry(ES, ["scorecard"])))
    assert verify_vexlari_claim(signed_scorecard(ES), CLOUD) == "vexlari-prod-1"


def test_credentials_need_the_credential_purpose() -> None:
    assert verify_credential(ES.jws(credential()), keyset=CLOUD, now=NOW).key.source == "pinned"
    log_signed = LOG.jws(credential())
    with pytest.raises(CredentialError, match=UNKNOWN):
        verify_credential(log_signed, keyset=CLOUD, now=NOW)
    with pytest.raises(CredentialError, match=UNKNOWN):
        verify_credential(ES.jws(credential()), keyset=keyset(entry(ES, ["scorecard"])), now=NOW)


def test_purpose_aware_lookup() -> None:
    assert pinned_key(CLOUD, "vexlari-log-1", "sth") is CLOUD["vexlari-log-1"]
    assert pinned_key(CLOUD, "vexlari-log-1", "scorecard") is None
    assert pinned_key(CLOUD, "vexlari-prod-1", "credential") is CLOUD["vexlari-prod-1"]
    assert pinned_key(CLOUD, "nope", "scorecard") is None
    assert pinned_key(CLOUD, 7, "scorecard") is None
    with pytest.raises(ValueError, match="purpose"):
        pinned_key(CLOUD, "vexlari-prod-1", "admin")
    with pytest.raises(TrustError, match=UNKNOWN):
        verify_pinned_document(sth(LOG), CLOUD, what="x", purpose="scorecard")
    assert verify_pinned_document(sth(LOG), CLOUD, purpose="sth") == "vexlari-log-1"


def test_purpose_is_required_in_code() -> None:
    """No API grants a purpose by default (only a keyset entry without the field does)."""
    with pytest.raises(TypeError):
        PinnedKey("k", "ES256", ES.pem)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        verify_pinned_document(sth(LOG), CLOUD)  # type: ignore[call-arg]


def test_same_public_key_under_two_ids_rejected() -> None:
    """Reviewer probe: a log key re-listed as a Scorecard key under another key_id."""
    twin = {**entry(ES, ["scorecard"]), "key_id": "vexlari-prod-2"}
    with pytest.raises(TrustError, match="vexlari-prod-2: same public key as vexlari-prod-1"):
        keyset(entry(ES, ["sth"]), twin)
    # Different PEM text, same key (DER compare, not string compare).
    reformatted = {**twin, "public_key_pem": ES.pem.decode().replace("\n", "\r\n")}
    with pytest.raises(TrustError, match="same public key"):
        keyset(entry(ES, ["sth"]), reformatted)


def test_key_type_must_match_alg() -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    with pytest.raises(TrustError, match="ES256 needs an EC P-256"):
        keyset({**entry(LOG, ["sth"]), "alg": "ES256"})
    with pytest.raises(TrustError, match="PS256 needs an RSA"):
        keyset({**entry(ES, ["sth"]), "alg": "PS256"})
    p384 = (
        ec.generate_private_key(ec.SECP384R1())
        .public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    with pytest.raises(TrustError, match="ES256 needs an EC P-256"):
        keyset({**entry(ES), "public_key_pem": p384.decode()})
    bad_pem = "-----BEGIN PUBLIC KEY-----\nAAAA\n-----END PUBLIC KEY-----\n"
    with pytest.raises(TrustError, match="does not load"):
        keyset({**entry(ES), "public_key_pem": bad_pem})


def test_pinned_public_key_respects_purpose() -> None:
    assert is_pinned_public_key(ES.pem, CLOUD)
    assert not is_pinned_public_key(LOG.pem, CLOUD)
    assert is_pinned_public_key(LOG.pem, CLOUD, purpose="sth")
    with pytest.raises(ValueError, match="purpose"):
        is_pinned_public_key(ES.pem, CLOUD, purpose="admin")
