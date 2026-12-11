"""Regression pin for the shipped production keyset (``vexlari_keys.json``, since 0.4.4).

The fingerprints are the SHA-256 of each key's DER SubjectPublicKeyInfo, as printed by
``openssl pkey -pubin -outform DER | sha256sum``. They were compared with the Azure Key Vault
keys by the operator on 11 Dec 2026. Any change to the shipped keys must fail here and go
through a reviewed release (a rotation adds a new label; the old key stays as ``retired``).
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization

from provingground.cli import main
from provingground.scoring import compute_scoring
from provingground.trust import (
    TrustError,
    is_pinned_public_key,
    pinned_key,
    pinned_keys,
    verify_pinned_document,
    verify_vexlari_claim,
)
from provingground.verify import signing_input
from tests.conftest import EXAMPLES
from tests.trust_helpers import b64, es_signer, ps_signer, scorecard

# key_id -> (alg, purposes, DER SubjectPublicKeyInfo SHA-256)
PROD = {
    "vexlari-prod-1": (
        "PS256",
        {"scorecard"},
        "432ab40e3988af1f78119590ddb95520d0558fe7fe3de6185bc6077406dbadae",
    ),
    "vexlari-log-1": (
        "ES256",
        {"sth"},
        "0de1dfc0d2897a9f2c49b19a3ff14da27fa60b776207bf201b20f27d81d0977a",
    ),
    "vexlari-cred-1": (
        "ES256",
        {"credential"},
        "597ea514dfafcfccd73a52f9b67a82b1f50da3a785b60494199a1ea79e032f2b",
    ),
}


def _fingerprint(pem: bytes) -> str:
    der = serialization.load_pem_public_key(pem).public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return hashlib.sha256(der).hexdigest()


def test_shipped_keyset_document() -> None:
    raw = (resources.files("provingground") / "trust" / "vexlari_keys.json").read_text()
    doc = json.loads(raw)
    assert doc["format"] == "vexlari-keyset/1"
    assert doc["issuer"] == "VEXLARI Proving Ground hosted service"
    assert [k["key_id"] for k in doc["keys"]] == list(PROD)
    for k in doc["keys"]:
        assert set(k) == {"key_id", "alg", "public_key_pem", "status", "purposes"}


def test_shipped_keyset_parses_with_prod_keys() -> None:
    keys = pinned_keys()
    assert set(keys) == set(PROD)
    for key_id, (alg, purposes, _) in PROD.items():
        key = keys[key_id]
        assert key.alg == alg
        assert key.purposes == frozenset(purposes)
        assert key.status == "active"


@pytest.mark.parametrize("key_id", list(PROD))
def test_prod_key_fingerprint_pinned(key_id: str) -> None:
    assert _fingerprint(pinned_keys()[key_id].public_key_pem) == PROD[key_id][2]


def test_each_purpose_has_exactly_its_key() -> None:
    keys = pinned_keys()
    for key_id, (_, purposes, _) in PROD.items():
        for purpose in ("scorecard", "credential", "sth"):
            found = pinned_key(keys, key_id, purpose)
            assert (found is not None) == (purpose in purposes), (key_id, purpose)
            assert is_pinned_public_key(keys[key_id].public_key_pem, purpose=purpose) == (
                purpose in purposes
            )


def test_scorecard_not_signed_by_prod_key_is_rejected() -> None:
    """A Scorecard claiming vexlari-prod-1 but signed by another key fails closed."""
    forger = ps_signer("vexlari-prod-1")
    sc = scorecard()
    sc["signature"]["alg"] = "PS256"
    sc["signature"]["key_id"] = "vexlari-prod-1"
    with pytest.raises(TrustError, match="does not verify against pinned key vexlari-prod-1"):
        verify_vexlari_claim(forger.sign_doc(sc))
    # The log and credential keys never back a Scorecard, whoever signed it.
    for key_id in ("vexlari-log-1", "vexlari-cred-1"):
        sc["signature"]["alg"] = "ES256"
        sc["signature"]["key_id"] = key_id
        with pytest.raises(TrustError, match="is not a pinned VEXLARI key"):
            verify_vexlari_claim(es_signer(key_id).sign_doc(sc))
    with pytest.raises(TrustError, match="is not a pinned VEXLARI key"):
        verify_pinned_document(forger.sign_doc(sc), purpose="sth")


def test_pg_verify_forged_prod_claim_with_shipped_keyset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`pg verify` with the shipped keyset: a schema-valid vexlari-verified Scorecard under the
    prod label that was not signed by the prod key is an unverified claim. No Scorecard signed
    by the prod key exists as a fixture, so acceptance is covered with test keys elsewhere
    (test_scoring.test_cli_verified_with_pinned_keyset)."""
    run = tmp_path / "run.json"
    agent = str(EXAMPLES / "random_agent.py")
    assert main(["run", "gridworld-demo", "--agent", agent, "--out", str(run), "--no-trace"]) == 0
    capsys.readouterr()
    sc = json.loads(run.read_text())
    sc["schema_version"] = "1.0.0"
    sc["scoring"] = compute_scoring(sc, assessment="vexlari-verified", signature_expected=True)
    forger = ps_signer("vexlari-prod-1")
    sc["signature"] = {
        "alg": "PS256",
        "key_id": "vexlari-prod-1",
        "value": "",
        "verify_url": "https://proving.vexlari.tech/keys/test.pem",
    }
    sc["signature"]["value"] = b64(forger.sign(signing_input(sc)))
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(sc))
    assert main(["verify", str(path)]) == 1
    err = capsys.readouterr().err
    assert "unverified claim" in err and "vexlari-prod-1" in err
