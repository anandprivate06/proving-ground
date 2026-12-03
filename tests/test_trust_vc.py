from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from provingground import trust
from provingground.cli import main
from provingground.trust import vc
from provingground.trust.vc import (
    CredentialError,
    CredentialRevoked,
    decode_status_list,
    did_web_key,
    jwk_to_pem,
    parse_compact_jws,
    read_status,
    verify_credential,
)
from tests.trust_helpers import (
    LIST_URL,
    b64,
    credential,
    es_signer,
    other_signer,
    ps_signer,
    scorecard,
    status_list,
)

NOW = datetime(2026, 12, 3, tzinfo=UTC)
ES = es_signer()
PS = ps_signer()
KEYS = {ES.key_id: ES.pinned, PS.key_id: PS.pinned}


def verify(token: Any, **kw: Any) -> vc.CredentialResult:
    kw.setdefault("keyset", KEYS)
    kw.setdefault("now", NOW)
    return verify_credential(token, **kw)


# --- signature and key resolution -------------------------------------------------------


@pytest.mark.parametrize("signer", [ES, PS], ids=["ES256", "PS256"])
def test_valid_credential_both_algs(signer: Any) -> None:
    result = verify(signer.jws(credential()))
    assert result.key.source == "pinned"
    assert result.key.kid == signer.kid
    assert not result.scorecard_checked
    assert [s.label for s in result.status] == ["not checked"]
    assert not result.status_checked
    out = result.to_dict()
    assert out["valid"] and out["scorecard_id"] == "sc_" + "0" * 26


def test_bytes_token_and_trailing_newline() -> None:
    assert verify((ES.jws(credential()) + "\n").encode()).key.kid == ES.kid


def test_default_keyset_is_empty_so_nothing_verifies() -> None:
    with pytest.raises(CredentialError, match="not a pinned VEXLARI key"):
        verify_credential(ES.jws(credential()), now=NOW)


def test_wrong_key_same_kid() -> None:
    with pytest.raises(CredentialError, match="signature does not verify"):
        verify(other_signer().jws(credential()))


def test_alg_mismatch_with_pinned_key() -> None:
    hdr = {"alg": "PS256", "typ": "vc+jwt", "kid": ES.kid}
    with pytest.raises(CredentialError, match="does not match the pinned"):
        verify(PS.jws(credential(), header=hdr))


@pytest.mark.parametrize(
    ("header", "match"),
    [
        ({"alg": "none", "typ": "vc+jwt", "kid": "x"}, "alg must be"),
        ({"alg": "HS256", "typ": "vc+jwt", "kid": "x"}, "alg must be"),
        ({"alg": "ES256", "typ": "JWT", "kid": "x"}, "typ must be"),
        ({"alg": "ES256", "kid": "x"}, "typ must be"),
        ({"alg": "ES256", "typ": "vc+jwt", "cty": "json", "kid": "x"}, "cty"),
        ({"alg": "ES256", "typ": "vc+jwt", "crit": ["b64"], "b64": False}, "crit"),
        ({"alg": "ES256", "typ": "vc+jwt"}, "kid must be a DID URL"),
        ({"alg": "ES256", "typ": "vc+jwt", "kid": "did:web:evil.example#k"}, "kid must be"),
        ({"alg": "ES256", "typ": "vc+jwt", "kid": vc.ISSUER_DID + "#nope"}, "not a pinned"),
    ],
)
def test_header_rules(header: dict[str, Any], match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        verify(ES.jws(credential(), header=header))


def test_cty_vc_is_accepted() -> None:
    hdr = {"alg": "ES256", "typ": "vc+jwt", "cty": "vc", "kid": ES.kid}
    verify(ES.jws(credential(), header=hdr))


@pytest.mark.parametrize(
    ("token", "match"),
    [
        ("a.b", "three dot-separated"),
        ("a.b.c.d", "three dot-separated"),
        ("é.b.c", "ASCII|base64url"),
        ("YQ==.YQ.YQ", "base64url"),
        (f"{b64(b'[]')}.{b64(b'{}')}.AA", "JSON objects"),
        (f"{b64(b'{')}.{b64(b'{}')}.AA", "not valid JSON"),
        (f"{b64(b'''{"alg":"ES256","alg":"PS256"}''')}.{b64(b'{}')}.AA", "duplicate"),
        (f"{b64(b'{}')}.{b64(b'{"a":NaN}')}.AA", "non-finite"),
        (f"{b64(b'{}')}.{b64(b'[' * 100 + b']' * 100)}.AA", "nesting|too deep"),
    ],
)
def test_malformed_jws(token: str, match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        parse_compact_jws(token)


def test_non_ascii_bytes_and_size_cap() -> None:
    with pytest.raises(CredentialError, match="ASCII"):
        parse_compact_jws("é.b.c".encode())
    with pytest.raises(CredentialError, match="exceeds"):
        parse_compact_jws("a" * (vc.MAX_CREDENTIAL_BYTES + 1))
    with pytest.raises(CredentialError, match="UTF-8"):
        parse_compact_jws(f"{b64(b'\xff')}.{b64(b'{}')}.AA")


# --- profile and validity ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"issuer": "did:web:evil.example"}, "profile"),
        ({"@context": ["https://www.w3.org/2018/credentials/v1"]}, "profile"),
        ({"type": ["VerifiableCredential"]}, "profile"),
        ({"vc": {}}, "profile"),
        ({"iss": "did:web:evil.example"}, "profile"),
        ({"validFrom": "2026-12-01T00:00:00"}, "profile"),
        ({"credentialStatus": []}, "profile"),
        ({"unknown": 1}, "profile"),
    ],
)
def test_profile_schema(change: dict[str, Any], match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        verify(ES.jws(credential(**change)))


def test_issuer_object_form_and_optional_claims() -> None:
    cred = credential(
        issuer={"id": vc.ISSUER_DID, "name": "VEXLARI"},
        iss=vc.ISSUER_DID,
        iat=1,
        exp=int(NOW.timestamp()) + 60,
        validUntil="2027-01-01T00:00:00+00:00",
        credentialSchema={"id": "https://example.invalid/s.json", "type": "JsonSchema"},
    )
    verify(ES.jws(cred))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"validFrom": "2027-01-01T00:00:00Z"}, "not valid yet"),
        ({"validUntil": "2026-12-02T00:00:00Z"}, "expired"),
        ({"validUntil": "2026-11-01T00:00:00Z"}, "earlier than validFrom"),
        ({"validFrom": "2026-13-01T00:00:00Z"}, "not a valid date-time"),
        ({"exp": 1}, "exp has passed"),
        ({"exp": True}, "profile"),
    ],
)
def test_validity(change: dict[str, Any], match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        verify(ES.jws(credential(**change)))


def test_nbf_is_not_in_the_profile() -> None:
    cred = credential()
    cred["nbf"] = 1  # NOT RECOMMENDED by VC-JOSE-COSE; the profile rejects it
    with pytest.raises(CredentialError, match="profile"):
        verify(ES.jws(cred))


def test_common_rules_directly() -> None:
    base = credential()
    with pytest.raises(CredentialError, match="vc and vp"):
        vc._check_common({**base, "vp": {}}, NOW)
    with pytest.raises(CredentialError, match="issuer must be"):
        vc._check_common({**base, "issuer": "x"}, NOW)
    with pytest.raises(CredentialError, match="iss must match"):
        vc._check_common({**base, "iss": "x"}, NOW)
    with pytest.raises(CredentialError, match="nbf"):
        vc._check_common({**base, "nbf": int(NOW.timestamp()) + 5}, NOW)


def test_revocation_entry_required() -> None:
    cred = credential(
        credentialStatus={
            "type": "BitstringStatusListEntry",
            "statusPurpose": "suspension",
            "statusListIndex": "1",
            "statusListCredential": LIST_URL,
        }
    )
    with pytest.raises(CredentialError, match="for revocation"):
        verify(ES.jws(cred))


# --- Scorecard binding ------------------------------------------------------------------


def test_scorecard_match() -> None:
    sc = scorecard()
    assert verify(ES.jws(credential(sc)), scorecard=sc).scorecard_checked


def test_scorecard_hash_mismatch() -> None:
    sc = scorecard()
    token = ES.jws(credential(sc))
    sc["scoring"]["tier_claim"] = 3
    with pytest.raises(CredentialError, match="hash"):
        verify(token, scorecard=sc)


def test_scorecard_field_mismatch() -> None:
    sc = scorecard()
    cred = credential(sc)
    cred["credentialSubject"]["tier"] = 3  # hash still matches, field does not
    with pytest.raises(CredentialError, match="tier does not match"):
        verify(ES.jws(cred), scorecard=sc)


# --- Bitstring Status List --------------------------------------------------------------


def test_status_clear_and_revoked() -> None:
    token = ES.jws(credential())
    result = verify(token, status_list_tokens=[ES.jws(status_list())])
    assert result.status_checked and result.status[0].label == "clear"
    with pytest.raises(CredentialRevoked, match="revoked"):
        verify(token, status_list_tokens=[ES.jws(status_list((94567,)))])


def test_status_suspended_and_message_purpose() -> None:
    entries = [
        {
            "type": "BitstringStatusListEntry",
            "statusPurpose": "revocation",
            "statusListIndex": "0",
            "statusListCredential": LIST_URL,
        },
        {
            "type": "BitstringStatusListEntry",
            "statusPurpose": "suspension",
            "statusListIndex": "7",
            "statusListCredential": LIST_URL,
        },
    ]
    token = ES.jws(credential(credentialStatus=entries))
    sl = ES.jws(status_list((7,), purpose=["revocation", "suspension"]))
    with pytest.raises(CredentialRevoked, match="suspended"):
        verify(token, status_list_tokens=[sl])
    url2 = "https://proving.vexlari.tech/credentials/status/3"
    messages = [{"status": f"0x{i}", "message": f"m{i}"} for i in range(4)]
    entries[1].update(
        statusPurpose="message", statusSize=2, statusListCredential=url2, statusMessage=messages
    )
    token = ES.jws(credential(credentialStatus=entries))
    lists = [
        ES.jws(status_list()),
        ES.jws(status_list((15,), purpose="message", size_bytes=32 * 1024, url=url2)),
    ]
    result = verify(token, status_list_tokens=lists)
    assert [s.status for s in result.status] == [0, 1]


def test_status_list_other_url_fails_when_a_source_is_given() -> None:
    sl = ES.jws(status_list(url="https://proving.vexlari.tech/credentials/status/2"))
    with pytest.raises(CredentialError, match="no supplied status list matches"):
        verify(ES.jws(credential()), status_list_tokens=[sl])
    assert vc.check_status(credential(), [])[0].status is None


@pytest.mark.parametrize(
    ("sl", "match"),
    [
        (status_list(purpose="suspension"), "does not serve purpose"),
        (status_list(size_bytes=1024), "fewer than"),
        (status_list(type=["VerifiableCredential"]), "BitstringStatusListCredential"),
        (status_list(type=["BitstringStatusListCredential"]), "VerifiableCredential"),
        (
            {k: v for k, v in status_list().items() if k != "validUntil"},
            "must have validUntil",
        ),
        (status_list(issuer="did:web:evil.example"), "issuer must be"),
        (status_list(validUntil="2026-12-02T00:00:00Z"), "expired"),
        (status_list(**{"@context": ["x"]}), "@context"),
        (status_list(credentialSubject={"type": "Other"}), "BitstringStatusList"),
    ],
)
def test_status_list_rejections(sl: dict[str, Any], match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        verify(ES.jws(credential()), status_list_tokens=[ES.jws(sl)])


def test_status_list_signed_by_other_key() -> None:
    with pytest.raises(CredentialError, match="signature"):
        verify(ES.jws(credential()), status_list_tokens=[other_signer().jws(status_list())])


def test_status_index_out_of_range() -> None:
    cred = credential()
    cred["credentialStatus"]["statusListIndex"] = str(16 * 1024 * 8)
    with pytest.raises(CredentialError, match="RANGE_ERROR"):
        verify(ES.jws(cred), status_list_tokens=[ES.jws(status_list())])


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"statusPurpose": 1}, "needs statusPurpose"),
        ({"statusListIndex": "-1"}, "base-10"),
        ({"statusListIndex": "1" * 13}, "too large"),
        ({"statusSize": 9}, "statusSize"),
        ({"statusSize": True}, "statusSize"),
        ({"statusSize": 2}, "statusMessage"),
        ({"statusSize": 2, "statusMessage": [{}] * 3}, "statusMessage"),
    ],
)
def test_entry_params(entry: dict[str, Any], match: str) -> None:
    base = {
        "type": "BitstringStatusListEntry",
        "statusPurpose": "revocation",
        "statusListIndex": "1",
        "statusListCredential": LIST_URL,
    }
    with pytest.raises(CredentialError, match=match):
        vc._entry_params({**base, **entry})


def test_too_many_entries() -> None:
    entry = credential()["credentialStatus"]
    with pytest.raises(CredentialError, match="more than"):
        vc._status_entries({"credentialStatus": [entry] * 9})


def test_decode_status_list_rules() -> None:
    with pytest.raises(CredentialError, match="prefix 'u'"):
        decode_status_list("zabc")
    with pytest.raises(CredentialError, match="base64url"):
        decode_status_list("u***")
    with pytest.raises(CredentialError, match="not GZIP"):
        decode_status_list("u" + b64(b"plain"))
    with pytest.raises(CredentialError, match="not valid GZIP"):
        decode_status_list("u" + b64(b"\x1f\x8b\x08garbage-garbage"))
    with pytest.raises(CredentialError, match="exceeds"):  # gzip bomb guard
        decode_status_list("u" + b64(gzip.compress(bytes(4096))), max_bits=8 * 1024)
    with pytest.raises(CredentialError, match="truncated or trailing"):
        decode_status_list("u" + b64(gzip.compress(b"a") + gzip.compress(b"b")))
    with pytest.raises(CredentialError, match="truncated or trailing"):
        decode_status_list("u" + b64(gzip.compress(bytes(100))[:-4]))
    assert decode_status_list("u" + b64(gzip.compress(b"\x80"))) == b"\x80"


def test_read_status_bit_order() -> None:
    bits = bytearray(16 * 1024)
    bits[0] = 0b1000_0001
    assert read_status(bytes(bits), 0, 1) == 1
    assert read_status(bytes(bits), 1, 1) == 0
    assert read_status(bytes(bits), 7, 1) == 1
    assert read_status(bytes(bits) + bytes(16 * 1024), 0, 2) == 0b10


def test_fetch_status_uses_fetcher_and_requires_https() -> None:
    calls: list[str] = []

    def fetch(url: str, max_bytes: int) -> bytes:
        calls.append(url)
        return ES.jws(status_list()).encode()

    result = verify(ES.jws(credential()), fetch_status=True, fetch=fetch)
    assert calls == [LIST_URL] and result.status_checked
    # A supplied list is used first; nothing is fetched.
    calls.clear()
    verify(
        ES.jws(credential()),
        fetch_status=True,
        fetch=fetch,
        status_list_tokens=[ES.jws(status_list())],
    )
    assert calls == []
    cred = credential()
    cred["credentialStatus"]["statusListCredential"] = "http://proving.vexlari.tech/s"
    with pytest.raises(CredentialError, match="profile"):
        verify(ES.jws(cred), fetch_status=True, fetch=fetch)


def test_default_fetch_refuses_plain_http() -> None:
    with pytest.raises(CredentialError, match="https"):
        vc._default_fetch("http://proving.vexlari.tech/x", 10)


# --- did:web ----------------------------------------------------------------------------


def did_doc(signer: Any, **vm_overrides: Any) -> dict[str, Any]:
    vm = {
        "id": signer.kid,
        "type": "JsonWebKey",
        "controller": vc.ISSUER_DID,
        "publicKeyJwk": signer.jwk(),
    }
    vm.update(vm_overrides)
    return {
        "@context": ["https://www.w3.org/ns/did/v1"],
        "id": vc.ISSUER_DID,
        "verificationMethod": [{"id": "#other"}, vm],
        "assertionMethod": ["#" + signer.key_id],
    }


@pytest.mark.parametrize("signer", [ES, PS], ids=["ES256", "PS256"])
def test_resolve_did(signer: Any) -> None:
    seen: list[str] = []

    def fetch(url: str, max_bytes: int) -> bytes:
        seen.append(url)
        return json.dumps(did_doc(signer)).encode()

    result = verify(signer.jws(credential()), keyset={}, resolve_did=True, fetch=fetch)
    assert result.key.source == "did:web"
    assert seen == ["https://proving.vexlari.tech/.well-known/did.json"]


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        ({"id": "did:web:evil.example"}, "DID document id"),
        ({"verificationMethod": None}, "no verificationMethod"),
        ({"verificationMethod": []}, "not in the DID document"),
        ({"assertionMethod": []}, "not an assertionMethod"),
    ],
)
def test_did_document_rejections(doc: dict[str, Any], match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        did_web_key(ES.kid, "ES256", {**did_doc(ES), **doc})


@pytest.mark.parametrize(
    ("vm", "match"),
    [
        ({"type": "Multikey"}, "JsonWebKey"),
        ({"controller": "did:web:evil.example"}, "controlled"),
        ({"publicKeyJwk": {**ES.jwk(), "alg": "PS256"}}, "JWK alg"),
        ({"publicKeyJwk": {**ES.jwk(), "d": "AA"}}, "private"),
        ({"publicKeyJwk": {"kty": "OKP"}}, "EC P-256 or RSA"),
        ({"publicKeyJwk": {**ES.jwk(), "x": "AA"}}, "32 bytes"),
        ({"publicKeyJwk": {**ES.jwk(), "x": "A" * 43}}, "invalid publicKeyJwk"),
        ({"publicKeyJwk": {"kty": "RSA", "n": "AQAB", "e": "AQAB"}}, "2048"),
        ({"publicKeyJwk": {"kty": "EC", "crv": "P-256", "x": "*"}}, "invalid publicKeyJwk"),
    ],
)
def test_did_vm_rejections(vm: dict[str, Any], match: str) -> None:
    with pytest.raises(CredentialError, match=match):
        did_web_key(ES.kid, "ES256", did_doc(ES, **vm))


def test_did_kid_and_jwk_shape() -> None:
    with pytest.raises(CredentialError, match="kid must be"):
        did_web_key("did:web:evil.example#k", "ES256", did_doc(ES))
    with pytest.raises(CredentialError, match="must be an object"):
        jwk_to_pem([])  # type: ignore[arg-type]
    doc = did_doc(ES)
    doc["assertionMethod"] = [{"id": ES.kid}]
    assert did_web_key(ES.kid, "ES256", doc).source == "did:web"


def test_resolve_did_bad_json() -> None:
    with pytest.raises(CredentialError, match="not valid JSON"):
        verify(ES.jws(credential()), resolve_did=True, fetch=lambda u, m: b"{")


# --- CLI --------------------------------------------------------------------------------


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trust, "pinned_keys", lambda: dict(KEYS))
    monkeypatch.setattr(vc, "pinned_keys", lambda: dict(KEYS))
    monkeypatch.setattr(vc, "utcnow", lambda: NOW)


def test_cli_cred_verify(tmp_path: Path, pinned: None, capsys: pytest.CaptureFixture[str]) -> None:
    sc = scorecard()
    cred = tmp_path / "c.jwt"
    cred.write_text(ES.jws(credential(sc)))
    scp = tmp_path / "sc.json"
    scp.write_text(json.dumps(sc))
    sl = tmp_path / "sl.jwt"
    sl.write_text(ES.jws(status_list()))
    assert main(["cred", "verify", str(cred)]) == 3
    out = capsys.readouterr().out
    assert "pinned VEXLARI keyset" in out and "NOT checked (exit 3)" in out
    assert (
        main(["cred", "verify", str(cred), "--scorecard", str(scp), "--status-list", str(sl)]) == 0
    )
    out = capsys.readouterr().out
    assert "hash and key fields match" in out and "clear" in out and "NOT" not in out
    assert main(["cred", "verify", str(cred), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["key_source"] == "pinned"
    assert main(["cred", "verify", str(cred), "--json", "--status-list", str(sl)]) == 0
    capsys.readouterr()
    sl.write_text(ES.jws(status_list((94567,))))
    assert main(["cred", "verify", str(cred), "--status-list", str(sl)]) == 1
    assert "revoked" in capsys.readouterr().err


def test_cli_cred_resolve_did_label(
    tmp_path: Path, pinned: None, capsys: pytest.CaptureFixture[str], monkeypatch: Any
) -> None:
    monkeypatch.setattr(vc, "_default_fetch", lambda u, m: json.dumps(did_doc(ES)).encode())
    cred = tmp_path / "c.jwt"
    cred.write_text(ES.jws(credential()))
    assert main(["cred", "verify", str(cred), "--resolve-did"]) == 3
    assert "did:web document fetched" in capsys.readouterr().out


def test_cli_cred_unpinned_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cred = tmp_path / "c.jwt"
    cred.write_text(ES.jws(credential()))
    assert main(["cred", "verify", str(cred)]) == 1
    assert "not a pinned VEXLARI key" in capsys.readouterr().err


def test_cli_file_size_cap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    big = tmp_path / "big.jwt"
    big.write_bytes(b"a" * (3 * 1024 * 1024))
    assert main(["cred", "verify", str(big)]) == 1
    assert "exceeds" in capsys.readouterr().err


def test_get_bytes_caps_and_redirects() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from provingground._http import HTTPCallError, get_bytes

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1/elsewhere")
                self.end_headers()
                return
            if self.path in ("/slow", "/slow-headers"):
                import time

                if self.path == "/slow-headers":
                    self.wfile.write(b"HTTP/1.0 200 OK\r\n")
                    for _ in range(8):  # one header byte every 0.5 s
                        self.wfile.write(b"X")
                        self.wfile.flush()
                        time.sleep(0.5)
                    return
                self.send_response(200)
                self.end_headers()
                for _ in range(8):  # one body byte every 0.5 s
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.5)
                return
            if self.path == "/missing":
                self.send_response(404)
                self.end_headers()
                return
            body = b"x" * 100
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert get_bytes(base + "/ok", timeout=5, max_bytes=100, https_only=False) == b"x" * 100
        with pytest.raises(HTTPCallError, match="exceeds"):
            get_bytes(base + "/ok", timeout=5, max_bytes=10, https_only=False)
        with pytest.raises(HTTPCallError, match="redirect"):
            get_bytes(base + "/redirect", timeout=5, max_bytes=100, https_only=False)
        import time

        for path in ("/slow", "/slow-headers"):
            start = time.monotonic()
            with pytest.raises(HTTPCallError, match="exceeded"):
                get_bytes(base + path, timeout=1.0, max_bytes=100, https_only=False)
            assert time.monotonic() - start <= 1.0 + 0.3
        with pytest.raises(HTTPCallError, match="HTTP 404"):
            get_bytes(base + "/missing", timeout=5, max_bytes=100, https_only=False)
        with pytest.raises(HTTPCallError, match="failed"):
            get_bytes("http://127.0.0.1:1/x", timeout=5, max_bytes=100, https_only=False)
        with pytest.raises(HTTPCallError, match="https"):
            get_bytes(base + "/ok", timeout=5, max_bytes=100)
    finally:
        srv.shutdown()
