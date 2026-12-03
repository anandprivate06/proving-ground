from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("opentimestamps")

from opentimestamps.core.notary import PendingAttestation
from opentimestamps.core.op import OpSHA1, OpSHA256
from opentimestamps.core.serialize import BytesSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile, Timestamp

from provingground.cli import main
from provingground.trust.anchor import (
    AnchorError,
    _target,
    check_block_header,
    parse_ots,
    verify_anchor,
)
from tests.trust_helpers import es_signer

FIXTURES = Path(__file__).parent / "fixtures" / "trust"
# opentimestamps-client examples/hello-world.txt(.ots), anchored in Bitcoin block 358391.
PROOF = (FIXTURES / "hello-world.txt.ots").read_bytes()
DIGEST = hashlib.sha256((FIXTURES / "hello-world.txt").read_bytes()).digest()
# Header of block 358391 (public chain data; hash 000000000000000003e892...a2319).
HEADER = bytes.fromhex((FIXTURES / "block-358391.hex").read_text().strip())


def _pending(digest: bytes, op: Any = None) -> bytes:
    ts = Timestamp(digest)
    ts.attestations.add(PendingAttestation("https://calendar.example"))
    ctx = BytesSerializationContext()
    DetachedTimestampFile(OpSHA256() if op is None else op, ts).serialize(ctx)
    return bytes(ctx.getbytes())


def test_unverified_without_header() -> None:
    result = verify_anchor(PROOF, DIGEST)
    assert result.status == "unverified"
    assert [a.height for a in result.attestations] == [358391]


BLOCK_HASH = "000000000000000003e892881a8cdcdc117c06d444057c98b6f04a9ee75a2319"


def _forged_easy_header(commitment: bytes) -> bytes:
    """Review repro: a header with attacker-chosen easy nBits (regtest limit 0x207fffff)."""
    for nonce in range(10**6):
        h = (
            struct.pack("<I", 1)
            + bytes(32)
            + commitment
            + struct.pack("<III", 1700000000, 0x207FFFFF, nonce)
        )
        if int.from_bytes(hashlib.sha256(hashlib.sha256(h).digest()).digest(), "little") <= (
            0x7FFFFF << (8 * (0x20 - 3))
        ):
            return h
    raise AssertionError("unreachable")


def test_header_without_trusted_hash_is_not_verified() -> None:
    result = verify_anchor(PROOF, DIGEST, block_headers=[HEADER])
    assert result.status == "unverified"
    assert result.reason is not None and "not authenticated" in result.reason
    assert result.to_dict()["height_source"].startswith("attestation")


def test_forged_low_difficulty_header_is_rejected() -> None:
    commitment = next(a for a in parse_ots(PROOF, DIGEST) if a.kind == "bitcoin").commitment
    forged = _forged_easy_header(commitment)
    with pytest.raises(AnchorError, match="mainnet range"):
        verify_anchor(PROOF, DIGEST, block_headers=[forged])
    with pytest.raises(AnchorError, match="mainnet range"):
        verify_anchor(PROOF, DIGEST, block_headers=[forged], expected_block_hashes=[BLOCK_HASH])


def test_expected_hash_mismatch_and_format() -> None:
    with pytest.raises(AnchorError, match="does not match any supplied header"):
        verify_anchor(PROOF, DIGEST, block_headers=[HEADER], expected_block_hashes=["00" * 32])
    with pytest.raises(AnchorError, match="does not match any supplied header"):
        verify_anchor(PROOF, DIGEST, expected_block_hashes=[BLOCK_HASH])
    with pytest.raises(AnchorError, match="64 hex"):
        verify_anchor(PROOF, DIGEST, block_headers=[HEADER], expected_block_hashes=["xyz"])


def test_verified_with_real_header() -> None:
    result = verify_anchor(
        PROOF, DIGEST, block_headers=[HEADER], expected_block_hashes=[BLOCK_HASH.upper()]
    )
    assert result.status == "verified" and result.reason is None
    assert result.height == 358391
    assert result.block_hash == BLOCK_HASH
    assert result.block_time is not None and result.block_time.isoformat().startswith("2015-05-28")
    assert result.to_dict()["status"] == "verified"


def test_pending() -> None:
    digest = hashlib.sha256(b"sth root").digest()
    result = verify_anchor(_pending(digest), digest)
    assert result.status == "pending"
    assert result.attestations[0].uri == "https://calendar.example"
    assert result.to_dict()["attestations"][0]["kind"] == "pending"


def test_wrong_digest_and_hash_op() -> None:
    with pytest.raises(AnchorError, match="different digest"):
        verify_anchor(PROOF, bytes(32))
    with pytest.raises(AnchorError, match="32 bytes"):
        verify_anchor(PROOF, b"short")
    sha1 = hashlib.sha1(b"x").digest()
    with pytest.raises(AnchorError, match="SHA-256"):
        parse_ots(_pending(sha1, OpSHA1()), bytes(32))


def test_malformed_proofs() -> None:
    with pytest.raises(AnchorError, match="malformed"):
        parse_ots(b"not an ots file", DIGEST)
    with pytest.raises(AnchorError, match="malformed"):
        parse_ots(PROOF + b"\x00", DIGEST)  # trailing bytes
    with pytest.raises(AnchorError, match="malformed"):
        parse_ots(PROOF[:-5], DIGEST)
    with pytest.raises(AnchorError, match="exceeds"):
        parse_ots(b"\x00" * (64 * 1024 + 1), DIGEST)


def test_header_checks() -> None:
    with pytest.raises(AnchorError, match="80 bytes"):
        check_block_header(HEADER[:79])
    tampered = HEADER[:76] + b"\x00\x00\x00\x00"  # different nonce: PoW no longer holds
    with pytest.raises(AnchorError, match="proof-of-work"):
        check_block_header(tampered)
    other_root = HEADER[:36] + bytes(32) + HEADER[68:]
    with pytest.raises(AnchorError, match=r"proof-of-work|does not match"):
        verify_anchor(PROOF, DIGEST, block_headers=[other_root])
    with pytest.raises(AnchorError, match="negative"):
        _target(0x04800000)
    assert _target(0x03123456) == 0x123456
    assert _target(0x02123456) == 0x1234


def test_header_not_matching_any_attestation(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.trust import anchor

    monkeypatch.setattr(anchor, "check_block_header", lambda h: (bytes(32), None, "00" * 32))
    with pytest.raises(AnchorError, match="does not match any"):
        verify_anchor(PROOF, DIGEST, block_headers=[HEADER])


# --- CLI --------------------------------------------------------------------------------


def test_cli_anchor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proof = tmp_path / "p.ots"
    proof.write_bytes(PROOF)
    base = ["anchor", "verify", str(proof), "--digest", DIGEST.hex()]
    assert main(base) == 3
    assert "UNVERIFIED" in capsys.readouterr().out
    assert main([*base, "--header", HEADER.hex()]) == 3
    out = capsys.readouterr().out
    assert "UNVERIFIED (header not authenticated" in out and "--expected-block-hash" in out
    trusted = ["--expected-block-hash", BLOCK_HASH]
    assert main([*base, "--header", HEADER.hex(), *trusted]) == 0
    out = capsys.readouterr().out
    assert "VERIFIED" in out and "not that any result is correct" in out
    assert "not proven by the header" in out
    assert main([*base, "--header", HEADER.hex(), "--expected-block-hash", "11" * 32]) == 1
    assert "does not match any supplied header" in capsys.readouterr().err
    hdr_file = str(FIXTURES / "block-358391.hex")
    assert main([*base, "--block-header", hdr_file, *trusted, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["height"] == 358391
    assert main([*base, "--block-header", "abcd"]) == 1
    assert "error" in capsys.readouterr().err
    assert main(["anchor", "verify", str(proof)]) == 1
    assert "exactly one of" in capsys.readouterr().err


def test_cli_anchor_pending_from_sth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    signer = es_signer()
    root = hashlib.sha256(b"daily root").digest()
    sth = signer.sign_doc(
        {
            "format": "vexlari-sth/1",
            "log": "test-log",
            "origin": "example.org/log",
            "tree_size": 9,
            "root_hash": root.hex(),
            "timestamp": "2026-12-03T00:00:00Z",
        }
    )
    sth_path = tmp_path / "sth.json"
    sth_path.write_text(json.dumps(sth))
    pem = tmp_path / "k.pem"
    pem.write_bytes(signer.pem)
    proof = tmp_path / "p.ots"
    proof.write_bytes(_pending(root))
    args = ["anchor", "verify", str(proof), "--sth", str(sth_path), "--public-key", str(pem)]
    assert main(args) == 3
    assert "PENDING" in capsys.readouterr().out
