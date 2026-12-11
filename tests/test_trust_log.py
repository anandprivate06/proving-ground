from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from provingground import trust
from provingground.cli import main
from provingground.trust.log import (
    EMPTY_ROOT,
    LOG_NAME,
    LOG_ORIGIN,
    LogError,
    consistency_proof,
    entry_leaf_hash,
    inclusion_proof,
    leaf_hash,
    merkle_root,
    parse_consistency_proof,
    parse_inclusion_proof,
    root_from_inclusion_proof,
    verify_consistency,
    verify_inclusion,
    verify_sth,
)
from tests.trust_helpers import es_signer, log_entry, other_signer

FIXTURES = Path(__file__).parent / "fixtures" / "trust"
# transparency-dev/merkle testdata (Apache-2.0), RFC 6962 hashing; see fixtures/trust/README.md
VECTORS = json.loads((FIXTURES / "merkle_vectors.json").read_text())
# RFC 6962 test leaves and roots (transparency-dev/merkle testonly/constants.go).
LEAVES = [
    bytes.fromhex(h)
    for h in [
        "",
        "00",
        "10",
        "2021",
        "3031",
        "40414243",
        "5051525354555657",
        "606162636465666768696a6b6c6d6e6f",
    ]
]
ROOTS = [
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
    "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
    "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
    "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
    "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
    "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
    "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
]
ES = es_signer()
KEYS = {ES.key_id: ES.pinned_for("sth")}


def _b(value: str | None) -> bytes:
    return base64.b64decode(value) if value else b""


def test_rfc6962_roots() -> None:
    hashes = [leaf_hash(x) for x in LEAVES]
    for size, root in enumerate(ROOTS):
        assert merkle_root(hashes[:size]).hex() == root
    assert EMPTY_ROOT.hex() == ROOTS[0]


@pytest.mark.parametrize("probe", VECTORS["inclusion"], ids=lambda p: p["file"])
def test_inclusion_vectors(probe: dict[str, Any]) -> None:
    args = (
        probe["leafIdx"],
        probe["treeSize"],
        _b(probe["leafHash"]),
        [_b(x) for x in probe["proof"] or []],
        _b(probe["root"]),
    )
    if probe["wantErr"]:
        with pytest.raises(LogError):
            verify_inclusion(*args)
    else:
        verify_inclusion(*args)


@pytest.mark.parametrize("probe", VECTORS["consistency"], ids=lambda p: p["file"])
def test_consistency_vectors(probe: dict[str, Any]) -> None:
    root1, root2 = _b(probe["root1"]), _b(probe["root2"])
    args = (probe["size1"], probe["size2"], root1, root2, [_b(x) for x in probe["proof"] or []])
    if probe["wantErr"] or len(root1) != 32 or len(root2) != 32:
        # Stricter than the reference: a root that is not 32 bytes is always rejected (one
        # upstream probe uses placeholder roots with equal sizes and expects success).
        with pytest.raises(LogError):
            verify_consistency(*args)
    else:
        verify_consistency(*args)


@settings(max_examples=150, deadline=None)
@given(st.integers(1, 300), st.data())
def test_generated_inclusion_proofs_verify(n: int, data: st.DataObject) -> None:
    hashes = [leaf_hash(i.to_bytes(4, "big")) for i in range(n)]
    root = merkle_root(hashes)
    index = data.draw(st.integers(0, n - 1))
    path = inclusion_proof(hashes, index)
    verify_inclusion(index, n, hashes[index], path, root)
    assert root_from_inclusion_proof(index, n, hashes[index], path) == root
    # Any other leaf, index or tree size fails.
    with pytest.raises(LogError):
        verify_inclusion(index, n, leaf_hash(b"other"), path, root)
    if n > 1:
        with pytest.raises(LogError):
            verify_inclusion((index + 1) % n, n, hashes[index], path, root)
    if path:
        k = data.draw(st.integers(0, len(path) - 1))
        bad = list(path)
        bad[k] = bytes(32)
        with pytest.raises(LogError):
            verify_inclusion(index, n, hashes[index], bad, root)


@settings(max_examples=150, deadline=None)
@given(st.integers(1, 300), st.data())
def test_generated_consistency_proofs_verify(n: int, data: st.DataObject) -> None:
    hashes = [leaf_hash(i.to_bytes(4, "big")) for i in range(n)]
    m = data.draw(st.integers(0, n))
    path = consistency_proof(hashes, m)
    first, second = merkle_root(hashes[:m]), merkle_root(hashes)
    verify_consistency(m, n, first, second, path)
    if 0 < m < n:
        # A rewritten history (one old leaf changed) is detected.
        changed = list(hashes)
        changed[data.draw(st.integers(0, m - 1))] = leaf_hash(b"rewritten")
        with pytest.raises(LogError):
            verify_consistency(m, n, merkle_root(changed[:m]), second, path)
        with pytest.raises(LogError):
            verify_consistency(m, n, first, merkle_root(changed), path)
        with pytest.raises(LogError):
            verify_consistency(m, n, first, second, path[:-1])


def test_proof_generation_ranges() -> None:
    with pytest.raises(LogError):
        inclusion_proof([], 0)
    with pytest.raises(LogError):
        consistency_proof([leaf_hash(b"")], 2)
    assert consistency_proof([leaf_hash(b"")], 1) == []


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0, 1, b"x", [], bytes(32)), "32 bytes"),
        ((1, 1, bytes(32), [], bytes(32)), "smaller than"),
        ((-1, 1, bytes(32), [], bytes(32)), "integer"),
        ((True, 1, bytes(32), [], bytes(32)), "integer"),
        ((0, 2**63, bytes(32), [], bytes(32)), "integer"),
        ((0, 1, bytes(32), [bytes(32)] * 129, bytes(32)), "more than"),
        ((0, 1, bytes(32), [b"x"], bytes(32)), "32 bytes"),
        ((0, 1, bytes(32), [bytes(32)], bytes(32)), "too long"),
        ((0, 2, bytes(32), [], bytes(32)), "too short"),
    ],
)
def test_inclusion_input_checks(args: tuple[Any, ...], match: str) -> None:
    with pytest.raises(LogError, match=match):
        verify_inclusion(*args)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((2, 1, bytes(32), bytes(32), []), "must not exceed"),
        ((1, 1, bytes(32), bytes(32), [bytes(32)]), "must be empty"),
        ((1, 1, bytes(32), b"\x01" * 32, []), "different root"),
        ((0, 5, EMPTY_ROOT, bytes(32), [bytes(32)]), "empty tree must be empty"),
        ((0, 5, b"\x42" * 32, b"\x43" * 32, []), "empty-tree root"),
        ((0, 0, b"\x42" * 32, b"\x42" * 32, []), "empty-tree root"),
        ((1, 2, bytes(32), bytes(32), []), "is empty"),
        ((1, 2, b"x", bytes(32), [bytes(32)]), "32 bytes"),
        ((3, 4, bytes(32), bytes(32), [bytes(32)] * 6), "too long"),
    ],
)
def test_consistency_input_checks(args: tuple[Any, ...], match: str) -> None:
    with pytest.raises(LogError, match=match):
        verify_consistency(*args)


def test_empty_to_any_is_consistent() -> None:
    verify_consistency(0, 3, EMPTY_ROOT, bytes(32), [])


def test_entry_leaf_hash() -> None:
    from provingground.jcs import canonicalize

    entry = log_entry()
    assert entry_leaf_hash(entry) == leaf_hash(canonicalize(entry))
    # v1 is additive: unknown members are allowed and hashed.
    assert entry_leaf_hash({**entry, "future": 1}) != entry_leaf_hash(entry)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"format": "x"}, "format"),
        ({"scorecard_sha256": "AB" * 32}, "scorecard_sha256"),
        ({"agent_hash": None}, "agent_hash"),
        ({"suite": "x"}, "suite must be"),
        ({"suite": {"name": "", "version": "1", "sha256": "b" * 64}}, "suite.name"),
        ({"suite": {"name": "n", "version": "1", "sha256": "x"}}, "suite.sha256"),
        ({"credential_id": ""}, "credential_id"),
        ({"assessment": 1}, "assessment"),
        ({"tier": 4}, "tier"),
        ({"tier": True}, "tier"),
        ({"issued": "2026-12-03T00:00:00+01:00"}, "UTC"),
        ({"issued": "2026-13-03T00:00:00Z"}, "issued"),
        ({"status_list_index": 5}, "status_list_index"),
    ],
)
def test_entry_rules(change: dict[str, Any], match: str) -> None:
    with pytest.raises(LogError, match=match):
        entry_leaf_hash(log_entry(**change))
    with pytest.raises(LogError, match="format"):
        entry_leaf_hash([])  # type: ignore[arg-type]


def test_parse_proofs() -> None:
    assert parse_inclusion_proof({"leaf_index": 0, "tree_size": 1, "inclusion_path": []}) == (
        0,
        1,
        [],
    )
    assert parse_consistency_proof(
        {"tree_size_1": 1, "tree_size_2": 2, "consistency_path": ["0" * 64]}
    ) == (1, 2, [bytes(32)])
    with pytest.raises(LogError, match="JSON object"):
        parse_inclusion_proof([])  # type: ignore[arg-type]
    with pytest.raises(LogError, match="JSON object"):
        parse_consistency_proof([])  # type: ignore[arg-type]
    with pytest.raises(LogError, match="list of at most"):
        parse_inclusion_proof({"leaf_index": 0, "tree_size": 1, "inclusion_path": "x"})
    with pytest.raises(LogError, match="hex"):
        parse_inclusion_proof({"leaf_index": 0, "tree_size": 1, "inclusion_path": ["AB" * 32]})


# --- signed tree heads ------------------------------------------------------------------


def sth(size: int, root: bytes, signer: Any = ES, **extra: Any) -> dict[str, Any]:
    doc = {
        "format": "vexlari-sth/1",
        "log": LOG_NAME,
        "origin": LOG_ORIGIN,
        "tree_size": size,
        "root_hash": root.hex(),
        "timestamp": "2026-12-03T00:00:00Z",
        **extra,
    }
    return signer.sign_doc(doc)  # type: ignore[no-any-return]


def test_sth_pinned_and_supplied() -> None:
    head = verify_sth(sth(3, bytes(32)), keyset=KEYS)
    assert (head.tree_size, head.key_source, head.log) == (3, "pinned", LOG_NAME)
    head = verify_sth(sth(3, bytes(32)), public_key_pem=ES.pem)
    assert head.key_source == "supplied"


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        ({"format": "x"}, "format"),
        ({"extra": 1}, "unknown STH members"),
        ({"log": ""}, "log must be"),
        ({"origin": None}, "origin must be"),
        ({"tree_size": -1}, "integer"),
        ({"root_hash": "AB" * 32}, "hex"),
        ({"timestamp": "2026-12-03"}, "timezone"),
    ],
)
def test_sth_shape(doc: dict[str, Any], match: str) -> None:
    with pytest.raises(LogError, match=match):
        verify_sth({**sth(1, bytes(32)), **doc}, keyset=KEYS)


def test_sth_empty_root_alg_and_vexlari_name() -> None:
    with pytest.raises(LogError, match="empty-tree root"):
        verify_sth(sth(0, bytes(32)), keyset=KEYS)
    assert verify_sth(sth(0, EMPTY_ROOT), keyset=KEYS).tree_size == 0
    with pytest.raises(LogError, match="VEXLARI STH must be for log"):
        verify_sth(sth(1, bytes(32), log="other"), keyset=KEYS)
    with pytest.raises(LogError, match="VEXLARI STH must be for log"):
        verify_sth(sth(1, bytes(32), origin="example.org/log"), keyset=KEYS)
    # Own logs (supplied key) may use any name.
    assert verify_sth(sth(1, bytes(32), log="mine"), public_key_pem=ES.pem).log == "mine"
    doc = sth(1, bytes(32))
    doc["signature"] = {**doc["signature"], "alg": "RS256"}
    with pytest.raises(LogError, match="alg must be one of"):
        verify_sth(doc, public_key_pem=ES.pem)


def test_sth_signature_failures() -> None:
    with pytest.raises(LogError, match="not a pinned"):
        verify_sth(sth(1, bytes(32)), keyset={})
    with pytest.raises(LogError, match="does not verify"):
        verify_sth(sth(1, bytes(32), signer=other_signer()), keyset=KEYS)
    with pytest.raises(LogError, match="does not verify"):
        verify_sth(sth(1, bytes(32), signer=other_signer()), public_key_pem=ES.pem)
    with pytest.raises(LogError, match="format"):
        verify_sth([], keyset=KEYS)  # type: ignore[arg-type]


# --- CLI --------------------------------------------------------------------------------


@pytest.fixture
def log_files(tmp_path: Path) -> dict[str, Path]:
    entries = [log_entry(i) for i in range(7)]
    hashes = [entry_leaf_hash(e) for e in entries]
    files = {
        "entry": entries[5],
        "old": sth(4, merkle_root(hashes[:4])),
        "new": sth(7, merkle_root(hashes)),
        "inc": {
            "leaf_index": 5,
            "tree_size": 7,
            "inclusion_path": [h.hex() for h in inclusion_proof(hashes, 5)],
        },
        "con": {
            "tree_size_1": 4,
            "tree_size_2": 7,
            "consistency_path": [h.hex() for h in consistency_proof(hashes, 4)],
        },
        "inc_wrong_size": {
            "leaf_index": 1,
            "tree_size": 4,
            "inclusion_path": [h.hex() for h in inclusion_proof(hashes[:4], 1)],
        },
        "other_log": {**sth(7, merkle_root(hashes), log="other")},
    }
    out = {}
    for name, doc in files.items():
        out[name] = tmp_path / f"{name}.json"
        out[name].write_text(json.dumps(doc))
    out["pem"] = tmp_path / "k.pem"
    out["pem"].write_bytes(ES.pem)
    out["leaf"] = tmp_path / "leaf.txt"
    out["leaf"].write_text(hashes[5].hex())
    return out


def test_cli_log_with_public_key(
    log_files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    f = log_files
    inc = ["log", "verify-inclusion", "--sth", str(f["new"]), "--proof", str(f["inc"])]
    assert main([*inc, "--entry", str(f["entry"]), "--public-key", str(f["pem"])]) == 0
    out = capsys.readouterr().out
    assert "inclusion: OK" in out and "NOT a pinned VEXLARI key" in out
    leaf = f["leaf"].read_text()
    assert main([*inc, "--leaf-hash", leaf, "--public-key", str(f["pem"])]) == 0
    capsys.readouterr()
    assert main([*inc, "--leaf-hash", "00" * 32, "--public-key", str(f["pem"])]) == 1
    assert "does not lead to the root" in capsys.readouterr().err
    assert main([*inc, "--public-key", str(f["pem"])]) == 1
    assert "exactly one of" in capsys.readouterr().err
    assert main([*inc, "--leaf-hash", "zz", "--public-key", str(f["pem"])]) == 1
    assert "64 hex" in capsys.readouterr().err
    bad = ["log", "verify-inclusion", "--sth", str(f["new"]), "--proof"]
    assert (
        main([*bad, str(f["inc_wrong_size"]), "--leaf-hash", leaf, "--public-key", str(f["pem"])])
        == 1
    )
    assert "tree size 4" in capsys.readouterr().err

    con = ["log", "verify-consistency", "--old-sth", str(f["old"]), "--new-sth"]
    assert main([*con, str(f["new"]), "--proof", str(f["con"]), "--public-key", str(f["pem"])]) == 0
    assert "append-only" in capsys.readouterr().out
    assert main([*con, str(f["old"]), "--proof", str(f["con"]), "--public-key", str(f["pem"])]) == 1
    assert "proof is for sizes" in capsys.readouterr().err
    assert (
        main([*con, str(f["other_log"]), "--proof", str(f["con"]), "--public-key", str(f["pem"])])
        == 1
    )
    assert "different logs" in capsys.readouterr().err


def test_cli_log_pinned(
    log_files: dict[str, Path], capsys: pytest.CaptureFixture[str], monkeypatch: Any
) -> None:
    f = log_files
    args = ["log", "verify-inclusion", "--sth", str(f["new"]), "--proof", str(f["inc"])]
    assert main([*args, "--entry", str(f["entry"])]) == 1  # not in the shipped keyset
    assert "not a pinned VEXLARI key" in capsys.readouterr().err
    monkeypatch.setattr(trust, "pinned_keys", lambda: dict(KEYS))
    assert main([*args, "--entry", str(f["entry"])]) == 0
    assert "signed by a pinned VEXLARI key" in capsys.readouterr().out


def test_cli_rejects_non_object_and_duplicates(
    log_files: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arr = tmp_path / "arr.json"
    arr.write_text("[]")
    dup = tmp_path / "dup.json"
    dup.write_text('{"tree_size": 1, "tree_size": 2}')
    for bad in (arr, dup):
        rc = main(
            [
                "log",
                "verify-inclusion",
                "--sth",
                str(bad),
                "--proof",
                str(log_files["inc"]),
                "--leaf-hash",
                "00" * 32,
            ]
        )
        assert rc == 1
    err = capsys.readouterr().err
    assert "expected a JSON object" in err and "duplicate" in err
