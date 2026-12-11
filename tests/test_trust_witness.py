from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from provingground import _http
from provingground.cli import main
from provingground.trust import PinnedKey
from provingground.trust import witness as w
from provingground.trust.log import (
    LOG_NAME,
    LOG_ORIGIN,
    consistency_proof,
    leaf_hash,
    merkle_root,
)
from tests.trust_helpers import es_signer, other_signer, ps_signer, status_list

BASE = "https://log.example.test"
NOW = datetime(2026, 12, 4, tzinfo=UTC)
LOG = es_signer("log-key")
CRED = ps_signer("cred-key")
KEYSET: dict[str, PinnedKey] = {
    LOG.key_id: LOG.pinned_for("sth"),
    CRED.key_id: CRED.pinned_for("credential"),
}
LEAVES = [leaf_hash(bytes([i])) for i in range(20)]


_STHS: dict[tuple[Any, ...], dict[str, Any]] = {}


def sth_doc(
    size: int, *, root: bytes | None = None, signer: Any = LOG, ts: str | None = None
) -> dict[str, Any]:
    key = (size, root, id(signer), ts)
    if key not in _STHS:
        _STHS[key] = _sign_sth(size, root, signer, ts)
    return _STHS[key]


def _sign_sth(size: int, root: bytes | None, signer: Any, ts: str | None) -> dict[str, Any]:
    return signer.sign_doc(  # type: ignore[no-any-return]
        {
            "format": "vexlari-sth/1",
            "log": LOG_NAME,
            "origin": LOG_ORIGIN,
            "tree_size": size,
            "root_hash": (root or merkle_root(LEAVES[:size])).hex(),
            "timestamp": ts or f"2026-12-03T{size:02d}:00:00Z",
        }
    )


def proof_doc(first: int, second: int, path: list[bytes] | None = None) -> dict[str, Any]:
    p = consistency_proof(LEAVES[:second], first) if path is None else path
    return {"tree_size_1": first, "tree_size_2": second, "consistency_path": [h.hex() for h in p]}


_TOKENS: dict[str, bytes] = {}


def status_token(**kw: Any) -> bytes:
    kw.setdefault("url", f"{BASE}/credentials/status/1")
    kw.setdefault("validUntil", "2999-01-01T00:00:00Z")  # the CLI tests use the real clock
    # ECDSA/PSS signatures are randomised: sign each distinct list once so that two fetches
    # of "the same" document are byte-identical, as from a real server.
    key = json.dumps(kw, sort_keys=True)
    if key not in _TOKENS:
        _TOKENS[key] = CRED.jws(status_list(**kw)).encode()
    return _TOKENS[key]


class Net:
    """Fake HTTP layer: url -> bytes (or an exception to raise); records every request."""

    def __init__(self, routes: dict[str, bytes | Exception]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def __call__(self, url: str, max_bytes: int) -> bytes:
        self.calls.append(url)
        got = self.routes.get(url)
        if got is None:
            raise w.LogNotLive(f"HTTP 404 from {url}")
        if isinstance(got, Exception):
            raise got
        if len(got) > max_bytes:
            raise w.WitnessError("too big")
        return got


def routes(
    size: int, *, proof_from: int | None = None, **extra: Any
) -> dict[str, bytes | Exception]:
    r: dict[str, bytes | Exception] = {
        f"{BASE}/log/1/sth": json.dumps(sth_doc(size, **extra)).encode(),
        f"{BASE}/credentials/status/1": status_token(),
    }
    if proof_from is not None:
        r[f"{BASE}/log/1/proof/consistency?first={proof_from}&second={size}"] = json.dumps(
            proof_doc(proof_from, size)
        ).encode()
    return r


def run(state: Path, net: Net, keyset: Any = KEYSET, **kw: Any) -> w.WitnessResult:
    return w.witness(BASE, state, keyset, fetch=net, now=NOW, **kw)


def snapshot(state: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(state.glob("*"))} if state.exists() else {}


def test_first_witness_and_status_hashes(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    token = status_token()
    r = routes(5)
    r[f"{BASE}/credentials/status/1"] = token
    res = run(state, Net(r))
    assert res.status == "witnessed" and res.tree_size == 5
    assert (state / "latest").read_text() == "5-20261203T050000Z.json\n"
    rec = json.loads((state / "5-20261203T050000Z.json").read_text())
    assert rec["format"] == w.WITNESS_FORMAT
    assert rec["sth"]["tree_size"] == 5
    assert rec["status_lists"] == [
        {
            "id": 1,
            "sha256": hashlib.sha256(token).hexdigest(),
            "valid_until": "2999-01-01T00:00:00Z",
        }
    ]


def test_growth_with_consistency_proof(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(5)))
    net = Net(routes(13, proof_from=5))
    res = run(state, net)
    assert res.status == "witnessed" and res.tree_size == 13
    assert any("proof/consistency?first=5&second=13" in c for c in net.calls)
    assert (state / "latest").read_text() == "13-20261203T130000Z.json\n"
    assert len(list(state.glob("*.json"))) == 2


def test_unchanged_writes_nothing_and_skips_proof(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(5)))
    before = snapshot(state)
    net = Net(routes(5))
    assert run(state, net).status == "unchanged"
    assert snapshot(state) == before
    assert not any("proof" in c for c in net.calls)


def test_same_sth_new_status_list_rewrites_record(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(5)))
    r = routes(5)
    r[f"{BASE}/credentials/status/1"] = status_token(validUntil="2026-12-11T00:00:00Z")
    assert run(state, Net(r)).status == "witnessed"
    rec = json.loads((state / "5-20261203T050000Z.json").read_text())
    assert rec["status_lists"][0]["valid_until"] == "2026-12-11T00:00:00Z"


def test_deterministic_output(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, Net(routes(5)))
    run(b, Net(routes(5)))
    assert snapshot(a) == snapshot(b)
    assert snapshot(a)["latest"] == b"5-20261203T050000Z.json\n"
    text = (a / "5-20261203T050000Z.json").read_text()
    assert text.endswith("}\n") and "\r" not in text
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"


def test_multiple_status_lists(tmp_path: Path) -> None:
    r = routes(5)
    r[f"{BASE}/credentials/status/2"] = status_token(url=f"{BASE}/credentials/status/2")
    run(tmp_path, Net(r), status_lists=[2, 1, 2])
    rec = json.loads((tmp_path / "5-20261203T050000Z.json").read_text())
    assert [x["id"] for x in rec["status_lists"]] == [1, 2]


def fork_check(tmp_path: Path, second: dict[str, bytes | Exception], match: str) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(13)))
    before = snapshot(state)
    with pytest.raises(w.WitnessFork, match=match):
        run(state, Net(second))
    assert snapshot(state) == before


def test_fork_size_decrease(tmp_path: Path) -> None:
    fork_check(tmp_path, routes(5), "decreased from 13 to 5")


def test_fork_same_size_different_root(tmp_path: Path) -> None:
    other = merkle_root([*LEAVES[:12], leaf_hash(b"evil")])
    fork_check(tmp_path, routes(13, root=other, ts="2026-12-04T00:00:00Z"), "two different roots")


def test_fork_bad_proof(tmp_path: Path) -> None:
    r = routes(17)
    bad = consistency_proof(LEAVES[:17], 13)
    bad[0] = bytes(32)
    r[f"{BASE}/log/1/proof/consistency?first=13&second=17"] = json.dumps(
        proof_doc(13, 17, bad)
    ).encode()
    fork_check(tmp_path, r, "no valid consistency proof")


def test_fork_wrong_sizes_in_proof(tmp_path: Path) -> None:
    r = routes(17)
    r[f"{BASE}/log/1/proof/consistency?first=13&second=17"] = json.dumps(proof_doc(12, 17)).encode()
    fork_check(tmp_path, r, "proof is for sizes")


def test_fork_proof_not_json(tmp_path: Path) -> None:
    r = routes(17)
    r[f"{BASE}/log/1/proof/consistency?first=13&second=17"] = b"nope"
    fork_check(tmp_path, r, "consistency proof")


def test_proof_404_is_error_not_soft(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(13)))
    with pytest.raises(w.WitnessError, match="404") as ei:
        run(state, Net(routes(17)))
    assert not isinstance(ei.value, w.LogNotLive)


def test_forged_chain_of_other_log_name(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(13)))
    doc = LOG.sign_doc(
        {**{k: v for k, v in sth_doc(17).items() if k != "signature"}, "log": "other"}
    )
    r = routes(17)
    r[f"{BASE}/log/1/sth"] = json.dumps(doc).encode()
    with pytest.raises(w.WitnessFork, match="does not verify"):
        run(state, Net(r))


def test_wrong_key_rejected(tmp_path: Path) -> None:
    r = routes(5, signer=other_signer())
    with pytest.raises(w.WitnessFork, match="does not verify"):
        run(tmp_path / "s", Net(r))
    assert not (tmp_path / "s").exists()


def test_sth_key_missing_from_nonempty_keyset(tmp_path: Path) -> None:
    keyset = {CRED.key_id: CRED.pinned_for("credential")}
    with pytest.raises(w.WitnessFork, match="not a pinned VEXLARI key"):
        run(tmp_path / "s", Net(routes(5)), keyset)


def test_scorecard_purpose_key_rejected_for_sth(tmp_path: Path) -> None:
    keyset = {LOG.key_id: LOG.pinned_for("scorecard"), CRED.key_id: CRED.pinned_for("credential")}
    with pytest.raises(w.WitnessFork, match="not a pinned VEXLARI key"):
        run(tmp_path / "s", Net(routes(5)), keyset)


def test_bad_status_list_is_hard(tmp_path: Path) -> None:
    r = routes(5)
    r[f"{BASE}/credentials/status/1"] = (
        other_signer().jws(status_list(url=f"{BASE}/credentials/status/1")).encode()
    )
    with pytest.raises(w.WitnessFork, match="status list 1"):
        run(tmp_path / "s", Net(r))
    r[f"{BASE}/credentials/status/1"] = status_token(validUntil="2026-12-01T00:00:00Z")
    with pytest.raises(w.WitnessFork, match="status list 1"):
        run(tmp_path / "s", Net(r))
    assert not (tmp_path / "s").exists()


def test_status_list_404_is_error(tmp_path: Path) -> None:
    r = routes(5)
    del r[f"{BASE}/credentials/status/1"]
    with pytest.raises(w.WitnessError, match="status list 1") as ei:
        run(tmp_path / "s", Net(r))
    assert not isinstance(ei.value, (w.LogNotLive, w.WitnessFork))


def test_sth_not_json_or_not_object(tmp_path: Path) -> None:
    for body in (b"{", b"[]"):
        r = routes(5)
        r[f"{BASE}/log/1/sth"] = body
        with pytest.raises(w.WitnessFork):
            run(tmp_path / "s", Net(r))


def test_not_live_empty_keyset_makes_no_request(tmp_path: Path) -> None:
    net = Net(routes(5))
    res = run(tmp_path / "s", net, {})
    assert res.status == "not-live" and net.calls == []
    assert not (tmp_path / "s").exists()


def test_not_live_404(tmp_path: Path) -> None:
    res = run(tmp_path / "s", Net({}))
    assert res.status == "not-live" and "404" in res.detail


def test_other_http_failure_is_error(tmp_path: Path) -> None:
    net = Net({f"{BASE}/log/1/sth": w.WitnessError("HTTP 503")})
    with pytest.raises(w.WitnessError, match="503"):
        run(tmp_path / "s", net)


def test_only_configured_base_is_requested(tmp_path: Path) -> None:
    net = Net(routes(5))
    run(tmp_path / "s", net)
    assert net.calls and all(c.startswith(BASE + "/") for c in net.calls)


@pytest.mark.parametrize(
    "url",
    [
        "http://log.example.test",
        "ftp://log.example.test",
        "https://u:p@log.example.test",
        "https://log.example.test?x=1",
        "https://log.example.test#f",
        "https://",
    ],
)
def test_base_url_must_be_plain_https(tmp_path: Path, url: str) -> None:
    with pytest.raises(w.WitnessError, match="base URL"):
        w.witness(url, tmp_path, KEYSET, fetch=Net({}))


@pytest.mark.parametrize("path", ["../x", "a b", "a//b", "log/../x", ""])
def test_log_path_validated(tmp_path: Path, path: str) -> None:
    with pytest.raises(w.WitnessError, match="log path"):
        w.witness(BASE, tmp_path, KEYSET, fetch=Net({}), log_path=path)


def test_status_list_ids_validated(tmp_path: Path) -> None:
    with pytest.raises(w.WitnessError, match="status list ids"):
        run(tmp_path, Net({}), status_lists=[-1])
    with pytest.raises(w.WitnessError, match="status list ids"):
        run(tmp_path, Net({}), status_lists=range(100))


# --- default fetcher: https only, no redirects, size caps ------------------------------


class FakeResp:
    def __init__(self, body: bytes) -> None:
        self.body = io.BytesIO(body)

    def __enter__(self) -> FakeResp:
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def read1(self, n: int) -> bytes:
        return self.body.read(n)


class FakeOpener:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.urls: list[str] = []

    def open(self, req: Any, timeout: float) -> Any:
        self.urls.append(req.full_url)
        self.user_agent = req.get_header("User-agent")
        if isinstance(self.result, Exception):
            raise self.result
        return FakeResp(self.result)


def test_default_fetch_ok_and_oversize(monkeypatch: pytest.MonkeyPatch) -> None:
    op = FakeOpener(b"x" * 100)
    monkeypatch.setattr(_http, "_OPENER", op)
    assert w.default_fetch(BASE + "/a", 100) == b"x" * 100
    # Named client: the hosted service's edge answers urllib's default User-Agent with 403.
    assert op.user_agent == _http.USER_AGENT
    assert _http.USER_AGENT.startswith("axtrue-proving-ground/")
    with pytest.raises(w.WitnessError, match="exceeds"):
        w.default_fetch(BASE + "/a", 99)


def test_default_fetch_refuses_http() -> None:
    with pytest.raises(w.WitnessError, match="https"):
        w.default_fetch("http://log.example.test/a", 100)


def test_default_fetch_refuses_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    # The real handler raises on any redirect; the fetcher turns it into a WitnessError.
    with pytest.raises(_http.HTTPCallError, match="redirect"):
        _http._NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://evil/")
    monkeypatch.setattr(_http, "_OPENER", FakeOpener(_http.HTTPCallError("refusing HTTP 302")))
    with pytest.raises(w.WitnessError, match="302") as ei:
        w.default_fetch(BASE + "/a", 100)
    assert not isinstance(ei.value, w.LogNotLive)


def test_default_fetch_404_is_not_live(monkeypatch: pytest.MonkeyPatch) -> None:
    err = urllib.error.HTTPError(BASE, 404, "nf", {}, None)  # type: ignore[arg-type]
    monkeypatch.setattr(_http, "_OPENER", FakeOpener(err))
    with pytest.raises(w.LogNotLive):
        w.default_fetch(BASE + "/a", 100)
    err = urllib.error.HTTPError(BASE, 500, "x", {}, None)  # type: ignore[arg-type]
    monkeypatch.setattr(_http, "_OPENER", FakeOpener(err))
    with pytest.raises(w.WitnessError, match="500") as ei:
        w.default_fetch(BASE + "/a", 100)
    assert not isinstance(ei.value, w.LogNotLive)


# --- state directory --------------------------------------------------------------------


def test_load_last_rejects_bad_state(tmp_path: Path) -> None:
    assert w.load_last(tmp_path, KEYSET) is None
    (tmp_path / "latest").write_text("../../etc/passwd\n")
    with pytest.raises(w.WitnessError, match="record name"):
        w.load_last(tmp_path, KEYSET)
    (tmp_path / "latest").write_text("5-20261203T050000Z.json\n")
    with pytest.raises(w.WitnessError, match="cannot read"):
        w.load_last(tmp_path, KEYSET)
    (tmp_path / "5-20261203T050000Z.json").write_text("[]")
    with pytest.raises(w.WitnessError, match="not a"):
        w.load_last(tmp_path, KEYSET)
    rec = {"format": w.WITNESS_FORMAT, "sth": sth_doc(5, signer=other_signer())}
    (tmp_path / "5-20261203T050000Z.json").write_text(json.dumps(rec))
    with pytest.raises(w.WitnessError, match="does not verify"):
        w.load_last(tmp_path, KEYSET)


def test_failed_write_leaves_no_temp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(src: object, dst: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(w.os, "replace", boom)
    with pytest.raises(OSError, match="disk"):
        w._atomic_write(tmp_path / "f", b"x")
    assert list(tmp_path.iterdir()) == []


# --- CLI ----------------------------------------------------------------------------------


def test_cli_not_live_with_empty_keyset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import provingground.trust as trust

    # The shipped keyset was empty up to 0.4.3; an empty keyset makes no request at all.
    monkeypatch.setattr(trust, "pinned_keys", dict)
    net = Net(routes(5))
    monkeypatch.setattr(w, "default_fetch", net)
    assert main(["trust", "witness", "--state-dir", str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    assert "::notice" in out and "log not live yet" in out
    assert net.calls == [] and not (tmp_path / "s").exists()


def test_cli_not_live_with_shipped_keyset_and_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Since 0.4.4 the shipped keyset has an sth key, so the witness asks the default base URL;
    # until the hosted log is live it answers 404, which is "not live yet", never a failure.
    net = Net({})
    monkeypatch.setattr(w, "default_fetch", net)
    assert main(["trust", "witness", "--state-dir", str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    assert "::notice" in out and "log not live yet" in out
    assert net.calls and all(u.startswith(w.DEFAULT_BASE_URL + "/") for u in net.calls)
    assert not (tmp_path / "s").exists()


def test_cli_witness_fork_and_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import provingground.trust as trust

    monkeypatch.setattr(trust, "pinned_keys", lambda: KEYSET)
    net = Net(routes(13))
    monkeypatch.setattr(w, "default_fetch", net)
    argv = ["trust", "witness", "--base-url", BASE, "--state-dir", str(tmp_path / "s")]
    assert main(argv) == 0
    assert "witnessed" in capsys.readouterr().out
    monkeypatch.setattr(w, "default_fetch", Net(routes(5)))
    assert main(argv) == w.EXIT_FORK
    assert "FAILED" in capsys.readouterr().out
    monkeypatch.setattr(w, "default_fetch", Net({f"{BASE}/log/1/sth": w.WitnessError("HTTP 503")}))
    assert main([*argv, "--status-list", "1"]) == w.EXIT_ERROR
    assert "ERROR" in capsys.readouterr().out
    monkeypatch.setattr(w, "default_fetch", Net({}))
    assert main(argv) == w.EXIT_FORK  # 404 after a witness is hard
    assert "witnessed before" in capsys.readouterr().out
    assert main([*argv[:-1], str(tmp_path / "fresh")]) == 0  # 404 with no state is soft
    assert "not live" in capsys.readouterr().out


# --- status list binding, fail-open, output escaping ------------------------------------


def test_status_list_must_be_the_requested_list(tmp_path: Path) -> None:
    r = routes(5)
    r[f"{BASE}/credentials/status/1"] = status_token(url=f"{BASE}/credentials/status/2")
    with pytest.raises(w.WitnessFork, match="expected"):
        run(tmp_path / "s", Net(r))
    r[f"{BASE}/credentials/status/1"] = status_token(
        credentialSubject={
            "id": "x#list",
            "type": "BitstringStatusList",
            "statusPurpose": "revocation",
            "encodedList": status_list()["credentialSubject"]["encodedList"],
        }
    )
    with pytest.raises(w.WitnessFork, match="subject id"):
        run(tmp_path / "s", Net(r))
    assert not (tmp_path / "s").exists()


def test_status_id_base_is_the_public_origin(tmp_path: Path) -> None:
    public = "https://public.example.test"
    r = routes(5)
    r[f"{BASE}/credentials/status/1"] = status_token(url=f"{public}/credentials/status/1")
    with pytest.raises(w.WitnessFork, match="expected"):
        run(tmp_path / "s", Net(r))
    assert run(tmp_path / "s", Net(r), status_id_base=public).status == "witnessed"
    with pytest.raises(w.WitnessError, match="base URL"):
        run(tmp_path / "t", Net(r), status_id_base="http://public.example.test")


def test_not_live_is_hard_once_witnessed(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(5)))
    before = snapshot(state)
    with pytest.raises(w.WitnessFork, match="witnessed before"):
        run(state, Net({}))
    with pytest.raises(w.WitnessFork, match="witnessed before"):
        run(state, Net(routes(5)), {})
    assert snapshot(state) == before


def test_cli_not_live_after_witness_is_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import provingground.trust as trust

    monkeypatch.setattr(trust, "pinned_keys", lambda: KEYSET)
    monkeypatch.setattr(w, "default_fetch", Net(routes(5)))
    argv = ["trust", "witness", "--base-url", BASE, "--state-dir", str(tmp_path / "s")]
    assert main(argv) == 0
    monkeypatch.setattr(w, "default_fetch", Net({}))
    assert main(argv) == w.EXIT_FORK
    monkeypatch.setattr(trust, "pinned_keys", lambda: {})
    assert main(argv) == w.EXIT_FORK
    capsys.readouterr()


def test_clean_escapes_workflow_commands() -> None:
    evil = "x\r\n::error::pwned 100%\x1b[31m\u00e9"
    out = w.clean(evil)
    assert "\n" not in out and "\r" not in out and "\x1b" not in out
    assert out.isascii() and "%25" in out and "\\n" in out
    assert len(w.clean("a" * 5000)) == 2000


def test_cli_output_never_carries_server_newlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import provingground.trust as trust

    monkeypatch.setattr(trust, "pinned_keys", lambda: KEYSET)
    monkeypatch.setattr(w, "default_fetch", Net(routes(5, signer=other_signer())))
    doc = sth_doc(5)
    bad = {**doc, "log": "evil\n::error::injected"}
    monkeypatch.setattr(
        w,
        "default_fetch",
        Net({f"{BASE}/log/1/sth": json.dumps(bad).encode()}),
    )
    argv = ["trust", "witness", "--base-url", BASE, "--state-dir", str(tmp_path / "s")]
    assert main(argv) == w.EXIT_FORK
    lines = capsys.readouterr().out.splitlines()
    assert not any(line.startswith("::error::injected") for line in lines)
    assert all(not line.startswith("::") or line.startswith("::error title=") for line in lines)


# --- timestamps, staleness, stalls, forged pointers, require-state ----------------------


def test_fork_timestamp_backwards_at_equal_size(tmp_path: Path) -> None:
    fork_check(tmp_path, routes(13, ts="2026-12-03T01:00:00Z"), "timestamp went backwards")


def test_fork_timestamp_backwards_on_growth(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(13)))
    r = routes(17, proof_from=13, ts="2026-12-03T01:00:00Z")
    with pytest.raises(w.WitnessFork, match="timestamp went backwards"):
        run(state, Net(r))


def test_equal_timestamp_is_allowed(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(13)))
    assert run(state, Net(routes(13))).status == "unchanged"


def test_max_sth_age(tmp_path: Path) -> None:
    with pytest.raises(w.WitnessFork, match="stale"):
        run(tmp_path / "a", Net(routes(5)), max_sth_age=timedelta(hours=1))
    assert not (tmp_path / "a").exists()
    assert (
        run(tmp_path / "b", Net(routes(5)), max_sth_age=timedelta(hours=48)).status == "witnessed"
    )


def test_stall_warning(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    first = run(state, Net(routes(5)), stall_warn=timedelta(days=2))
    assert first.warnings == ()
    later = routes(5, ts="2026-12-06T00:00:00Z")
    res = run(state, Net(later), stall_warn=timedelta(days=2))
    assert res.status == "witnessed" and "tree size 5" in res.warnings[0]
    assert run(state, Net(later), stall_warn=timedelta(days=2)).warnings  # also when unchanged
    assert run(state, Net(later), stall_warn=timedelta(days=5)).warnings == ()
    assert run(state, Net(later)).warnings == ()
    res = run(
        state,
        Net(routes(13, proof_from=5, ts="2026-12-07T00:00:00Z")),
        stall_warn=timedelta(days=2),
    )
    assert res.warnings == ()


def test_forged_latest_pointer(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(5)))
    run(state, Net(routes(13, proof_from=5)))
    old = "5-20261203T050000Z.json"
    # rolled back to an older, genuine record
    (state / "latest").write_text(old + "\n")
    with pytest.raises(w.WitnessFork, match="rolled-back"):
        run(state, Net(routes(13, proof_from=5)))
    # pointer names a file whose content is another STH
    (state / "9-20261203T090000Z.json").write_bytes((state / old).read_bytes())
    (state / "latest").write_text("9-20261203T090000Z.json\n")
    with pytest.raises(w.WitnessFork, match="holds"):
        run(state, Net(routes(13, proof_from=5)))
    (state / "9-20261203T090000Z.json").unlink()
    (state / "latest").write_text("13-20261203T130000Z.json\n")
    # records out of order in time
    (state / "3-20261230T000000Z.json").write_text("{}")
    with pytest.raises(w.WitnessFork, match="monotonic"):
        run(state, Net(routes(13)))
    (state / "3-20261230T000000Z.json").unlink()
    assert run(state, Net(routes(13))).status == "unchanged"


def test_require_state(tmp_path: Path) -> None:
    for net in (Net(routes(5)), Net({})):
        with pytest.raises(w.WitnessFork, match="bootstrapped"):
            run(tmp_path / "s", net, require_state=True)
    with pytest.raises(w.WitnessFork, match="bootstrapped"):
        run(tmp_path / "s", Net({}), {}, require_state=True)
    run(tmp_path / "s", Net(routes(5)))
    assert run(tmp_path / "s", Net(routes(5)), require_state=True).status == "unchanged"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(w.WitnessFork, match="bootstrapped"):
        run(empty, Net(routes(5)), require_state=True)


def test_cli_flags_warning_and_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import provingground.trust as trust

    monkeypatch.setattr(trust, "pinned_keys", lambda: KEYSET)
    state = str(tmp_path / "s")
    argv = ["trust", "witness", "--base-url", BASE, "--state-dir", state]
    monkeypatch.setattr(w, "default_fetch", Net(routes(5)))
    assert main([*argv, "--require-state"]) == w.EXIT_FORK
    assert main(argv) == 0
    monkeypatch.setattr(w, "default_fetch", Net(routes(5, ts="2026-12-30T00:00:00Z")))
    assert main([*argv, "--stall-warn-days", "1", "--status-list", "1"]) == 0
    assert "::warning title=STH witness::" in capsys.readouterr().out
    monkeypatch.setattr(w, "default_fetch", Net(routes(5)))
    fresh = ["trust", "witness", "--base-url", BASE, "--state-dir", str(tmp_path / "fresh")]
    assert main([*fresh, "--max-sth-age-hours", "1"]) == w.EXIT_FORK

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("bad\n::error::injected 100%")

    monkeypatch.setattr(w, "witness", boom)
    assert main(argv) == w.EXIT_ERROR
    out = capsys.readouterr().out
    assert "injected 100%25" in out and not any(
        line.startswith("::error::injected") for line in out.splitlines()
    )


def test_load_last_refuses_symlinks(tmp_path: Path) -> None:
    state = tmp_path / "sth"
    run(state, Net(routes(5)))
    rec = state / "5-20261203T050000Z.json"
    keep = tmp_path / "rec.json"
    keep.write_bytes(rec.read_bytes())
    rec.unlink()
    rec.symlink_to(keep)
    with pytest.raises(w.WitnessFork, match="symlink"):
        run(state, Net(routes(5)))
    rec.unlink()
    rec.write_bytes(keep.read_bytes())
    ptr = state / "latest"
    target = tmp_path / "ptr"
    target.write_text(ptr.read_text())
    ptr.unlink()
    ptr.symlink_to(target)
    with pytest.raises(w.WitnessFork, match="symlink"):
        run(state, Net(routes(5)))
