import base64
import json
from pathlib import Path
from typing import Any

import pytest

from provingground import plugins
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.plugins import PluginError, Registry, load_registry
from provingground.report import render_html
from provingground.runner import Runner
from provingground.suite import load_suite
from provingground.verify import SignatureError, signing_input, verify_scorecard

from .conftest import EXAMPLES


class FakeEP:
    def __init__(self, name: str, fn: Any) -> None:
        self.name, self.fn = name, fn

    def load(self) -> Any:
        return self.fn


def test_entry_point_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    def good(reg: Registry) -> None:
        reg.add_suite("plug-suite", b"x")

    def bad(reg: Registry) -> None:
        raise RuntimeError("kaput")

    def dup(reg: Registry) -> None:
        reg.add_env("gridworld", object)  # type: ignore[arg-type]

    monkeypatch.setattr(
        plugins.importlib.metadata,
        "entry_points",
        lambda group: (
            [FakeEP("b", bad), FakeEP("a", good), FakeEP("c", dup)]
            if group == "provingground.plugins"
            else []
        ),
    )
    reg = load_registry()
    assert reg.suites == {"plug-suite": b"x"}
    assert reg.origins["suite:plug-suite"] == "plugin:a"
    assert reg.errors[0] == "b: RuntimeError: kaput"
    assert "already registered" in reg.errors[1]
    assert ("suite", "plug-suite", "plugin:a") in reg.listing()
    with pytest.raises(PluginError, match="unknown environment"):
        reg.make_env("nope", {})


@pytest.fixture(scope="module")
def scorecard() -> dict[str, Any]:
    loaded = load_suite("gridworld-demo")
    agent = GymnasiumPolicyAgent(
        str(EXAMPLES / "random_agent.py"), name="<script>alert(1)</script>"
    )
    return Runner(loaded.suite, agent, suite_hash=loaded.sha256).run()


def test_html_report_is_escaped_and_self_contained(scorecard: dict[str, Any]) -> None:
    html = render_html(scorecard)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert 'lang="en"' in html and "<caption>" in html and 'scope="col"' in html
    assert "http://" not in html.replace("http-equiv", "")
    assert "https://" not in html and "src=" not in html
    assert "FAIL" in html


def _es256_signed(sc: dict[str, Any]) -> tuple[dict[str, Any], bytes, Any]:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    key = ec.generate_private_key(ec.SECP256R1())
    doc = {k: v for k, v in sc.items() if k != "signature"}
    r, s = decode_dss_signature(key.sign(signing_input(doc), ec.ECDSA(hashes.SHA256())))
    raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    doc["signature"] = {
        "alg": "ES256",
        "key_id": "test-key",
        "value": base64.urlsafe_b64encode(raw).rstrip(b"=").decode(),
        "verify_url": "https://example.invalid/verify",
    }
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return doc, pem, key


def test_verify_es256(scorecard: dict[str, Any]) -> None:
    pytest.importorskip("cryptography")
    doc, pem, _ = _es256_signed(scorecard)
    assert verify_scorecard(doc, pem) == "test-key"
    # Key order / whitespace changes don't matter (canonical JSON).
    reordered = json.loads(json.dumps(dict(reversed(list(doc.items()))), indent=3))
    assert verify_scorecard(reordered, pem) == "test-key"
    tampered = json.loads(json.dumps(doc))
    tampered["summary"]["verdict"] = "pass" if doc["summary"]["verdict"] != "pass" else "fail"
    with pytest.raises(SignatureError, match="does not match"):
        verify_scorecard(tampered, pem)
    short = json.loads(json.dumps(doc))
    short["signature"]["value"] = "AAAA"
    with pytest.raises(SignatureError, match="64 bytes"):
        verify_scorecard(short, pem)
    with pytest.raises(SignatureError, match="no signature"):
        verify_scorecard(scorecard, pem)


@pytest.mark.parametrize("alg", ["RS256", "PS256"])
def test_verify_rsa(scorecard: dict[str, Any], alg: str) -> None:
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pad = (
        padding.PKCS1v15()
        if alg == "RS256"
        else padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32)
    )
    sig = key.sign(signing_input(scorecard), pad, hashes.SHA256())
    doc = {
        **scorecard,
        "signature": {
            "alg": alg,
            "key_id": "k",
            "value": base64.urlsafe_b64encode(sig).decode().rstrip("="),
            "verify_url": "https://example.invalid/v",
        },
    }
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    assert verify_scorecard(doc, pem) == "k"
    _, ec_pem, _ = _es256_signed(scorecard)
    with pytest.raises(SignatureError, match="RSA"):
        verify_scorecard(doc, ec_pem)
    with pytest.raises(SignatureError, match="P-256"):
        verify_scorecard({**doc, "signature": {**doc["signature"], "alg": "ES256"}}, pem)
    with pytest.raises(SignatureError, match="unsupported"):
        verify_scorecard({**doc, "signature": {**doc["signature"], "alg": "HS256"}}, pem)
    with pytest.raises(SignatureError, match="base64url"):
        verify_scorecard({**doc, "signature": {**doc["signature"], "value": "a"}}, pem)


def test_cli_verify(
    scorecard: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("cryptography")
    from provingground.cli import main

    doc, pem, _ = _es256_signed(scorecard)
    (tmp_path / "sc.json").write_text(json.dumps(doc))
    (tmp_path / "k.pem").write_bytes(pem)
    assert main(["verify", str(tmp_path / "sc.json"), "--public-key", str(tmp_path / "k.pem")]) == 0
    assert "signature valid" in capsys.readouterr().out
    (tmp_path / "u.json").write_text(json.dumps(scorecard))
    assert main(["verify", str(tmp_path / "u.json"), "--public-key", str(tmp_path / "k.pem")]) == 1
