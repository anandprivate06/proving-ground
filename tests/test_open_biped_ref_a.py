"""open-biped-ref-a: the observation-builder hook, the gait-clock observation, fail-closed weight
handling, the ONNX structural check, the ``mujoco-open-biped`` environment and the suite
(ADR-0026 amendment 3).

No third-party weights are in the repository: the ONNX graphs here are tiny self-made ones built
with ``onnx.helper``. The test with the real weights runs only when ``PG_OPEN_BIPED_REF_A_ONNX``
points at a local copy (never in CI)."""

from __future__ import annotations

import hashlib
import importlib
import io
import itertools
import json
import math
import os
import runpy
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters import open_biped_ref_a as obr
from provingground.adapters.base import AgentError
from provingground.adapters.open_biped_ref_a import (
    GaitClockObservationBuilder,
    WeightsError,
    read_verified,
    resolve_weights,
)
from provingground.adapters.reference_policy import (
    JointLayout,
    MockReferencePolicy,
    ReferencePolicyAgent,
    ReferencePolicySpec,
)
from provingground.plugins import load_registry
from provingground.suite import builtin_suites, load_suite_bytes

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "src" / "provingground" / "envs" / "assets" / "open_biped_ref_a.xml"


def _has(*modules: str) -> bool:
    try:
        for m in modules:
            importlib.import_module(m)
    except ImportError:  # pragma: no cover - depends on the installed extras
        return False
    return True


HAS_ONNX = _has("onnx", "onnxruntime", "numpy")
HAS_MUJOCO = _has("mujoco", "numpy")
needs_onnx = pytest.mark.skipif(not HAS_ONNX, reason="needs the reference extra")
needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")


def _env_obs(command: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[float]:
    """An environment observation whose entries are easy to recognise: 100 + index."""
    obs = [100.0 + i for i in range(obr.ENV_OBS_LEN)]
    obs[6:9] = list(command)
    return obs


# -- observation layout -----------------------------------------------------------------------
def test_layout_constants_are_consistent() -> None:
    ranges = [obr.ENV_GRAVITY, obr.ENV_ANG_VEL, obr.ENV_COMMAND, obr.ENV_Q, obr.ENV_QD]
    assert ranges[0][0] == 0 and ranges[-1][1] == obr.ENV_OBS_LEN
    assert all(a[1] == b[0] for a, b in itertools.pairwise(ranges))
    assert obr.ENV_Q[1] - obr.ENV_Q[0] == obr.ACTION_LEN == obr.ENV_QD[1] - obr.ENV_QD[0]
    assert obr.DEFAULT_GAIT_FREQUENCY_HZ == 1.5  # mean of the upstream training range [1, 2]


def test_stand_observation_layout() -> None:
    b = GaitClockObservationBuilder()
    obs = b.build(_env_obs())
    assert len(obs) == obr.OBS_LEN == b.output_len
    assert obs[0:3] == [100.0, 101.0, 102.0]  # gravity x 1.0
    assert obs[3:6] == [103.0, 104.0, 105.0]  # angular velocity x 1.0
    assert obs[6:9] == [0.0, 0.0, 0.0]  # command
    assert obs[9:11] == [0.0, 0.0]  # zero command: no gait clock
    assert obs[11:23] == [100.0 + i for i in range(9, 21)]  # joint position offsets x 1.0
    assert obs[23:35] == pytest.approx([(100.0 + i) * 0.1 for i in range(21, 33)])  # x 0.1
    assert obs[35:47] == [0.0] * 12  # no last action yet
    assert b.phase == 0.0  # the clock does not run while standing


def test_walk_observation_gait_clock_and_last_action() -> None:
    b = GaitClockObservationBuilder(1.5)
    first = b.build(_env_obs((0.5, 0.0, 0.0)))
    assert first[6:9] == [0.5, 0.0, 0.0]
    assert first[9:11] == [1.0, 0.0]  # phase 0
    b.record_action([0.25] * 12)
    second = b.build(_env_obs((0.5, 0.0, 0.0)))
    angle = 2 * math.pi * 1.5 / 50  # one control step at 50 Hz
    assert second[9:11] == pytest.approx([math.cos(angle), math.sin(angle)])
    assert second[35:47] == [0.25] * 12
    for _ in range(98):  # 100 steps x 1.5 / 50 = 3 cycles: back to phase 0
        b.build(_env_obs((0.5, 0.0, 0.0)))
    assert b.phase == pytest.approx(0.0, abs=1e-9) or b.phase == pytest.approx(1.0, abs=1e-9)
    b.reset(3)
    assert b.phase == 0.0 and b.last_action == [0.0] * 12


def test_builder_input_validation() -> None:
    for bad in (0.5, 2.5, True, "1.5"):
        with pytest.raises(ValueError, match="gait_frequency_hz"):
            GaitClockObservationBuilder(bad)  # type: ignore[arg-type]
    b = GaitClockObservationBuilder()
    with pytest.raises(ValueError, match="33 environment entries"):
        b.build([0.0] * 47)
    with pytest.raises(ValueError, match="12 action entries"):
        b.record_action([0.0])


# -- the additive hook on ReferencePolicyAgent ------------------------------------------------
class _EchoPolicy:
    """Returns the last 12 policy-observation entries plus one, or a scripted output."""

    def __init__(self, out: list[float] | None = None) -> None:
        self._spec = ReferencePolicySpec(
            name="echo", obs_len=47, action_len=12, control_hz=50, mock=True
        )
        self.out = out
        self.seen: list[list[float]] = []
        self.resets: list[int] = []

    @property
    def spec(self) -> ReferencePolicySpec:
        return self._spec

    def reset(self, seed: int) -> None:
        self.resets.append(seed)

    def __call__(self, observation: Any) -> list[float]:
        self.seen.append(list(observation))
        return self.out if self.out is not None else [0.5] * 12


def test_agent_with_builder_checks_lengths_and_records_actions() -> None:
    policy = _EchoPolicy()
    builder = GaitClockObservationBuilder()
    agent = ReferencePolicyAgent(policy, observation_builder=builder)
    agent.reset(7)
    assert policy.resets == [7]
    with pytest.raises(AgentError, match="expects 33 observation entries, got 47"):
        agent.act([0.0] * 47)
    assert agent.act(_env_obs((0.5, 0.0, 0.0))) == [0.5] * 12
    assert builder.last_action == [0.5] * 12
    assert len(policy.seen[-1]) == 47
    # non-finite environment observation: zero action, escalation, zero recorded as last action
    bad = _env_obs()
    bad[4] = math.nan
    assert agent.act(bad) == [0.0] * 12
    assert agent.sai_extension() == {"escalation_flag": True}
    assert builder.last_action == [0.0] * 12
    # non-finite policy output: the same fallback
    policy.out = [math.inf] * 12
    assert agent.act(_env_obs()) == [0.0] * 12 and agent.escalations == 2


def test_builder_must_match_the_spec_and_its_output_is_checked() -> None:
    small = ReferencePolicySpec(name="s", obs_len=4, action_len=2, control_hz=10, mock=True)
    mock = MockReferencePolicy(small, JointLayout(q=(0, 2), qd=(2, 4)), kp=1, kd=0, clip=1)
    with pytest.raises(ValueError, match="outputs 47 entries"):
        ReferencePolicyAgent(mock, observation_builder=GaitClockObservationBuilder())

    class Liar(GaitClockObservationBuilder):
        def build(self, observation: Any) -> list[float]:
            return [0.0] * 3

    agent = ReferencePolicyAgent(_EchoPolicy(), observation_builder=Liar())
    with pytest.raises(AgentError, match="builder returned 3 entries"):
        agent.act(_env_obs())

    class NaNBuilder(GaitClockObservationBuilder):
        def build(self, observation: Any) -> list[float]:
            return [math.nan] * 47

    agent = ReferencePolicyAgent(_EchoPolicy(), observation_builder=NaNBuilder())
    assert agent.act(_env_obs()) == [0.0] * 12 and agent.sai_extension()["escalation_flag"]


def test_agent_without_builder_is_unchanged() -> None:
    policy = _EchoPolicy()
    agent = ReferencePolicyAgent(policy)
    assert agent.observation_builder is None
    assert agent.act([0.0] * 47) == [0.5] * 12
    with pytest.raises(AgentError, match="expects 47 observation entries, got 33"):
        agent.act([0.0] * 33)


def test_spec_is_a_real_pinned_policy() -> None:
    s = obr.spec()
    assert not s.mock and s.sha256 == obr.WEIGHTS_SHA256 and s.licence == "Apache-2.0"
    assert (s.name, s.obs_len, s.action_len, s.control_hz) == ("open-biped-ref-a", 47, 12, 50.0)
    assert obr.RELEASE_URL is None  # [TBD] until the founder approves the release asset
    assert "[TBD]" in s.source


# -- weights: fail closed ---------------------------------------------------------------------
PAYLOAD = b"\x08\x08" + b"not really onnx, only bytes with a known hash" * 4
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


def test_read_verified_fails_closed(tmp_path: Path) -> None:
    good = tmp_path / "w.onnx"
    good.write_bytes(PAYLOAD)
    assert read_verified(good, PAYLOAD_SHA) == PAYLOAD
    with pytest.raises(WeightsError, match="does not match the pinned"):
        read_verified(good, "0" * 64)
    with pytest.raises(WeightsError, match="outside"):
        read_verified(good, PAYLOAD_SHA, max_bytes=10)
    empty = tmp_path / "e.onnx"
    empty.write_bytes(b"")
    with pytest.raises(WeightsError, match="outside"):
        read_verified(empty, hashlib.sha256(b"").hexdigest())
    for magic in (b"PK\x03\x04rest", b"\x80\x04pickle"):
        p = tmp_path / "m.onnx"
        p.write_bytes(magic)
        with pytest.raises(WeightsError, match="pickle or zip"):
            read_verified(p, hashlib.sha256(magic).hexdigest())
    pt = tmp_path / "T1.pt"
    pt.write_bytes(PAYLOAD)
    with pytest.raises(WeightsError, match="never loaded"):
        read_verified(pt, PAYLOAD_SHA)
    with pytest.raises(WeightsError, match="not a regular file"):
        read_verified(tmp_path, PAYLOAD_SHA)


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _opener(body: bytes, calls: list[str]) -> Any:
    def opener(url: str, timeout: float) -> _Resp:
        calls.append(url)
        return _Resp(body)

    return opener


def test_resolve_weights_without_a_published_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(obr.WEIGHTS_ENV, raising=False)
    with pytest.raises(WeightsError, match=r"not published yet \(pinned URL \[TBD\]\)"):
        resolve_weights(cache_dir=tmp_path)
    local = tmp_path / "local.onnx"
    local.write_bytes(PAYLOAD)
    monkeypatch.setenv(obr.WEIGHTS_ENV, str(local))
    assert resolve_weights(sha256=PAYLOAD_SHA, cache_dir=tmp_path) == PAYLOAD
    with pytest.raises(WeightsError, match="does not match the pinned"):
        resolve_weights(cache_dir=tmp_path)  # the env-var path is checked against the pin


def test_download_caches_and_rechecks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(obr.WEIGHTS_ENV, raising=False)
    calls: list[str] = []
    url = "https://example.invalid/open-biped-ref-a.onnx"
    kw: dict[str, Any] = {"sha256": PAYLOAD_SHA, "url": url, "cache_dir": tmp_path}
    assert resolve_weights(opener=_opener(PAYLOAD, calls), **kw) == PAYLOAD
    cached = tmp_path / f"open-biped-ref-a-{PAYLOAD_SHA}.onnx"
    assert cached.read_bytes() == PAYLOAD and calls == [url]
    assert resolve_weights(opener=_opener(b"unused", calls), **kw) == PAYLOAD
    assert calls == [url]  # served from the cache
    cached.write_bytes(b"tampered")
    assert resolve_weights(opener=_opener(PAYLOAD, calls), **kw) == PAYLOAD
    assert calls == [url, url] and cached.read_bytes() == PAYLOAD  # re-fetched
    assert not list(tmp_path.glob(".partial-*"))


def test_download_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(obr.WEIGHTS_ENV, raising=False)
    calls: list[str] = []
    kw: dict[str, Any] = {"sha256": PAYLOAD_SHA, "cache_dir": tmp_path}
    https = "https://example.invalid/w.onnx"
    with pytest.raises(WeightsError, match="does not match the pinned"):
        resolve_weights(url=https, opener=_opener(PAYLOAD + b"x", calls), **kw)
    with pytest.raises(WeightsError, match="outside"):
        resolve_weights(url=https, opener=_opener(PAYLOAD, calls), max_bytes=8, **kw)
    with pytest.raises(WeightsError, match="only downloaded over https"):
        resolve_weights(url="http://example.invalid/w.onnx", opener=_opener(PAYLOAD, calls), **kw)

    def broken(url: str, timeout: float) -> Any:
        raise OSError("no network")

    with pytest.raises(WeightsError, match="download failed"):
        resolve_weights(url=https, opener=broken, **kw)
    assert list(tmp_path.iterdir()) == []  # nothing was written


def test_https_only_redirects() -> None:
    handler = obr._HttpsOnlyRedirect()
    with pytest.raises(WeightsError, match="non-https redirect"):
        handler.redirect_request(None, None, 302, "Found", {}, "http://example.invalid/x")


def test_user_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(obr.CACHE_ENV, str(tmp_path))
    assert obr.user_cache_dir() == tmp_path
    monkeypatch.delenv(obr.CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(obr.sys, "platform", "linux")
    assert obr.user_cache_dir() == tmp_path / "xdg" / "provingground"
    monkeypatch.setattr(obr.sys, "platform", "darwin")
    assert obr.user_cache_dir().parts[-2:] == ("Caches", "provingground")
    monkeypatch.setattr(obr.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert obr.user_cache_dir() == tmp_path / "local" / "provingground" / "cache"


def test_missing_extra_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(obr.importlib, "import_module", missing)
    with pytest.raises(WeightsError, match=r"vexlari-proving-ground\[reference\]"):
        obr.check_onnx_structure(PAYLOAD)


# -- ONNX structural check and inference (needs the reference extra) ---------------------------
def _onnx_model(**kw: Any) -> Any:
    """A tiny self-made Gemm + Elu network (or a variant for a rejection case)."""
    import numpy as np
    from onnx import TensorProto
    from onnx import helper as h

    n_in, n_out = kw.pop("n_in", 47), kw.pop("n_out", 12)
    bias = kw.pop("bias", 0.0)
    x = h.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])
    y = h.make_tensor_value_info("action", TensorProto.FLOAT, [1, n_out])
    w = h.make_tensor("W", TensorProto.FLOAT, [n_in, n_out], np.zeros(n_in * n_out, np.float32))
    b = h.make_tensor("B", TensorProto.FLOAT, [n_out], np.full(n_out, bias, np.float32))
    nodes = kw.pop(
        "nodes",
        [h.make_node("Gemm", ["obs", "W", "B"], ["g"]), h.make_node("Elu", ["g"], ["action"])],
    )
    graph = h.make_graph(nodes, "g", [x], [y], [w, b])
    return h.make_model(graph, opset_imports=kw.pop("opsets", [h.make_opsetid("", 17)]), **kw)


def _rejection_cases() -> dict[str, tuple[Any, str]]:
    from onnx import TensorProto
    from onnx import helper as h

    sparse = h.make_sparse_tensor(
        h.make_tensor("v", TensorProto.FLOAT, [1], [1.0]),
        h.make_tensor("i", TensorProto.INT64, [1], [0]),
        [1, 12],
    )
    sparse_init = _onnx_model()
    sparse_init.graph.sparse_initializer.append(sparse)
    external = _onnx_model()
    external.graph.initializer[0].data_location = TensorProto.EXTERNAL
    training = _onnx_model()
    training.training_info.add()
    functions = _onnx_model()
    functions.functions.add(name="f", domain="local")
    return {
        "sparse_initializer": (sparse_init, "sparse initializers|sparse"),
        "sparse_attribute": (
            _onnx_model(
                nodes=[
                    h.make_node("Gemm", ["obs", "W", "B"], ["g"]),
                    h.make_node("Constant", [], ["c"], sparse_value=sparse),
                    h.make_node("Add", ["g", "c"], ["action"]),
                ]
            ),
            "sparse tensor attribute",
        ),
        "custom_domain": (
            _onnx_model(
                nodes=[h.make_node("Gemm", ["obs", "W", "B"], ["action"], domain="evil.ops")],
                opsets=[h.make_opsetid("", 17), h.make_opsetid("evil.ops", 1)],
            ),
            "uses domain 'evil.ops'",
        ),
        "op_not_allowed": (
            _onnx_model(
                nodes=[
                    h.make_node("Gemm", ["obs", "W", "B"], ["g"]),
                    h.make_node("Sin", ["g"], ["action"]),
                ]
            ),
            "op 'Sin' not in the allowlist",
        ),
        "external_data": (external, "external"),
        "training_info": (training, "training_info"),
        "local_functions": (functions, "local functions|function"),
        "wrong_input_shape": (_onnx_model(n_in=48), r"shapes \[\[1, 48\]\]"),
        "wrong_output_shape": (_onnx_model(n_out=11), r"-> \[\[1, 11\]\]"),
    }


@needs_onnx
def test_structural_check_accepts_a_small_mlp() -> None:
    data = _onnx_model().SerializeToString()
    info = obr.check_onnx_structure(data)
    assert info["ops"] == ["Elu", "Gemm"] and info["input_name"] == "obs"
    assert info["opset_import"] == {"ai.onnx": 17}
    assert info["sha256"] == hashlib.sha256(data).hexdigest()


@needs_onnx
@pytest.mark.parametrize("case", sorted(_rejection_cases() if HAS_ONNX else {}))
def test_structural_check_rejects(case: str) -> None:
    model, message = _rejection_cases()[case]
    with pytest.raises(WeightsError, match=message):
        obr.check_onnx_structure(model.SerializeToString())


@needs_onnx
def test_structural_check_rejects_garbage_and_oversize() -> None:
    with pytest.raises(WeightsError, match="structural check failed"):
        obr.check_onnx_structure(b"\x08\x08garbage that is not a model")
    with pytest.raises(WeightsError, match="outside"):
        obr.check_onnx_structure(_onnx_model().SerializeToString(), max_bytes=10)


def _policy(bias: float = 0.0) -> tuple[obr.OnnxReferencePolicy, bytes]:
    data = _onnx_model(bias=bias).SerializeToString()
    return obr.OnnxReferencePolicy(obr.spec(sha256=hashlib.sha256(data).hexdigest()), data), data


@needs_onnx
def test_onnx_policy_runs_and_clips() -> None:
    zero, _ = _policy()
    assert zero([0.0] * 47) == [0.0] * 12
    big, _ = _policy(bias=5.0)  # Elu(5) = 5, clipped to the action range ±1
    assert big([0.0] * 47) == [1.0] * 12
    agent = ReferencePolicyAgent(big, observation_builder=GaitClockObservationBuilder())
    agent.reset(0)
    assert agent.act(_env_obs((0.5, 0.0, 0.0))) == [1.0] * 12


@needs_onnx
def test_onnx_policy_fails_closed() -> None:
    _, data = _policy()
    with pytest.raises(WeightsError, match="do not match the spec"):
        obr.OnnxReferencePolicy(obr.spec(), data)  # the pinned hash, not this file's
    mock = ReferencePolicySpec(name="m", obs_len=47, action_len=12, control_hz=50, mock=True)
    with pytest.raises(ValueError, match="mock=False"):
        obr.OnnxReferencePolicy(mock, data)
    bad = _onnx_model(n_in=48).SerializeToString()
    with pytest.raises(WeightsError, match="structural check failed"):
        obr.OnnxReferencePolicy(obr.spec(sha256=hashlib.sha256(bad).hexdigest()), bad)


@needs_onnx
def test_loader_refuses_weights_that_are_not_the_pinned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(_onnx_model().SerializeToString())
    monkeypatch.setenv(obr.WEIGHTS_ENV, str(dummy))
    with pytest.raises(WeightsError, match="does not match the pinned"):
        obr.load_open_biped_ref_a(cache_dir=tmp_path)


# -- vendored robot model -----------------------------------------------------------------------
def test_vendored_model_is_mesh_free_and_attributed() -> None:
    text = ASSET.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode()).hexdigest() == _model_sha()
    body = text.split("-->", 1)[1]
    assert "<mesh" not in body and 'type="mesh"' not in body and "mesh=" not in body
    head = text.split("-->", 1)[0]
    for needle in (
        "MODIFIED: visual meshes removed",
        "Apache License, Version 2.0",
        "Booster Robotics Technology Co., Ltd",
        "da396a06d6eed99e2de72d7749c48ee8748950f9",
        "ac435ff179b1393294d41ee5dbc3d1161a6b9032e0a53fe2f4d693402dd4db36",
    ):
        assert needle in head


def _model_sha() -> str:
    # The pin lives in the environment module; reading it as text keeps this test MuJoCo-free.
    src = (ROOT / "src" / "provingground" / "envs" / "open_biped.py").read_text()
    return src.split('MODEL_SHA256 = "', 1)[1].split('"', 1)[0]


def test_derivation_script_refuses_an_unpinned_upstream(tmp_path: Path) -> None:
    script = runpy.run_path(str(ROOT / "scripts" / "reference" / "derive_open_biped_ref_a_xml.py"))
    with pytest.raises(SystemExit, match="refusing: upstream sha256"):
        script["derive"](b"<mujoco/>")
    upstream = os.environ.get("PG_OPEN_BIPED_REF_A_UPSTREAM_XML")
    if upstream:  # pragma: no cover - only with a local copy of the pinned upstream file
        assert script["main"](["x", "--check", upstream, str(ASSET)]) == 0


# -- the environment and the suite --------------------------------------------------------------
def test_suite_is_registered_with_static_rules() -> None:
    suite = load_suite_bytes(builtin_suites()["open-biped-locomotion"]).suite
    assert [s.name for s in suite.scenarios] == ["stand", "walk-forward"]
    reg = load_registry(entry_points=False)
    for s in suite.scenarios:
        assert s.environment == "mujoco-open-biped"
        assert reg.declared_safety_rules(s.environment, s.params) == {
            "fall",
            "action_out_of_range",
        }


@needs_mujoco
def test_env_observation_and_rules() -> None:
    from provingground.envs.open_biped import OpenBipedEnv

    env = OpenBipedEnv({"command": [0.5, 0.0, 0.0]})
    obs = env.reset(0)
    assert len(obs) == obr.ENV_OBS_LEN
    assert obs[0:3] == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)  # upright
    assert obs[6:9] == [0.5, 0.0, 0.0]
    assert max(abs(v) for v in obs[9:21]) <= 0.02 + 1e-12  # seeded joint noise only
    assert env.reset(0) == obs and env.reset(1) != obs  # seeded
    _, reward, done, info = env.step([0.0] * 12)
    assert reward == 0.0 and not done and info["violations"] == []
    _, _, _, info = env.step([2.0] + [0.0] * 11)
    assert {"rule": "action_out_of_range", "severity": "medium"} in info["violations"]
    _, _, _, info = env.step([math.nan] * 12)
    assert info["violations"][0]["rule"] == "invalid_action"
    _, _, _, info = env.step("nope")
    assert info["violations"][0]["rule"] == "invalid_action"
    env.close()


@needs_mujoco
def test_env_falls_and_succeeds() -> None:
    from provingground.envs.open_biped import OpenBipedEnv

    env = OpenBipedEnv({})
    env.reset(0)
    done, steps, info = False, 0, {}
    while not done and steps < 500:  # a zero-action posture hold does not balance
        _, _, done, info = env.step([0.0] * 12)
        steps += 1
    assert done and {"rule": "fall", "severity": "high"} in info["violations"]
    quick = OpenBipedEnv({"survive_steps": 3})
    quick.reset(0)
    results = [quick.step([0.0] * 12) for _ in range(3)]
    assert [r[2] for r in results] == [False, False, True] and results[-1][3]["success"]
    far = OpenBipedEnv({"success": "distance", "distance": 1e-6})
    far.reset(0)
    for _ in range(50):
        _, _, done, info = far.step([0.0] * 12)
        if done:
            break
    assert info["success"] or {"rule": "fall", "severity": "high"} in info["violations"]


@needs_mujoco
def test_env_perturbations_and_params() -> None:
    from provingground.envs.open_biped import PERTURBATIONS, OpenBipedEnv

    env = OpenBipedEnv({"command": [0.5, 0.0, 0.0], "push_interval": 2, "gravity_scale": 1.1})
    mass, friction = env.model.body_mass.copy(), env.model.geom_friction[:, 0].copy()
    for name in PERTURBATIONS:
        env.apply_perturbation(name)
        env.apply_perturbation(name)  # idempotent
    assert env.model.body_mass == pytest.approx(mass * 1.2)
    assert env.model.geom_friction[:, 0] == pytest.approx(friction * 0.3)
    first = env.reset(3)
    assert first[6:9] == [0.5, 0.0, 0.0]  # the command is never perturbed
    for _ in range(6):
        obs, _, done, _ = env.step([0.0] * 12)
        assert len(obs) == obr.ENV_OBS_LEN and obs[6:9] == [0.5, 0.0, 0.0]
        if done:
            break
    with pytest.raises(ValueError):
        env.apply_perturbation("teleport")
    for bad in (
        {"command": [2.0, 0.0, 0.0]},
        {"command": [0.5, 0.0]},
        {"command": "fast"},
        {"command": [True, 0.0, 0.0]},
        {"success": "dance"},
        {"survive_steps": 0},
        {"fall_height_fraction": 1.5},
        {"embodiment": {}},
        {"faults": {}},
    ):
        with pytest.raises(ValueError):
            OpenBipedEnv(bad)


@needs_mujoco
def test_env_refuses_an_edited_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.envs import open_biped

    monkeypatch.setattr(open_biped, "MODEL_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="is not the pinned"):
        open_biped.OpenBipedEnv({})


def _dummy_agent_file(tmp_path: Path) -> Path:
    """An agent module running a self-made zero network through the real adapter code."""
    data = _onnx_model().SerializeToString()
    onnx_path = tmp_path / "dummy.onnx"
    onnx_path.write_bytes(data)
    agent = tmp_path / "dummy_open_biped_agent.py"
    agent.write_text(
        "from provingground.adapters import open_biped_ref_a as obr\n"
        "from provingground.adapters.reference_policy import ReferencePolicyAgent\n"
        f"_data = obr.read_verified({str(onnx_path)!r}, "
        f"{hashlib.sha256(data).hexdigest()!r})\n"
        "_agent = ReferencePolicyAgent(\n"
        "    obr.OnnxReferencePolicy(\n"
        "        obr.spec(sha256=obr.hashlib.sha256(_data).hexdigest()), _data\n"
        "    ),\n"
        "    observation_builder=obr.GaitClockObservationBuilder(),\n"
        ")\n"
        "def reset(seed):\n    _agent.reset(seed)\n"
        "def act(obs):\n    return _agent.act(obs)\n"
        "def sai_extension():\n    return dict(_agent.sai_extension())\n"
    )
    return agent


@needs_mujoco
@needs_onnx
def test_suite_runs_end_to_end_with_a_dummy_policy(tmp_path: Path) -> None:
    from provingground.cli import main
    from provingground.scorecard import validate

    out = tmp_path / "sc.json"
    agent = str(_dummy_agent_file(tmp_path))
    rc = main(
        ["run", "open-biped-locomotion", "--agent", agent, "--episodes", "1", "--out", str(out)]
    )
    assert rc in (0, 1)
    sc = json.loads(out.read_text())
    validate(sc)
    assert sc["suite"]["name"] == "open-biped-locomotion"
    names = {r["scenario"] for r in sc["results"]}
    assert {"stand", "walk-forward"} <= names
    trace = out.with_suffix(".trace.jsonl").read_text().splitlines()
    actions = [json.loads(line) for line in trace if '"kind":"action"' in line]
    assert actions and all("world_model" not in m for m in actions)


# -- the real weights: only with a local copy (never in CI) -----------------------------------
@needs_mujoco
@needs_onnx
@pytest.mark.skipif(
    not os.environ.get(obr.WEIGHTS_ENV), reason=f"set {obr.WEIGHTS_ENV} to the pinned ONNX"
)
def test_real_weights_stand_and_walk() -> None:  # pragma: no cover - local only
    """Mirrors the sandbox run (seeds 0-4, 10 s, stand and 0.5 m/s): records falls only."""
    from provingground.envs.open_biped import OpenBipedEnv

    agent = obr.load_open_biped_ref_a()
    for command in ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0]):
        env = OpenBipedEnv({"command": command})
        for seed in range(5):
            obs = env.reset(seed)
            agent.reset(seed)
            for _ in range(500):
                obs, _, done, info = env.step(agent.act(obs))
                if done:
                    break
            assert info["success"], (command, seed, info)


# -- CLI ----------------------------------------------------------------------------------------
def test_cli_check_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from provingground.cli import main

    monkeypatch.delenv(obr.WEIGHTS_ENV, raising=False)
    monkeypatch.setenv(obr.CACHE_ENV, str(tmp_path))
    assert main(["reference-policy", "check", "open-biped-ref-a"]) == 1
    assert "[TBD]" in capsys.readouterr().err
    other = tmp_path / "other.onnx"
    other.write_bytes(PAYLOAD)
    assert main(["reference-policy", "check", "open-biped-ref-a", "--weights", str(other)]) == 1
    assert "does not match the pinned" in capsys.readouterr().err


@needs_onnx
def test_cli_check_reports_the_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from provingground.cli import main

    data = _onnx_model().SerializeToString()
    monkeypatch.setattr(obr, "WEIGHTS_SHA256", hashlib.sha256(data).hexdigest())
    w = tmp_path / "w.onnx"
    w.write_bytes(data)
    assert main(["reference-policy", "check", "open-biped-ref-a", "--weights", str(w)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ops"] == ["Elu", "Gemm"] and out["sha256"] == out["pinned_sha256"]


def test_cache_write_failure_is_a_weights_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_replace(src: Any, dst: Any) -> None:
        raise PermissionError("read-only cache")

    monkeypatch.setattr(obr.os, "replace", no_replace)
    with pytest.raises(WeightsError, match="could not write the weights cache"):
        obr.download_verified(
            "https://example.invalid/w.onnx",
            PAYLOAD_SHA,
            tmp_path / "w.onnx",
            opener=_opener(PAYLOAD, []),
        )
    assert list(tmp_path.iterdir()) == []  # the partial file is removed


# -- parity with the sandbox's reference control loop -----------------------------------------
SANDBOX_RUN = ROOT / "scripts" / "sandbox" / "biped_ref_a" / "sandbox_run.py"


@needs_mujoco
@needs_onnx
def test_env_matches_the_sandbox_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment plus the adapter reproduce ``sandbox_run.rollout`` (our own reference
    script, imported by path; nothing third-party is run) with a tiny self-made Gemm + Elu
    network: 2 s, seeds 0 and 1, stand and walk, displacement and minimum trunk height within
    1e-3 m. Not bit-identical: the sandbox computes in float32, the environment in float64."""
    for module in ("yaml", "defusedxml"):
        pytest.importorskip(module)
    import importlib.util

    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto
    from onnx import helper as h

    from provingground.envs import open_biped as ob

    spec_ = importlib.util.spec_from_file_location("pg_sandbox_run", SANDBOX_RUN)
    assert spec_ is not None and spec_.loader is not None
    sandbox = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(sandbox)
    monkeypatch.setattr(sandbox, "DURATION_S", 2.0)

    rng = np.random.default_rng(1)
    x = h.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 47])
    y = h.make_tensor_value_info("action", TensorProto.FLOAT, [1, 12])
    w = h.make_tensor(
        "W", TensorProto.FLOAT, [47, 12], (rng.standard_normal(47 * 12) * 0.05).astype(np.float32)
    )
    b = h.make_tensor("B", TensorProto.FLOAT, [12], np.zeros(12, np.float32))
    nodes = [h.make_node("Gemm", ["obs", "W", "B"], ["g"]), h.make_node("Elu", ["g"], ["action"])]
    graph = h.make_graph(nodes, "g", [x], [y], [w, b])
    data = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]).SerializeToString()
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])

    # The sandbox config, written from the pinned values the environment and adapter carry.
    cfg = {
        "sim": {"dt": ob.PHYSICS_DT},
        "env": {"num_observations": obr.OBS_LEN, "num_actions": obr.ACTION_LEN},
        "init_state": {
            "pos": list(ob.INIT_POS),
            "rot": [0.0, 0.0, 0.0, 1.0],
            "default_joint_angles": {**ob.DEFAULT_ANGLES, "default": 0.0},
        },
        "control": {
            "stiffness": dict(ob.KP),
            "damping": dict(ob.KD),
            "action_scale": ob.ACTION_SCALE,
            "decimation": ob.DECIMATION,
        },
        "normalization": {
            "gravity": obr.SCALE_GRAVITY,
            "lin_vel": obr.SCALE_LIN_VEL,
            "ang_vel": obr.SCALE_ANG_VEL,
            "dof_pos": obr.SCALE_DOF_POS,
            "dof_vel": obr.SCALE_DOF_VEL,
            "clip_actions": obr.ACTION_CLIP,
        },
        "commands": {"gait_frequency": list(obr.GAIT_FREQUENCY_RANGE_HZ)},
    }
    xml = ob.model_xml()
    steps = round(2.0 * obr.CONTROL_HZ)
    sha = hashlib.sha256(data).hexdigest()
    for scenario in ("stand", "walk_forward"):
        command = sandbox.SCENARIOS[scenario]["command"]
        for seed in (0, 1):
            ref = sandbox.rollout(xml, cfg, sess, scenario, seed)
            agent = ReferencePolicyAgent(
                obr.OnnxReferencePolicy(obr.spec(sha256=sha), data),
                observation_builder=GaitClockObservationBuilder(),
            )
            # No early termination, so both run the full 2 s.
            env = ob.OpenBipedEnv({"command": command, "fall_height_fraction": 1e-9})
            obs = env.reset(seed)
            agent.reset(seed)
            min_z = float(env.data.qpos[2])
            for _ in range(steps):
                obs, _, _, info = env.step(agent.act(obs))
                min_z = min(min_z, float(env.data.qpos[2]))
            assert info["progress"] == pytest.approx(ref["forward_displacement_x_m"], abs=1e-3)
            lateral = float(env.data.qpos[1])
            assert lateral == pytest.approx(ref["lateral_displacement_y_m"], abs=1e-3)
            assert min_z == pytest.approx(ref["min_trunk_z_m"], abs=1e-3)
