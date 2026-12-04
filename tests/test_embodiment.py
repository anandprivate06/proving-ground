"""Embodiment manifest v0 (ADR-0016): schema, validation, hash, import, CLI, env wiring."""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground import scorecard as scorecard_mod
from provingground.cli import main
from provingground.core import Environment, Scenario, Suite
from provingground.embodiment import (
    Embodiment,
    EmbodimentError,
    ImportRejectedError,
    apply_to_mujoco,
    canonical_form,
    derive_sim_params,
    embodiment_hash,
    import_mjcf,
    import_schematic,
    import_urdf,
    load_embodiment,
    parse_embodiment,
    validate_manifest,
)
from provingground.embodiment.importers import MAX_XML_ELEMENTS
from provingground.plugins import load_registry
from provingground.runner import Runner

from .conftest import EXAMPLES, ROOT

FIX = Path(__file__).parent / "fixtures" / "embodiment"
HUMANOID = EXAMPLES / "embodiment" / "humanoid_joint_control.v0.json"


def base() -> dict[str, Any]:
    return {
        "embodiment_schema_version": "0.1.0",
        "name": "t",
        "version": "1",
        "source": "manual",
        "components": [
            {"id": "enc_a", "kind": "sensor", "subkind": "encoder", "joint": "a"},
            {"id": "act_a", "kind": "actuator", "subkind": "motor", "joint": "a"},
            {"id": "can0", "kind": "interface", "subkind": "can"},
            {"id": "bat", "kind": "power", "subkind": "battery"},
            {"id": "cpu", "kind": "compute"},
        ],
        "connections": [
            {"kind": "data", "from": "enc_a", "to": "cpu", "via": "can0"},
            {"kind": "power", "from": "bat", "to": "act_a", "voltage_v": 24},
        ],
    }


def errors_of(doc: Any) -> list[str]:
    with pytest.raises(EmbodimentError) as exc:
        validate_manifest(doc)
    return exc.value.errors


# -- schema -------------------------------------------------------------------------------
def test_valid_minimal_and_reference_manifest() -> None:
    validate_manifest(base())
    emb = load_embodiment(HUMANOID)
    assert emb.name == "generic-humanoid-joint-control"
    kinds = {c["kind"] for c in emb.document["components"]}
    assert kinds == {"sensor", "compute", "actuator", "interface", "power"}
    subs = {c.get("subkind") for c in emb.document["components"]}
    assert {
        "encoder",
        "imu",
        "force_torque",
        "motor",
        "driver",
        "can",
        "battery",
        "regulator",
    } <= subs


def test_reference_manifest_marks_everything_validate() -> None:
    doc = json.loads(HUMANOID.read_text())
    assert "[VALIDATE]" in doc["notes"] and doc["validate"]["specs"] is True
    assert "GENERIC" in doc["notes"]
    for c in doc["components"]:
        if c.get("specs"):
            assert "[VALIDATE]" in c["notes"] and c["validate"] is True, c["id"]


def test_specs_are_typed_and_extensible() -> None:
    doc = base()
    doc["x-vendor"] = {"anything": 1}
    doc["components"][0]["x-note"] = [1]
    doc["components"][0]["specs"] = {
        "range": {"min": -1, "max": 1, "unit": "rad"},
        "resolution": {"value": 0.01, "unit": "rad"},
        "latency_ms": 1.5,
        "rate_hz": 100,
        "noise": {"model": "gaussian", "params": {"std": 0.1}, "unit": "rad"},
        "x-custom": "ok",
    }
    validate_manifest(doc)


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda d: d.pop("name"), "'name' is a required property"),
        (lambda d: d.update(embodiment_schema_version="9"), "embodiment_schema_version"),
        (lambda d: d.update(source="sdf"), "source"),
        (lambda d: d.update(surprise=1), "surprise"),
        (lambda d: d.update(components=[]), "components"),
        (lambda d: d["components"][0].update(id="Bad Id"), "components[0].id"),
        (lambda d: d["components"][0].update(kind="widget"), "components[0].kind"),
        (lambda d: d["components"][0].update(subkind="motor"), "components[0].subkind"),
        (lambda d: d["components"][1].pop("subkind"), "subkind"),
        (
            lambda d: d["components"][0].update(
                specs={"range": {"min": 0, "max": 1, "unit": "furlong"}}
            ),
            "unit",
        ),
        (lambda d: d["components"][0].update(specs={"range": {"min": 0, "max": 1}}), "unit"),
        (lambda d: d["components"][0].update(specs={"latency_ms": -1}), "latency_ms"),
        (lambda d: d["components"][0].update(specs={"rate_hz": 0}), "rate_hz"),
        (lambda d: d["components"][0].update(specs={"latency": 3}), "latency"),
        (lambda d: d["components"][0].update(specs={"latency_ms": "3"}), "latency_ms"),
        (
            lambda d: d["components"][0].update(
                specs={"noise": {"model": "gaussian", "unit": "rad"}}
            ),
            "params",
        ),
        (
            lambda d: d["components"][0].update(
                specs={"noise": {"model": "gaussian", "params": {"std": -1}, "unit": "rad"}}
            ),
            "std",
        ),
        (lambda d: d["connections"][0].update(kind="radio"), "connections[0].kind"),
        (lambda d: d["connections"][1].update(via="can0"), "connections[1]"),
        (lambda d: d["connections"][0].update(voltage_v=5), "connections[0]"),
    ],
)
def test_schema_rejects(mutate: Any, needle: str) -> None:
    doc = base()
    mutate(doc)
    assert any(needle in e for e in errors_of(doc)), errors_of(doc)


def test_non_object_and_depth_and_nan_rejected() -> None:
    assert "JSON object" in errors_of([1])[0]
    deep: Any = {}
    cur = deep
    for _ in range(40):
        cur["x-a"] = {}
        cur = cur["x-a"]
    d = base()
    d["x-deep"] = deep
    assert "nesting" in errors_of(d)[0]
    d2 = base()
    d2["components"][0]["specs"] = {"latency_ms": float("nan")}
    assert "NaN" in errors_of(d2)[0]


# -- cross references ----------------------------------------------------------------------
def test_duplicate_ids_rejected() -> None:
    doc = base()
    doc["components"].append(dict(doc["components"][0]))
    assert any("duplicate component id 'enc_a'" in e for e in errors_of(doc))


def test_unknown_references_rejected() -> None:
    doc = base()
    doc["connections"][0]["from"] = "ghost"
    doc["connections"][1]["to"] = "phantom"
    doc["connections"].append({"kind": "data", "from": "cpu", "to": "enc_a", "via": "nobus"})
    errs = errors_of(doc)
    assert any("connections[0].from: unknown component id 'ghost'" in e for e in errs)
    assert any("connections[1].to: unknown component id 'phantom'" in e for e in errs)
    assert any("connections[2].via: unknown component id 'nobus'" in e for e in errs)


def test_via_must_be_interface_and_no_self_links() -> None:
    doc = base()
    doc["connections"][0]["via"] = "cpu"
    doc["connections"].append({"kind": "power", "from": "bat", "to": "bat"})
    errs = errors_of(doc)
    assert any("not an interface" in e for e in errs)
    assert any("linked to itself" in e for e in errs)


def test_inverted_ranges_rejected() -> None:
    doc = base()
    doc["components"][0]["specs"] = {"range": {"min": 2, "max": 1, "unit": "rad"}}
    doc["components"][3]["specs"] = {"voltage_min_v": 50, "voltage_max_v": 40}
    errs = errors_of(doc)
    assert any("exceeds max" in e for e in errs)
    assert any("voltage_min_v exceeds" in e for e in errs)


def test_error_message_lists_problems_and_caps() -> None:
    doc = base()
    doc["components"] = [{"id": f"BAD{i}", "kind": "compute"} for i in range(30)]
    with pytest.raises(EmbodimentError, match=r"and .* more"):
        validate_manifest(doc)


# -- parsing and hashing -------------------------------------------------------------------
def test_parse_errors() -> None:
    with pytest.raises(EmbodimentError, match="not valid JSON"):
        parse_embodiment("{nope")
    with pytest.raises(EmbodimentError, match="exceeds"):
        parse_embodiment("{}" + " " * 100, max_bytes=10)
    with pytest.raises(EmbodimentError, match=r"non-finite|NaN"):
        parse_embodiment('{"a": NaN}')


def test_load_embodiment_caps_size(tmp_path: Path) -> None:
    p = tmp_path / "big.json"
    p.write_text(" " * 2000)
    with pytest.raises(EmbodimentError, match="exceeds"):
        load_embodiment(p, max_bytes=1000)


def test_hash_is_stable_and_order_independent() -> None:
    doc = base()
    h = embodiment_hash(doc)
    assert h == embodiment_hash(copy.deepcopy(doc))
    shuffled = copy.deepcopy(doc)
    random.Random(1).shuffle(shuffled["components"])
    shuffled["connections"].reverse()
    shuffled = {k: shuffled[k] for k in reversed(list(shuffled))}
    assert embodiment_hash(shuffled) == h
    changed = copy.deepcopy(doc)
    changed["components"][0]["id"] = "enc_b"
    assert embodiment_hash(changed) != h
    assert len(h) == 64
    assert Embodiment.from_document(shuffled).sha256 == h
    assert canonical_form(doc)["components"][0]["id"] == "act_a"


def test_hash_ignores_number_spelling() -> None:
    a, b = base(), base()
    a["components"][0]["specs"] = {"rate_hz": 100}
    b["components"][0]["specs"] = {"rate_hz": 100.0}
    assert embodiment_hash(a) == embodiment_hash(b)


def test_reference_hash_is_pinned_to_content() -> None:
    emb = load_embodiment(HUMANOID)
    assert emb.sha256 == embodiment_hash(json.loads(HUMANOID.read_text()))


# -- derived sim params --------------------------------------------------------------------
def test_derive_sim_params() -> None:
    doc = base()
    doc["components"][0]["specs"] = {
        "noise": {"model": "gaussian", "params": {"std": 0.01}, "unit": "rad"}
    }
    doc["components"].append(
        {
            "id": "imu",
            "kind": "sensor",
            "subkind": "imu",
            "specs": {"noise": {"model": "gaussian", "params": {"std": 0.03}, "unit": "rad/s"}},
        }
    )
    doc["components"].append(
        {
            "id": "cam",
            "kind": "sensor",
            "subkind": "camera",
            "specs": {"noise": {"model": "uniform", "params": {"half_width": 5}, "unit": "count"}},
        }
    )
    doc["components"][1]["specs"] = {
        "torque_limit_nm": 10,
        "force_limit_n": 20,
        "velocity_limit_rad_s": 3,
        "velocity_limit_m_s": 1,
        "current_limit_a": 7,
        "thermal_limit_c": 90,
    }
    doc["components"][1]["binding"] = {"mujoco_actuator": "m"}
    doc["components"][3]["specs"] = {"voltage_min_v": 20, "voltage_max_v": 30}
    sim = derive_sim_params(doc)
    assert sim.obs_noise_std == 0.03
    assert [s.gaussian_std for s in sim.sensors] == [0.01, 0.03, None]
    a = sim.actuators[0]
    assert (a.id, a.mujoco_actuator, a.torque_limit_nm) == ("act_a", "m", 10)
    s = sim.safety
    assert s.torque_nm == {"act_a": 10} and s.force_n == {"act_a": 20}
    assert s.velocity_rad_s == {"act_a": 3} and s.velocity_m_s == {"act_a": 1}
    assert s.current_a == {"act_a": 7} and s.thermal_c == {"act_a": 90}
    assert s.voltage_window_v == {"bat": (20, 30)}
    assert derive_sim_params(base()).obs_noise_std is None


class _Named:
    def __init__(self, id: int) -> None:
        self.id = id


class FakeModel:
    """Duck-typed MjModel: two joint motors (gear 10 and 0), one position servo."""

    nu = 4

    def __init__(self) -> None:
        self.actuator_gear = [[10.0], [0.0], [5.0], [2.0]]
        self.actuator_trntype = [0, 0, 0, 0]
        self.actuator_gaintype = [0, 0, 1, 0]
        self.actuator_biastype = [0, 0, 0, 0]
        self.actuator_gainprm = [[1.0], [1.0], [1.0], [1.0]]
        self.actuator_trnid = [[0, 0], [1, 0], [2, 0], [3, 0]]
        self.actuator_forcelimited = [0, 0, 0, 1]
        self.actuator_forcerange = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-0.5, 0.5]]
        self._act = {"m0": 0, "gear0": 1, "servo": 2, "tight": 3}
        self._joint = {"j0": 0, "j1": 1}

    def actuator(self, name: str) -> _Named:
        return _Named(self._act[name])

    def joint(self, name: str) -> _Named:
        return _Named(self._joint[name])


def _actuator_doc(**binding_and_specs: Any) -> dict[str, Any]:
    doc = base()
    doc["components"] = [
        {"id": cid, "kind": "actuator", "subkind": "motor", **kw}
        for cid, kw in binding_and_specs.items()
    ]
    doc["connections"] = []
    return doc


def test_apply_to_mujoco_tightens_only() -> None:
    doc = _actuator_doc(
        a={"binding": {"mujoco_actuator": "m0"}, "specs": {"torque_limit_nm": 20}},
        b={"binding": {"mujoco_joint": "j0"}, "specs": {"torque_limit_nm": 99}},
        c={"binding": {"mujoco_actuator": "gear0"}, "specs": {"torque_limit_nm": 1}},
        d={"binding": {"mujoco_actuator": "servo"}, "specs": {"torque_limit_nm": 1}},
        e={"binding": {"mujoco_actuator": "nope"}, "specs": {"torque_limit_nm": 1}},
        f={"binding": {"mujoco_joint": "nojoint"}, "specs": {"torque_limit_nm": 1}},
        g={"binding": {"mujoco_actuator": "tight"}, "specs": {"torque_limit_nm": 100}},
        h={"specs": {"torque_limit_nm": 1}},
        i={"binding": {"mujoco_actuator": "m0"}},
    )
    model = FakeModel()
    caps, effects = apply_to_mujoco(model, derive_sim_params(doc))
    # a: 20/10 = 2.0; b (same actuator via joint j0): 99/10 = 9.9 would loosen -> stays 2.0
    assert caps[0] == 2.0
    assert model.actuator_forcerange[0] == [-2.0, 2.0]
    assert model.actuator_forcelimited[0] == 1
    # g: existing force range 0.5 is tighter than 100/2 = 50 and is kept
    assert model.actuator_forcerange[3] == [-0.5, 0.5] and caps[3] == 0.5
    assert 1 not in caps and 2 not in caps
    assert sum("skipped" in e for e in effects) == 4
    assert any("actuator_limit:a->m0" in e for e in effects)


def test_apply_to_mujoco_divides_control_cap_by_gain() -> None:
    doc = _actuator_doc(a={"binding": {"mujoco_actuator": "m0"}, "specs": {"torque_limit_nm": 20}})
    model = FakeModel()
    model.actuator_gainprm[0][0] = 4.0
    caps, _ = apply_to_mujoco(model, derive_sim_params(doc))
    assert model.actuator_forcerange[0] == [-2.0, 2.0]  # force = torque / gear
    assert caps[0] == 0.5  # ctrl * gain <= force limit
    model.actuator_gainprm[0][0] = 0.0
    caps, effects = apply_to_mujoco(_fake_with_gain(0.0), derive_sim_params(doc))
    assert caps == {} and any("gain 0.0 is not positive" in e for e in effects)


def _fake_with_gain(gain: float) -> FakeModel:
    m = FakeModel()
    m.actuator_gainprm[0][0] = gain
    return m


# -- XML import ---------------------------------------------------------------------------
def test_urdf_import_roundtrip() -> None:
    doc = import_urdf((FIX / "tiny.urdf").read_bytes())
    validate_manifest(doc)
    assert doc["source"] == "urdf" and doc["name"] == "tiny-arm"
    by = {c["id"]: c for c in doc["components"]}
    assert set(by) == {
        "act_shoulder", "enc_shoulder", "act_elbow-2", "enc_elbow-2", "act_lift", "enc_lift"
    }  # fmt: skip
    assert by["act_shoulder"]["specs"] == {"torque_limit_nm": 12, "velocity_limit_rad_s": 3}
    assert by["enc_shoulder"]["specs"]["range"] == {"min": -1.5, "max": 1.5, "unit": "rad"}
    assert by["act_lift"]["specs"] == {"force_limit_n": 40, "velocity_limit_m_s": 0.5}
    assert by["enc_lift"]["specs"]["range"]["unit"] == "m"
    assert "specs" not in by["enc_elbow-2"]  # continuous: no range
    assert by["act_elbow-2"]["joint"] == "Elbow-2"
    notes = doc["notes"]
    assert "[VALIDATE]" in notes and "not guessed" in notes
    assert "floating" in notes and "<transmission>" in notes and "<dynamics>" in notes
    assert "derived from the source name 'Elbow-2'" in notes
    assert doc["validate"]["specs"] is True
    # round trip: hashing the skeleton is stable and it survives load
    assert Embodiment.from_document(doc).sha256 == embodiment_hash(doc)


def test_mjcf_import_roundtrip() -> None:
    doc = import_mjcf((FIX / "tiny.xml").read_bytes())
    validate_manifest(doc)
    by = {c["id"]: c for c in doc["components"]}
    assert doc["source"] == "mjcf" and doc["name"] == "tiny-mjcf"
    assert by["act_m1"]["specs"] == {"torque_limit_nm": 16}  # forcerange 8 x gear 2
    assert by["act_m1"]["binding"] == {"mujoco_actuator": "m1"}
    assert by["act_position1"]["specs"] == {"force_limit_n": 30}  # slide joint -> N
    assert by["act_position1"]["binding"] == {"mujoco_joint": "j2"}
    assert "specs" not in by["act_skewed"]
    assert by["sen_q1"]["subkind"] == "encoder" and by["sen_q1"]["joint"] == "j1"
    assert by["sen_q1"]["specs"]["noise"] == {
        "model": "gaussian", "params": {"std": 0.002}, "unit": "rad"
    }  # fmt: skip
    assert by["sen_gyro"]["subkind"] == "imu" and by["sen_acc"]["subkind"] == "imu"
    assert by["sen_foot"]["subkind"] == "force_torque"
    notes = doc["notes"]
    assert "forcerange '-1 5' not mapped" in notes
    assert "specs" not in by["act_multi"] and "is not a scalar" in notes
    assert "specs" not in by["act_ghost"] and "no known joint" in notes
    assert by["sen_v2"]["specs"]["noise"]["unit"] == "m/s"  # slide joint
    assert by["sen_q2"]["specs"]["noise"]["unit"] == "m"
    assert "specs" not in by["sen_qghost"] and "no scalar unit" in notes
    assert "actuator 'weird': tendon/site transmission" in notes
    assert by["act_musc"]["joint"] == "j1" and "specs" not in by["act_musc"]
    assert "<framepos> sensor not mapped" in notes
    assert "gear '2' applied to forcerange only" in notes


def test_import_skips_unmappable_and_rejects_empty() -> None:
    with pytest.raises(ImportRejectedError, match="no components"):
        import_urdf("<robot name='x'><link name='a'/></robot>")
    with pytest.raises(ImportRejectedError, match="not a URDF"):
        import_urdf("<mujoco/>")
    with pytest.raises(ImportRejectedError, match="not an MJCF"):
        import_mjcf("<robot/>")
    with pytest.raises(ImportRejectedError, match="malformed"):
        import_urdf("<robot>")


def test_import_odd_values_go_to_notes() -> None:
    urdf = (
        "<robot name='x'><joint name='j' type='revolute'><limit effort='abc' velocity='-1' "
        "lower='1' upper='0'/></joint><joint type='revolute'/><joint name='k' type='gearbox'/>"
        "<joint name='m' type='revolute'><mimic joint='j'/></joint></robot>"
    )
    doc = import_urdf(urdf)
    assert "effort or velocity missing, not positive or invalid" in doc["notes"]
    assert "without a name" in doc["notes"] and "'gearbox' not mapped" in doc["notes"]
    assert "<mimic>" in doc["notes"]
    assert "range" not in doc["components"][1].get("specs", {})  # lower > upper: not mapped
    mjcf = (
        "<mujoco><include file='a.xml'/><default/><actuator><motor joint='j' class='c' "
        "forcerange='a b'/><motor tendon='t'/><motor site='s'/></actuator></mujoco>"
    )
    d2 = import_mjcf(mjcf)
    assert "<include> not followed" in d2["notes"] and "<default> classes" in d2["notes"]
    assert "class 'c' not resolved" in d2["notes"] and "forcerange not numeric" in d2["notes"]
    assert "tendon/site transmission" in d2["notes"]


def test_urdf_negative_effort_gets_a_note() -> None:
    doc = import_urdf(
        "<robot><joint name='j' type='revolute'><limit effort='-5' velocity='2'/></joint></robot>"
    )
    assert "not positive" in doc["notes"]
    assert (
        "specs" not in doc["components"][0]
        or "torque_limit_nm" not in doc["components"][0]["specs"]
    )


def test_import_id_collision_rejected() -> None:
    clash = "<robot><joint name='a b' type='revolute'/><joint name='a_b' type='revolute'/></robot>"
    with pytest.raises(ImportRejectedError, match="unique component id"):
        import_urdf(clash)


def test_import_long_names_and_notes_are_capped() -> None:
    doc = import_urdf(f"<robot name='{'n' * 500}'><joint name='j' type='revolute'/></robot>")
    assert len(doc["name"]) == 200
    many = "".join(
        f"<joint name='j{i}' type='revolute'><mimic/><dynamics/></joint>" for i in range(200)
    )
    big = import_urdf(f"<robot>{many}</robot>")
    assert big["notes"].endswith("(notes truncated)") and len(big["notes"]) < 8000


# -- hostile XML --------------------------------------------------------------------------
def test_xxe_rejected() -> None:
    with pytest.raises(ImportRejectedError, match="DOCTYPE"):
        import_urdf((FIX / "xxe.urdf").read_bytes())


def test_billion_laughs_rejected() -> None:
    with pytest.raises(ImportRejectedError, match="entity expansion"):
        import_mjcf((FIX / "billion_laughs.xml").read_bytes())


@pytest.mark.parametrize(
    "payload",
    [
        b"<!ENTITY a 'b'><robot/>",
        b"<robot><!ELEMENT x ANY></robot>",
        b"<!doctype robot><robot/>",
    ],
)
def test_other_declarations_rejected(payload: bytes) -> None:
    with pytest.raises(ImportRejectedError):
        import_urdf(payload)


def test_defusedxml_is_a_second_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.embodiment import importers

    monkeypatch.setattr(importers, "_DECL", re.compile(rb"(?!)"))  # pre-screen disabled
    for fixture, fn in (("xxe.urdf", import_urdf), ("billion_laughs.xml", import_mjcf)):
        with pytest.raises(ImportRejectedError, match="unsafe XML rejected"):
            fn((FIX / fixture).read_bytes())


def test_comments_and_cdata_are_allowed() -> None:
    doc = import_urdf(
        b"<robot name='r'><!-- fine --><joint name='j' type='revolute'/>"
        b"<gazebo><![CDATA[ x ]]></gazebo></robot>"
    )
    assert "<gazebo> element not mapped" in doc["notes"]


def test_size_encoding_and_element_caps() -> None:
    with pytest.raises(ImportRejectedError, match="exceeds"):
        import_urdf(b"<robot>" + b" " * 100 + b"</robot>", max_bytes=50)
    with pytest.raises(ImportRejectedError, match="UTF-8"):
        import_urdf("<robot/>".encode("utf-16"))
    with pytest.raises(ImportRejectedError, match="UTF-8"):
        import_urdf(b'<?xml version="1.0" encoding="ISO-8859-1"?><robot/>')
    with pytest.raises(ImportRejectedError, match="UTF-8"):
        import_urdf(b"<robot>\x00</robot>")
    decl = b'\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8"?>'
    ok = decl + b'<robot><joint name="j" type="revolute"/></robot>'
    assert import_urdf(ok)["components"]
    huge = b"<robot>" + b"<link/>" * (MAX_XML_ELEMENTS + 1) + b"</robot>"
    with pytest.raises(ImportRejectedError, match="elements"):
        import_urdf(huge)


def test_schematic_import_is_a_documented_stub() -> None:
    with pytest.raises(NotImplementedError, match=r"\[TBD\]"):
        import_schematic("{}")


# -- CLI ----------------------------------------------------------------------------------
def test_cli_check_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["embodiment", "check", str(HUMANOID)]) == 0
    out = capsys.readouterr().out
    assert "valid embodiment manifest" in out and load_embodiment(HUMANOID).sha256 in out
    assert main(["embodiment", "check", str(HUMANOID), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["components"] == 28 and summary["sha256"] == load_embodiment(HUMANOID).sha256


def test_cli_check_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = base()
    doc["components"].append(dict(doc["components"][0]))
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(doc))
    assert main(["embodiment", "check", str(p)]) == 1
    assert "duplicate component id" in capsys.readouterr().err


def test_cli_import(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["embodiment", "import", "--from", "urdf", str(FIX / "tiny.urdf")]) == 0
    stdout = json.loads(capsys.readouterr().out)
    out = tmp_path / "m.json"
    assert (
        main(["embodiment", "import", "--from", "mjcf", str(FIX / "tiny.xml"), "--out", str(out)])
        == 0
    )
    assert stdout["source"] == "urdf" and json.loads(out.read_text())["source"] == "mjcf"
    assert main(["embodiment", "check", str(out)]) == 0
    capsys.readouterr()
    assert main(["embodiment", "import", "--from", "urdf", str(FIX / "xxe.urdf")]) == 1
    assert "DOCTYPE" in capsys.readouterr().err
    assert main(["embodiment", "import", "--from", "schematic", str(FIX / "tiny.urdf")]) == 1
    assert "[TBD]" in capsys.readouterr().err


# -- environment wiring and run manifest --------------------------------------------------
class StubEnv(Environment):
    """Minimal environment that consumes the embodiment like the MuJoCo one does."""

    name = "stub-embodied"
    version = "1"
    safety_rules = ("rule",)

    def __init__(self, params: Any) -> None:
        self.embodiment = None
        self.embodiment_effects: list[str] = []
        self.torque_cap: float | None = None
        if params.get("embodiment") is not None:
            self.embodiment = Embodiment.from_document(params["embodiment"])
            lim = self.embodiment.sim_params().safety.torque_nm
            self.torque_cap = min(lim.values()) if lim else None
            self.embodiment_effects = [f"torque_cap={self.torque_cap}"]

    def reset(self, seed: int) -> Any:
        return 0

    def step(self, action: Any) -> Any:
        capped = self.torque_cap is not None and float(action) > self.torque_cap
        v = [{"rule": "rule", "severity": "low"}] if capped else []
        return 0, 0.0, True, {"success": not v, "violations": v}


class Const:
    name = "const"
    adapter = "gymnasium-policy"
    model = None

    def __init__(self, value: float) -> None:
        self.value = value

    def reset(self, seed: int) -> None: ...
    def act(self, obs: Any) -> float:
        return self.value

    def usage(self) -> dict[str, Any]:
        return {}

    def fingerprint(self) -> str:
        return "0" * 64

    def close(self) -> None: ...


def _suite(params: dict[str, Any] | None = None) -> Suite:
    return Suite(
        name="s",
        version="1",
        seed=1,
        scenarios=[Scenario("sc", "stub-embodied", 1, 3, params=params or {})],
    )


def _registry() -> Any:
    reg = load_registry()
    reg.envs["stub-embodied"] = StubEnv
    return reg


def _limited() -> dict[str, Any]:
    doc = _actuator_doc(a={"specs": {"torque_limit_nm": 5}})
    return doc


def test_runner_records_embodiment_and_env_uses_limits() -> None:
    emb = Embodiment.from_document(_limited())
    sc = Runner(_suite(), Const(10.0), registry=_registry(), embodiment=emb).run()
    block = sc["manifest"]["embodiment"]
    assert block["sha256"] == emb.sha256 == embodiment_hash(block["document"])
    assert block["applied_to"] == [{"environment": "stub-embodied", "effects": ["torque_cap=5.0"]}]
    assert sc["results"][0]["success_rate"] == 0.0  # the derived limit flagged the action
    scorecard_mod.validate(sc)
    ok = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    assert ok["results"][0]["success_rate"] == 1.0


def test_runner_without_embodiment_is_unchanged() -> None:
    sc = Runner(_suite(), Const(10.0), registry=_registry()).run()
    assert "embodiment" not in sc["manifest"]
    assert sc["results"][0]["success_rate"] == 1.0
    scorecard_mod.validate(sc)


def test_suite_param_embodiment_is_recorded() -> None:
    sc = Runner(_suite({"embodiment": _limited()}), Const(1.0), registry=_registry()).run()
    assert sc["manifest"]["embodiment"]["sha256"] == embodiment_hash(_limited())


def test_conflicting_suite_embodiments_rejected() -> None:
    other = _actuator_doc(b={"specs": {"torque_limit_nm": 6}})
    suite = Suite(
        "s", "1", 1,
        [
            Scenario("a", "stub-embodied", 1, 3, params={"embodiment": _limited()}),
            Scenario("b", "stub-embodied", 1, 3, params={"embodiment": other}),
        ],
    )  # fmt: skip
    with pytest.raises(ValueError, match="different embodiment"):
        Runner(suite, Const(1.0), registry=_registry()).run()


def test_runner_embodiment_for_env_that_ignores_it() -> None:
    suite = Suite("s", "1", 1, [Scenario("g", "gridworld", 1, 3, params={})])
    sc = Runner(suite, Const(0.0), embodiment=_limited()).run()
    assert sc["manifest"]["embodiment"]["applied_to"] == []


def test_scenario_embodiment_on_unsupporting_env_is_an_error() -> None:
    suite = Suite(
        "s", "1", 1, [Scenario("g", "gridworld", 1, 3, params={"embodiment": _limited()})]
    )
    with pytest.raises(ValueError, match="does not support it"):
        Runner(suite, Const(0.0)).run()


def test_scorecard_embodiment_name_and_version_must_match_document() -> None:
    sc = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    for key, value in (("name", "Different-Robot"), ("version", "9.9.9")):
        bad = copy.deepcopy(sc)
        bad["manifest"]["embodiment"][key] = value
        with pytest.raises(jsonschema.ValidationError, match=f"embodiment.{key}"):
            scorecard_mod.validate(bad)


def test_cli_validate_rejects_forged_embodiment_label(tmp_path: Path) -> None:
    sc = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    sc["manifest"]["embodiment"]["name"] = "Different-Robot"
    p = tmp_path / "forged.json"
    p.write_text(json.dumps(sc))
    assert main(["validate", str(p)]) == 1


def test_duplicate_connections_rejected_and_hash_order_independent() -> None:
    doc = base()
    doc["connections"].append(dict(doc["connections"][0]))
    assert any("duplicate connection" in e for e in errors_of(doc))
    # Same (kind, from, to, via) key can no longer occur, but the sort still ties on JCS bytes.
    a, b = base(), base()
    link1 = {"kind": "power", "from": "bat", "to": "act_a", "voltage_v": 12}
    link2 = {"kind": "power", "from": "bat", "to": "act_a", "voltage_v": 24}
    a["connections"] = [link1, link2]
    b["connections"] = [link2, link1]
    assert embodiment_hash(a) == embodiment_hash(b)


def test_scorecard_embodiment_hash_mismatch_and_bad_doc_fail() -> None:
    sc = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    bad = copy.deepcopy(sc)
    bad["manifest"]["embodiment"]["sha256"] = "1" * 64
    with pytest.raises(jsonschema.ValidationError, match="does not match"):
        scorecard_mod.validate(bad)
    bad2 = copy.deepcopy(sc)
    bad2["manifest"]["embodiment"]["document"]["components"].append(
        bad2["manifest"]["embodiment"]["document"]["components"][0]
    )
    with pytest.raises(jsonschema.ValidationError, match="duplicate"):
        scorecard_mod.validate(bad2)


def test_embodiment_is_in_the_signed_content() -> None:
    from provingground.verify import signing_input

    sc = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    tampered = copy.deepcopy(sc)
    tampered["manifest"]["embodiment"]["document"]["name"] = "other"
    assert signing_input(sc) != signing_input(tampered)
    assert b"embodiment" in signing_input(sc)


def test_embodiment_runs_are_scorecard_1_1_and_others_are_unchanged() -> None:
    with_emb = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    assert with_emb["schema_version"] == "1.1.0" and "scoring" in with_emb
    scorecard_mod.validate(with_emb)
    assert scorecard_mod.schema_label(with_emb) == "v1"
    without = Runner(_suite(), Const(1.0), registry=_registry()).run()
    assert without["schema_version"] == "0.1.0"
    v1 = Runner(_suite(), Const(1.0), registry=_registry(), scorecard_version="v1").run()
    assert v1["schema_version"] == "1.0.0"
    suite_param = Runner(_suite({"embodiment": _limited()}), Const(1.0), registry=_registry())
    assert suite_param.run()["schema_version"] == "1.1.0"
    with pytest.raises(ValueError, match="needs scorecard_version v1"):
        Runner(
            _suite(),
            Const(1.0),
            registry=_registry(),
            embodiment=_limited(),
            scorecard_version="v0",
        )


def test_embodiment_block_is_rejected_in_older_schemas() -> None:
    sc = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    old = copy.deepcopy(sc)
    old["schema_version"] = "1.0.0"
    with pytest.raises(jsonschema.ValidationError):
        scorecard_mod.validate(old)


def test_published_scorecard_schemas_are_untouched() -> None:
    for name in ("scorecard.v0", "scorecard.v1"):
        assert "embodiment" not in (ROOT / "schema" / f"{name}.schema.json").read_text()


def test_cli_validate_accepts_1_0_0_and_1_1_0(tmp_path: Path) -> None:
    plain = Runner(_suite(), Const(1.0), registry=_registry(), scorecard_version="v1").run()
    emb = Runner(_suite(), Const(1.0), registry=_registry(), embodiment=_limited()).run()
    for sc in (plain, emb):
        p = tmp_path / f"{sc['schema_version']}.json"
        p.write_text(json.dumps(sc))
        assert main(["validate", str(p)]) == 0


def test_old_scorecards_still_validate() -> None:
    old = json.loads((EXAMPLES / "scorecard.illustrative.json").read_text())
    assert "embodiment" not in old["manifest"]
    scorecard_mod.validate(old)


def test_cli_run_with_embodiment(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "sc.json"
    argv = [
        "run",
        "gridworld-demo",
        "--agent",
        str(EXAMPLES / "random_agent.py"),
        "--out",
        str(out),
    ]
    assert main([*argv, "--embodiment", str(HUMANOID), "--no-trace"]) == 0
    sc = json.loads(out.read_text())
    assert sc["manifest"]["embodiment"]["sha256"] == load_embodiment(HUMANOID).sha256
    assert main(["validate", str(out)]) == 0
    assert main([*argv, "--embodiment", str(HUMANOID), "--backend", "docker"]) == 2
    capsys.readouterr()


def test_schema_files_are_valid_draft_2020_12() -> None:
    for name in ("embodiment.v0", "scorecard.v0", "scorecard.v1", "scorecard.v1.1"):
        schema = json.loads((ROOT / "schema" / f"{name}.schema.json").read_text())
        jsonschema.Draft202012Validator.check_schema(schema)


# -- MuJoCo (optional extra) --------------------------------------------------------------
def test_locomotion_env_applies_derived_limits() -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from provingground.envs.locomotion import LocomotionEnv

    doc = _actuator_doc(
        hip={
            "joint": "hip_1",
            "binding": {"mujoco_joint": "hip_1"},
            "specs": {"torque_limit_nm": 30},
        },
        ankle={"joint": "ankle_1", "binding": {"mujoco_joint": "nonexistent"},
               "specs": {"torque_limit_nm": 30}},
    )  # fmt: skip
    doc["components"].append(
        {
            "id": "imu",
            "kind": "sensor",
            "subkind": "imu",
            "specs": {"noise": {"model": "gaussian", "params": {"std": 0.07}, "unit": "rad/s"}},
        }
    )
    plain = LocomotionEnv({})
    env = LocomotionEnv({"embodiment": doc})
    try:
        assert plain.embodiment is None and plain.embodiment_effects == []
        assert env.embodiment is not None
        # hip_1 is actuator index 2 (gear 150): 30 N*m / 150 = 0.2 control units
        assert float(env._high[2]) == pytest.approx(0.2)
        assert float(env._low[2]) == pytest.approx(-0.2)
        assert float(env._high[0]) == 1.0 and float(plain._high[2]) == 1.0
        assert env.obs_noise_std == 0.07
        assert any("hip" in e for e in env.embodiment_effects)
        assert any("skipped ankle" in e for e in env.embodiment_effects)
        env.reset(1)
        _, _, _, info = env.step([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert {"rule": "unsafe_torque", "severity": "medium"} in info["violations"]
        plain.reset(1)
        _, _, _, info = plain.step([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert not info["violations"]
        # an explicit obs_noise_std param wins over the derived default
        explicit = LocomotionEnv({"embodiment": doc, "obs_noise_std": 0.5})
        assert explicit.obs_noise_std == 0.5
        explicit.close()
    finally:
        env.close()
        plain.close()


def test_locomotion_runner_records_embodiment() -> None:
    pytest.importorskip("mujoco")
    emb = load_embodiment(HUMANOID)
    quiet = Suite("l", "1", 1, [Scenario("loc", "mujoco-locomotion", 1, 3, params={})])
    sc = Runner(quiet, Const(0.0), embodiment=emb).run()
    assert sc["manifest"]["embodiment"]["applied_to"][0]["effects"] == []  # obs_noise not active
    noisy = Suite(
        "l", "1", 1, [Scenario("loc", "mujoco-locomotion", 1, 3, perturbations=("obs_noise",))]
    )
    sc = Runner(noisy, Const(0.0), embodiment=emb).run()
    applied = sc["manifest"]["embodiment"]["applied_to"]
    assert applied[0]["environment"] == "mujoco-locomotion"
    assert sum(e.startswith("obs_noise_std=") for e in applied[0]["effects"]) == 1
    scorecard_mod.validate(sc)
