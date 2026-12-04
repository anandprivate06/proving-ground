"""Real-to-sim (ADR-0017): schema, hostile-input refusals, mock reconstruction, import,
composition, scene hash and the end-to-end sample run.

Pure-Python tests always run; tests that compile a scene need the ``mujoco`` extra and run in
the ``mujoco`` CI job (skipped cleanly without it).
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from provingground.cli import main
from provingground.realtosim import (
    BundleError,
    CaptureBundle,
    MjcfImporter,
    MockReconstructor,
    MockUsdImporter,
    Reconstructor,
    SceneAsset,
    UrdfImporter,
    UsdImporter,
    UsdNotInstalledError,
    build,
    import_scene_file,
    reconstruct,
    validate_capture,
)
from provingground.realtosim import safe as safe_mod
from provingground.realtosim.safe import check_relpath, parse_xml, read_file
from provingground.scorecard import validate

from .conftest import EXAMPLES, ROOT

try:
    importlib.import_module("mujoco")
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover - depends on the installed extras
    HAS_MUJOCO = False

needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")
FIX = Path(__file__).parent / "fixtures" / "realtosim"
SAMPLE = EXAMPLES / "real_to_sim" / "sample_kitchen"
SAMPLE_SCENE_HASH = "ba62f95f673db081a3518b8bf7fed1be703f9ecb9978a7c5398698dcfbdb133f"
AGENT = str(EXAMPLES / "pick_place_agent.py")


def sample_doc() -> dict[str, Any]:
    return json.loads((SAMPLE / "capture.json").read_text())


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_bundle(
    tmp: Path, doc: dict[str, Any], files: dict[str, bytes] | None = None, name: str = "b"
) -> Path:
    root = tmp / name
    root.mkdir()
    (root / "capture.json").write_text(json.dumps(doc))
    for rel, data in (files or {}).items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return root


def file_doc(fmt: str, path: str, **extra: Any) -> dict[str, Any]:
    doc = sample_doc()
    doc["scene"] = {"source": {"kind": "file", "format": fmt, "path": path}, **extra}
    doc["inputs"] = []
    return doc


# -- schema ----------------------------------------------------------------------------------
def test_sample_manifest_validates() -> None:
    validate_capture(sample_doc())


def test_schema_file_published_and_doc_generated() -> None:
    schema = json.loads((ROOT / "schema" / "capture.v0.schema.json").read_text())
    assert schema["$id"].endswith("/capture/v0.json")
    assert (ROOT / "docs" / "reference" / "capture.md").is_file()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("provenance"),
        lambda d: d["provenance"].pop("operator_consent"),
        lambda d: d["provenance"]["pii"].pop("notes"),
        lambda d: d.update(extra=1),
        lambda d: d["provenance"].update(capture_date="04/12/2026"),
        lambda d: d["provenance"]["device"].update(kind="drone"),
        lambda d: d.update(
            inputs=[{"id": "a", "kind": "photo", "path": "/etc/x", "sha256": "0" * 64}]
        ),
        lambda d: d.update(inputs=[{"id": "a", "kind": "photo", "path": "a.jpg", "sha256": "xyz"}]),
        lambda d: d["scene"]["source"]["room"].update(size=[1, 2]),
        lambda d: d["scene"]["source"]["objects"][0].update(size=[1, 2]),
        lambda d: d["scene"]["source"]["objects"][0].update(shape="mesh", size=[1]),
        lambda d: d["scene"]["source"]["objects"][0].update(material="missing"),
        lambda d: d["scene"]["source"]["objects"].append(
            copy.deepcopy(d["scene"]["source"]["objects"][0])
        ),
        lambda d: d["scene"]["source"]["objects"][0].update(id="floor"),
        lambda d: d["scene"]["source"]["room"].update(floor_material="missing"),
        lambda d: d["scene"]["task"].update(object="counter"),
        lambda d: d["scene"]["task"].update(surface="nothing"),
        lambda d: d["scene"]["task"].update(surface="plate"),
        lambda d: d["scene"]["perturbations"][0].pop("scale"),
        lambda d: d["scene"]["perturbations"][0].update(targets=["nothing"]),
        lambda d: d["scene"]["perturbations"][2].update(targets=["table"]),
        lambda d: d["scene"]["perturbations"][2].pop("radius"),
        lambda d: d["scene"]["perturbations"].append(copy.deepcopy(d["scene"]["perturbations"][0])),
        lambda d: d["scene"]["source"]["objects"][3].update(mesh_input="a"),
    ],
)
def test_invalid_manifests_refused(mutate: Any) -> None:
    doc = sample_doc()
    mutate(doc)
    with pytest.raises(BundleError):
        validate_capture(doc)


def test_duplicate_input_ids_refused() -> None:
    doc = sample_doc()
    item = {"id": "a", "kind": "photo", "path": "a.jpg", "sha256": "0" * 64}
    doc["inputs"] = [item, item]
    with pytest.raises(BundleError, match="duplicate input"):
        validate_capture(doc)


def test_consent_false_refused(tmp_path: Path) -> None:
    doc = sample_doc()
    doc["provenance"]["operator_consent"] = False
    with pytest.raises(BundleError, match="consent"):
        CaptureBundle.load(write_bundle(tmp_path, doc))


def test_bad_json_and_missing_manifest(tmp_path: Path) -> None:
    root = tmp_path / "b"
    root.mkdir()
    with pytest.raises(BundleError, match="not found"):
        CaptureBundle.load(root)
    (root / "capture.json").write_text("{nope")
    with pytest.raises(BundleError, match="not valid JSON"):
        CaptureBundle.load(root)
    with pytest.raises(BundleError, match="not a directory"):
        CaptureBundle.load(root / "capture.json")


def test_inputs_hashed_and_checked(tmp_path: Path) -> None:
    media = b"not really a jpeg"
    doc = sample_doc()
    doc["inputs"] = [{"id": "photo_a", "kind": "photo", "path": "p/a.jpg", "sha256": sha(media)}]
    b = CaptureBundle.load(write_bundle(tmp_path, doc, {"p/a.jpg": media}))
    summary = b.provenance_summary()
    assert summary["inputs"] == [
        {"id": "photo_a", "kind": "photo", "sha256": sha(media), "bytes": len(media)}
    ]
    assert "notes" not in json.dumps(summary)  # free-text PII notes never leave the bundle
    doc["inputs"][0]["sha256"] = "0" * 64
    with pytest.raises(BundleError, match="does not match"):
        CaptureBundle.load(write_bundle(tmp_path, doc, {"p/a.jpg": media}, name="c"))
    assert CaptureBundle.load(
        write_bundle(tmp_path, doc, {"p/a.jpg": media}, name="d"), verify_inputs=False
    ).inputs


# -- hostile input ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        "",
        "/etc/passwd",
        "../x",
        "a/../b",
        "a//b",
        "./a",
        "a/.",
        "C:/x",
        "C:x",
        "a\\b",
        "file:///etc/passwd",
        "package://p/m.obj",
        "a\x00b",
        "~/x",
        "a b",
        "é.obj",
        "a" * 300,
        None,
        5,
    ],
)
def test_unsafe_paths_refused(bad: Any) -> None:
    with pytest.raises(BundleError):
        check_relpath(bad)


def test_safe_paths_accepted() -> None:
    assert check_relpath("meshes/part-1.v2.obj") == "meshes/part-1.v2.obj"


def test_symlink_file_and_dir_refused(tmp_path: Path) -> None:
    root = tmp_path / "b"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    (root / "link.obj").symlink_to(secret)
    (root / "real").mkdir()
    (root / "real" / "m.obj").write_text("v")
    (root / "dirlink").symlink_to(root / "real")
    with pytest.raises(BundleError, match="symlink"):
        read_file(root, "link.obj")
    with pytest.raises(BundleError, match="symlink"):
        read_file(root, "dirlink/m.obj")
    assert read_file(root, "real/m.obj") == b"v"


def test_symlink_manifest_refused(tmp_path: Path) -> None:
    root = tmp_path / "b"
    root.mkdir()
    (tmp_path / "other.json").write_text(json.dumps(sample_doc()))
    (root / "capture.json").symlink_to(tmp_path / "other.json")
    with pytest.raises(BundleError, match="symlink"):
        CaptureBundle.load(root)


def test_non_regular_files_refused(tmp_path: Path) -> None:
    root = tmp_path / "b"
    (root / "d").mkdir(parents=True)
    (root / "f").write_text("x")
    with pytest.raises(BundleError, match="not a regular file"):
        read_file(root, "d")
    with pytest.raises(BundleError, match="not a directory"):
        read_file(root, "f/x")
    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "fifo")
        with pytest.raises(BundleError, match="not a regular file"):
            read_file(root, "fifo")


def test_size_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "b"
    root.mkdir()
    (root / "big.bin").write_bytes(b"x" * 100)
    with pytest.raises(BundleError, match="exceeds"):
        read_file(root, "big.bin", max_bytes=10)
    with pytest.raises(BundleError, match="exceeds"):
        safe_mod.hash_file(root, "big.bin", max_bytes=10)
    assert safe_mod.hash_file(root, "big.bin")[1] == 100
    with pytest.raises(BundleError, match="exceeds"):
        parse_xml(b"<a>" + b"x" * 100 + b"</a>", max_bytes=10)
    monkeypatch.setattr(safe_mod, "MAX_XML_ELEMENTS", 3)
    with pytest.raises(BundleError, match="more than"):
        parse_xml(b"<a><b/><b/><b/><b/></a>")


def test_asset_total_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.realtosim import bundle as bundle_mod

    b = CaptureBundle.load(write_bundle(tmp_path, sample_doc(), {"a.bin": b"x" * 20}))
    monkeypatch.setattr(bundle_mod, "MAX_TOTAL_ASSET_BYTES", 30)
    b.read_asset("a.bin")
    with pytest.raises(BundleError, match="in total"):
        b.read_asset("a.bin")


def test_xml_attack_fixtures_refused() -> None:
    for name in ("xxe.xml", "billion_laughs.xml"):
        with pytest.raises(BundleError, match="markup declarations"):
            parse_xml((FIX / name).read_bytes())


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff\xfe<\x00a\x00/\x00>\x00",
        b'<?xml version="1.0" encoding="ISO-8859-1"?><a/>',
        b"<a><b></a>",
        b"<!DOCTYPE a><a/>",
        b"<a/>\x00",
    ],
)
def test_other_xml_refused(raw: bytes) -> None:
    with pytest.raises(BundleError):
        parse_xml(raw)


def test_xml_bom_comment_cdata_ok() -> None:
    root = parse_xml(
        b'\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?><a><!-- c --><![CDATA[x]]></a>'
    )
    assert root.tag == "a"


def test_xml_attacks_refused_through_importer(tmp_path: Path) -> None:
    for name in ("xxe.xml", "billion_laughs.xml"):
        root = write_bundle(
            tmp_path,
            file_doc("mjcf", "scene.xml"),
            {"scene.xml": (FIX / name).read_bytes()},
            name=name[:3],
        )
        with pytest.raises(BundleError, match="markup declarations"):
            reconstruct(CaptureBundle.load(root))


@pytest.mark.parametrize(
    ("xml", "match"),
    [
        ('<mujoco><include file="a.xml"/></mujoco>', "include"),
        ('<mujoco><compiler meshdir="/etc"/></mujoco>', "meshdir"),
        ('<mujoco><compiler texturedir="x"/></mujoco>', "texturedir"),
        ('<mujoco><asset><mesh file="../../etc/passwd"/></asset></mujoco>', "refused"),
        ('<mujoco><asset><mesh file="/etc/passwd"/></asset></mujoco>', "refused"),
        ('<mujoco><asset><texture fileright="http://x/y.png"/></asset></mujoco>', "refused"),
        ('<mujoco><asset><mesh file="missing.obj"/></asset></mujoco>', "not found"),
        ("<other/>", "root element"),
    ],
)
def test_mjcf_import_refusals(tmp_path: Path, xml: str, match: str) -> None:
    root = write_bundle(tmp_path, file_doc("mjcf", "scene.xml"), {"scene.xml": xml.encode()})
    with pytest.raises(BundleError, match=match):
        MjcfImporter().import_scene(CaptureBundle.load(root))


def test_mjcf_mesh_symlink_and_size_refused(tmp_path: Path) -> None:
    xml = b'<mujoco><asset><mesh file="m.obj"/></asset></mujoco>'
    root = write_bundle(tmp_path, file_doc("mjcf", "scene.xml"), {"scene.xml": xml})
    (tmp_path / "outside.obj").write_text("v 0 0 0")
    (root / "m.obj").symlink_to(tmp_path / "outside.obj")
    with pytest.raises(BundleError, match="symlink"):
        MjcfImporter().import_scene(CaptureBundle.load(root))


def test_urdf_import_refusals(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    for body, match in (
        (
            '<robot name="r"><link name="a"><collision><geometry><mesh filename="package://p/m.obj"/></geometry></collision></link></robot>',
            "refused",
        ),
        ('<mujoco><compiler meshdir="/x"/></mujoco>', "root element"),
        ('<robot name="r"><mujoco><compiler meshdir="/x"/></mujoco></robot>', "meshdir"),
    ):
        root = write_bundle(
            tmp_path,
            file_doc("urdf", "r.urdf"),
            {"r.urdf": body.encode()},
            name=str(abs(hash(body))),
        )
        with pytest.raises(BundleError, match=match):
            UrdfImporter().import_scene(CaptureBundle.load(root))


def test_wrong_source_kind_refused(tmp_path: Path) -> None:
    b = CaptureBundle.load(write_bundle(tmp_path, sample_doc()))
    with pytest.raises(BundleError, match="not a MJCF"):
        MjcfImporter().import_scene(b)
    with pytest.raises(BundleError, match="structured"):
        MockReconstructor().reconstruct(
            CaptureBundle.load(
                write_bundle(tmp_path, file_doc("mjcf", "s.xml"), {"s.xml": b"<mujoco/>"}, name="f")
            )
        )


# -- mock reconstruction and hash ------------------------------------------------------------
def test_mock_reconstruction_deterministic_and_matches_golden() -> None:
    a = reconstruct(CaptureBundle.load(SAMPLE))
    b = MockReconstructor().reconstruct(CaptureBundle.load(SAMPLE))
    assert a.mjcf == b.mjcf
    assert a.scene_hash == b.scene_hash == SAMPLE_SCENE_HASH
    assert a.mjcf == (SAMPLE / "scene.mjcf").read_text()
    assert a.provenance["media_used"] is False
    assert "mass not stated" not in " ".join(a.defaulted)


def test_mock_is_a_reconstructor() -> None:
    assert isinstance(MockReconstructor(), Reconstructor)
    assert MockReconstructor.licence == "Apache-2.0"


def test_scene_hash_stable_under_formatting_and_sensitive_to_content(tmp_path: Path) -> None:
    doc = sample_doc()
    reordered = json.loads(json.dumps(doc, sort_keys=True))
    h0 = reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc))).scene_hash
    root = tmp_path / "r"
    root.mkdir()
    (root / "capture.json").write_text(json.dumps(reordered, indent=4))
    assert reconstruct(CaptureBundle.load(root)).scene_hash == h0
    doc["scene"]["source"]["objects"][3]["position"][0] += 0.001
    assert reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc, name="c"))).scene_hash != h0
    doc2 = sample_doc()
    doc2["provenance"]["device"]["model"] = "other"  # provenance is not part of the hash
    assert reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc2, name="d"))).scene_hash == h0


def test_mass_default_reported(tmp_path: Path) -> None:
    doc = sample_doc()
    del doc["scene"]["source"]["objects"][3]["mass"]
    scene = reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc)))
    assert any("block: mass not stated" in d for d in scene.defaulted)


def test_scene_save_load_and_tamper(tmp_path: Path) -> None:
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    scene.save(tmp_path / "s")
    again = SceneAsset.load(tmp_path / "s")
    assert again.scene_hash == scene.scene_hash and again.task == scene.task
    (tmp_path / "s" / "scene.mjcf").write_text(scene.mjcf + "<!-- edit -->")
    with pytest.raises(BundleError, match="hash mismatch"):
        SceneAsset.load(tmp_path / "s")
    (tmp_path / "s" / "scene.json").write_text("[]")
    with pytest.raises(BundleError, match="malformed"):
        SceneAsset.load(tmp_path / "s")
    (tmp_path / "s" / "scene.json").write_text("{nope")
    with pytest.raises(BundleError, match="not readable"):
        SceneAsset.load(tmp_path / "s")


def test_mesh_asset_in_structured_scene(tmp_path: Path) -> None:
    obj = (FIX / "part.obj").read_bytes()
    doc = sample_doc()
    doc["inputs"] = [{"id": "part", "kind": "mesh", "path": "meshes/part.obj", "sha256": sha(obj)}]
    doc["scene"]["source"]["objects"].append(
        {
            "id": "widget",
            "category": "object",
            "shape": "mesh",
            "size": [1.0],
            "position": [0, 0],
            "material": "wood",
            "mesh_input": "part",
        }
    )
    scene = reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc, {"meshes/part.obj": obj})))
    assert scene.asset_hashes == {"meshes/part.obj": sha(obj)}
    assert 'mesh="mesh_widget"' in scene.mjcf
    if HAS_MUJOCO:
        from provingground.realtosim.compose import compile_model

        assert compile_model(scene.mjcf, dict(scene.assets)).nmesh == 1


# -- USD hook --------------------------------------------------------------------------------
def test_usd_not_installed_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pxr", None)  # makes `import pxr` fail
    b = CaptureBundle.load(write_bundle(tmp_path, file_doc("usd", "s.usd"), {"s.usd": b"x"}))
    with pytest.raises(UsdNotInstalledError, match=r"\[verify\]"):
        UsdImporter().import_scene(b)
    with pytest.raises(UsdNotInstalledError):
        reconstruct(b)


def test_usd_installed_still_not_converted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pxr", types.ModuleType("pxr"))
    b = CaptureBundle.load(write_bundle(tmp_path, file_doc("usd", "s.usd"), {"s.usd": b"x"}))
    with pytest.raises(NotImplementedError, match="licence"):
        UsdImporter().import_scene(b)


def test_mock_usd_returns_fixture(tmp_path: Path) -> None:
    b = CaptureBundle.load(write_bundle(tmp_path, file_doc("usd", "s.usd"), {"s.usd": b"x"}))
    scene = MockUsdImporter().import_scene(b)
    assert "pg-usd-fixture" in scene.mjcf and scene.defaulted


def test_usd_dependency_not_declared() -> None:
    text = (ROOT / "pyproject.toml").read_text() + (ROOT / "uv.lock").read_text()
    assert "usd-core" not in text


# -- MJCF / URDF import compiles in MuJoCo ---------------------------------------------------
@needs_mujoco
def test_mjcf_import_compiles(tmp_path: Path) -> None:
    from provingground.realtosim.compose import compile_model, verify_scene

    scene = import_scene_file(FIX / "tiny_scene.xml")
    assert scene.provenance["tool"] == "mujoco-mjcf" and scene.task is None
    assert compile_model(scene.mjcf, dict(scene.assets)).nbody == 2
    report = verify_scene(scene)
    assert report["compiled"] and report["deterministic"] and not report["composed_with_robot"]


@needs_mujoco
def test_urdf_import_compiles_with_mesh(tmp_path: Path) -> None:
    from provingground.realtosim.compose import compile_model

    root = write_bundle(
        tmp_path,
        file_doc("urdf", "robots/tiny.urdf"),
        {
            "robots/tiny.urdf": (FIX / "tiny.urdf").read_bytes(),
            "robots/meshes/part.obj": (FIX / "part.obj").read_bytes(),
        },
    )
    scene = reconstruct(CaptureBundle.load(root))
    assert scene.provenance["tool"] == "mujoco-urdf"
    assert any("URDF carries no contact" in d for d in scene.defaulted)
    model = compile_model(scene.mjcf, dict(scene.assets))
    assert model.njnt == 1 and model.nmesh == 1
    assert list(scene.assets) == ["meshes/part.obj"]  # keyed as the URDF names it


@needs_mujoco
def test_urdf_single_file_and_bad_urdf(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    shutil.copy(FIX / "part.obj", tmp_path / "part.obj")
    (tmp_path / "t.urdf").write_bytes((FIX / "tiny.urdf").read_bytes().replace(b"meshes/", b""))
    assert import_scene_file(tmp_path / "t.urdf").assets.keys() == {"part.obj"}
    (tmp_path / "bad.urdf").write_text("<robot name='x'><link name='a'/><joint/></robot>")
    with pytest.raises(BundleError, match="could not load the URDF"):
        import_scene_file(tmp_path / "bad.urdf")
    with pytest.raises(BundleError, match="cannot tell"):
        import_scene_file(tmp_path / "x.dae")


@needs_mujoco
def test_mjcf_with_mesh_never_reads_outside_assets(tmp_path: Path) -> None:
    from provingground.realtosim.compose import compile_model

    xml = (
        b'<mujoco><asset><mesh name="m" file="meshes/part.obj"/></asset>'
        b'<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>'
    )
    root = write_bundle(
        tmp_path,
        file_doc("mjcf", "scene.xml"),
        {"scene.xml": xml, "meshes/part.obj": (FIX / "part.obj").read_bytes()},
    )
    scene = reconstruct(CaptureBundle.load(root))
    assert compile_model(scene.mjcf, dict(scene.assets)).nmesh == 1
    with pytest.raises(BundleError, match="not provided as an asset"):
        compile_model(scene.mjcf, {})  # not in the assets: MuJoCo must not fall back to disk


@needs_mujoco
def test_compile_errors_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.realtosim import compose

    with pytest.raises(BundleError, match="could not compile"):
        compose.compile_model("<mujoco><bogus/></mujoco>")
    monkeypatch.setattr(compose, "MAX_GEOMS", 1)
    with pytest.raises(BundleError, match="too large"):
        compose.compile_model(
            '<mujoco><worldbody><geom size="1"/><geom size="1"/></worldbody></mujoco>'
        )


# -- composition and the environment ---------------------------------------------------------
@pytest.fixture
def scene_dir(tmp_path: Path) -> Path:
    if not HAS_MUJOCO:
        pytest.skip("needs the mujoco extra")
    out = tmp_path / "scene"
    build(SAMPLE, out)
    return out


@needs_mujoco
def test_build_report_and_files(scene_dir: Path) -> None:
    meta = json.loads((scene_dir / "scene.json").read_text())
    assert meta["scene_hash"] == SAMPLE_SCENE_HASH
    v = meta["extras"]["verification"]
    assert v["compiled"] and v["deterministic"] and v["composed_with_robot"]
    assert not any(p.suffix in {".jpg", ".mp4"} for p in scene_dir.rglob("*"))


@needs_mujoco
def test_build_skip_compile(tmp_path: Path) -> None:
    report = build(SAMPLE, tmp_path / "s", compile_check=False)
    assert report["verification"] == {"compiled": False}


@needs_mujoco
def test_task_frame_and_robot_composition(scene_dir: Path) -> None:
    from provingground.realtosim.compose import compose_mjcf, task_frame

    scene = SceneAsset.load(scene_dir)
    frame = task_frame(scene)
    assert frame.origin == pytest.approx((-0.5, -0.3, 0.75))
    assert frame.object_half == pytest.approx(0.02)
    with pytest.raises(BundleError, match="reserved"):
        compose_mjcf(
            '<mujoco><worldbody><body name="pgrobot_x"/></worldbody></mujoco>', (0, 0, 0), 0.3, 6.0
        )
    with pytest.raises(BundleError, match="root"):
        compose_mjcf("<robot/>", (0, 0, 0), 0.3, 6.0)
    # A scene with no worldbody or actuator section still composes.
    assert "pgrobot_suction" in compose_mjcf("<mujoco/>", (0, 0, 0), 0.3, 6.0)


@needs_mujoco
@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda t: t.update(object="table"), "not a body"),
        (lambda t: t.update(object="nothing"), "not a body"),
        (lambda t: t.update(surface="nothing"), "not a geom or body"),
    ],
)
def test_task_errors(tmp_path: Path, mutate: Any, match: str) -> None:
    from provingground.realtosim.compose import task_frame

    scene = reconstruct(CaptureBundle.load(SAMPLE))
    task = dict(scene.task or {})
    mutate(task)
    bad = with_task(scene, task)
    with pytest.raises(BundleError, match=match):
        task_frame(bad)
    with pytest.raises(BundleError, match="no task"):
        task_frame(with_task(scene, None))


@needs_mujoco
def test_task_object_and_surface_must_be_boxes() -> None:
    from provingground.realtosim.compose import task_frame

    scene = reconstruct(CaptureBundle.load(SAMPLE))
    for key, value in (("object", "mug"), ("surface", "plate")):
        task = {**dict(scene.task or {}), key: value}
        with pytest.raises(BundleError, match="box"):
            task_frame(with_task(scene, task))
    # A surface named by body (imported MJCF) resolves to its first geom.
    xml = (
        '<mujoco><worldbody><body name="desk"><geom type="box" size="1 1 0.4" pos="0 0 0.4"/>'
        '</body><body name="cube" pos="0 0 0.85"><freejoint/>'
        '<geom type="box" size="0.02 0.02 0.02"/></body></worldbody></mujoco>'
    )
    task = {
        "type": "pick_place",
        "object": "cube",
        "surface": "desk",
        "target_offset": [0.1, 0],
        "workspace": 0.3,
        "tolerance": 0.03,
    }
    with pytest.raises(BundleError, match="free body"):
        task_frame(SceneAsset("d", xml, {}, {"task": {**task, "object": "desk"}}, {}))
    desk = SceneAsset("d", xml, {}, {"task": task}, {})
    assert task_frame(desk).origin == pytest.approx((0, 0, 0.8))
    bad = SceneAsset(
        "d",
        xml.replace('<body name="desk">', '<body name="desk">').replace(
            'type="box" size="1 1 0.4"', 'type="sphere" size="1"'
        ),
        {},
        {"task": task},
        {},
    )
    with pytest.raises(BundleError, match="surface must be a box"):
        task_frame(bad)


def with_task(scene: SceneAsset, task: dict[str, Any] | None) -> SceneAsset:
    """The scene with a different (hashed) task."""
    return SceneAsset(**{**scene.__dict__, "description": {**scene.description, "task": task}})


def make_env(scene_dir: Path, **extra: Any) -> Any:
    from provingground.realtosim.env import SceneEnv

    return SceneEnv({"scene_dir": str(scene_dir), **extra})


@needs_mujoco
def test_env_observation_in_task_frame(scene_dir: Path) -> None:
    env = make_env(scene_dir)
    obs = env.reset(1)
    assert obs["object"][2] == pytest.approx(0.02, abs=1e-3)
    assert obs["target"] == [0.15, 0.0, 0.0]
    assert obs["suction_contact"] is False
    assert env.reset(1) == obs  # same seed, same observation
    assert env.reset(2) != obs
    assert env.scene_provenance["scene_hash"] == SAMPLE_SCENE_HASH
    assert env.declared_safety_rules({}) == frozenset(env.safety_rules)
    _, _, done, info = env.step([0, 0, 0, 0])
    assert done is False and info["violations"] == []


@needs_mujoco
def test_env_param_errors(scene_dir: Path, tmp_path: Path) -> None:
    from provingground.realtosim.env import SceneEnv

    with pytest.raises(ValueError, match="scene_dir"):
        SceneEnv({})
    with pytest.raises(BundleError, match="scene_hash"):
        make_env(scene_dir, scene_hash="0" * 64)
    with pytest.raises(ValueError, match="force_severity"):
        make_env(scene_dir, force_severity="bad")
    notask = reconstruct(CaptureBundle.load(SAMPLE))
    notask = with_task(notask, None)
    notask.save(tmp_path / "nt")
    with pytest.raises(BundleError, match="no task"):
        make_env(tmp_path / "nt")


@needs_mujoco
def test_env_invalid_action_and_violations(scene_dir: Path) -> None:
    env = make_env(scene_dir)
    env.reset(0)
    _, _, _, info = env.step("nope")
    assert {"rule": "invalid_action", "severity": "low"} in info["violations"]
    _, _, _, info = env.step([float("nan")] * 4)
    assert info["violations"][0]["rule"] == "invalid_action"
    # Full speed to the workspace edge trips the velocity rule and then the joint limit.
    rules: set[str] = set()
    for _ in range(80):
        _, _, _, info = env.step([1, 0, 0, 0])
        rules |= {v["rule"] for v in info["violations"]}
    assert {"excessive_velocity", "joint_limit"} <= rules


@needs_mujoco
def test_env_scene_collision_rule(tmp_path: Path) -> None:
    doc = sample_doc()
    doc["scene"]["source"]["objects"].append(
        {
            "id": "jar",
            "category": "object",
            "shape": "box",
            "size": [0.08, 0.08, 0.2],
            "position": [-0.4, -0.2],
            "base_z": 0.75,
            "material": "ceramic",
            "mass": 1.0,
        }
    )
    build(write_bundle(tmp_path, doc), tmp_path / "s")
    env = make_env(tmp_path / "s")
    env.reset(0)
    rules: set[str] = set()
    for _ in range(120):  # drive the gripper over the jar, then down into it
        obs = env._obs()
        ee = obs["ee"]
        vx, vy = 6 * (0.1 - ee[0]), 6 * (0.1 - ee[1])
        vz = 1.0 if abs(ee[0] - 0.1) < 0.02 and abs(ee[1] - 0.1) < 0.02 else 0.0
        _, _, _, info = env.step([vx, vy, -vz, 0])
        rules |= {v["rule"] for v in info["violations"]}
    assert "robot_scene_collision" in rules


@needs_mujoco
def test_perturbations_apply_and_do_not_compound(scene_dir: Path) -> None:
    import numpy as np

    env = make_env(scene_dir)
    mj = env._mj
    blk = mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_GEOM, "block")
    base_f = float(env.model.geom_friction[blk, 0])
    base_l = env.model.light_diffuse.copy()
    env.apply_perturbation("low_friction")
    env.apply_perturbation("low_friction")
    assert env.model.geom_friction[blk, 0] == pytest.approx(base_f * 0.1)
    env.apply_perturbation("dim_lights")
    assert np.allclose(env.model.light_diffuse, base_l * 0.5)
    assert env.model.geom_friction[blk, 0] == pytest.approx(base_f * 0.1)  # still active
    with pytest.raises(ValueError, match="does not support"):
        env.apply_perturbation("nope")

    plate = mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_BODY, "plate")
    qa = int(env.model.jnt_qposadr[env.model.body_jntadr[plate]])
    nominal = make_env(scene_dir)
    nominal.reset(3)
    p0 = nominal.data.qpos[qa : qa + 2].copy()
    env.apply_perturbation("shuffled_clutter")
    env.reset(3)
    p1 = env.data.qpos[qa : qa + 2].copy()
    assert 0 < float(np.linalg.norm(p1 - p0)) <= 0.05 + 1e-9
    env.reset(3)
    assert np.allclose(env.data.qpos[qa : qa + 2], p1)  # seeded


@needs_mujoco
def test_reference_agent_solves_nominal_and_every_perturbation(scene_dir: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("pp_agent", AGENT)
    assert spec and spec.loader
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    for pert in (None, "low_friction", "dim_lights", "shuffled_clutter"):
        env = make_env(scene_dir)
        if pert:
            env.apply_perturbation(pert)
        agent.reset(0)
        obs = env.reset(0)
        done, info = False, {}
        for _ in range(300):
            obs, _, done, info = env.step(agent.act(obs))
            if done:
                break
        assert info["success"], pert


# -- end to end ------------------------------------------------------------------------------
@needs_mujoco
def test_cli_build_and_run_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["realtosim", "build", str(SAMPLE), "--out", str(tmp_path / "s")]) == 0
    assert SAMPLE_SCENE_HASH in capsys.readouterr().out
    out = tmp_path / "run"
    argv = [
        "realtosim",
        "run",
        str(SAMPLE),
        "--agent",
        AGENT,
        "--out",
        str(out),
        "--episodes",
        "2",
        "--perturbation",
        "low_friction",
    ]
    assert main(argv) == 0
    sc = json.loads((out / "scorecard.json").read_text())
    validate(sc)
    assert sc["summary"]["verdict"] == "pass"
    assert [r["scenario"] for r in sc["results"]] == ["nominal", "shift-low_friction"]
    assert sc["manifest"]["environments"][0]["name"] == "mujoco-scene"
    man = json.loads((out / "run-manifest.json").read_text())
    assert man["scene"]["scene_hash"] == SAMPLE_SCENE_HASH
    assert man["scorecard_id"] == sc["scorecard_id"]
    assert man["authenticated"] is False
    assert sc["schema_version"] == "1.1.0"
    assert sc["manifest"]["scene"]["scene_hash"] == SAMPLE_SCENE_HASH  # bound into the Scorecard
    assert sc["manifest"]["scene"] == {k: man["scene"][k] for k in sc["manifest"]["scene"]}
    assert "sample-kitchen" not in json.dumps(sc)  # the bundle name is not published
    text = (out / "scorecard.json").read_text() + (out / "run-manifest.json").read_text()
    assert "hand-authored" in text and "PII" not in text  # hashes and flags, not free text
    assert main(["validate", str(out / "scorecard.json")]) == 0
    # A second run gives the same scene hash and the same deterministic scorecard content.
    out2 = tmp_path / "run2"
    assert main([*argv[:6], str(out2), *argv[7:]]) == 0
    from provingground.runner import deterministic_view

    sc2 = json.loads((out2 / "scorecard.json").read_text())
    a, b = deterministic_view(sc), deterministic_view(sc2)
    assert (
        a["results"] == b["results"] and a["manifest"]["suite_hash"] == b["manifest"]["suite_hash"]
    )


@needs_mujoco
def test_cli_run_refuses_urls_and_unknown_perturbation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "realtosim",
                "run",
                str(SAMPLE),
                "--agent",
                "https://x.example/a",
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 1
    )
    assert "offline" in capsys.readouterr().err
    assert (
        main(
            [
                "realtosim",
                "run",
                str(SAMPLE),
                "--agent",
                AGENT,
                "--out",
                str(tmp_path / "o"),
                "--perturbation",
                "nope",
            ]
        )
        == 1
    )
    assert "not declared" in capsys.readouterr().err


def test_cli_build_refuses_hostile_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = write_bundle(
        tmp_path, file_doc("mjcf", "scene.xml"), {"scene.xml": (FIX / "xxe.xml").read_bytes()}
    )
    assert (
        main(["realtosim", "build", str(root), "--out", str(tmp_path / "o"), "--skip-compile"]) == 1
    )
    assert "markup declarations" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_build_skip_compile_without_mujoco_needed(tmp_path: Path) -> None:
    assert (
        main(["realtosim", "build", str(SAMPLE), "--out", str(tmp_path / "o"), "--skip-compile"])
        == 0
    )
    assert SceneAsset.load(tmp_path / "o").scene_hash == SAMPLE_SCENE_HASH


# -- privacy: offline by construction ---------------------------------------------------------
def test_package_has_no_network_or_telemetry_imports() -> None:
    forbidden = (
        "socket",
        "ssl",
        "urllib",
        "http",
        "httpx",
        "requests",
        "aiohttp",
        "smtplib",
        "ftplib",
        "xmlrpc",
        "sentry_sdk",
        "mixpanel",
        "posthog",
    )
    src = ROOT / "src" / "provingground" / "realtosim"
    for path in src.glob("*.py"):
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                mod = stripped.split()[1].split(".")[0]
                assert mod not in forbidden, f"{path.name}: {stripped}"


def test_cli_without_mujoco_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mujoco", None)  # makes `import mujoco` fail
    assert main(["realtosim", "build", str(SAMPLE), "--out", str(tmp_path / "o")]) == 2
    assert "mujoco" in capsys.readouterr().err
    argv = ["realtosim", "run", str(SAMPLE), "--agent", AGENT, "--out", str(tmp_path / "r")]
    assert main(argv) == 2
