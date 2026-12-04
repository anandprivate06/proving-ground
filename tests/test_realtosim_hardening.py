"""Regression tests for the review of PR #42 (real-to-sim): file-access escapes, scene hash
coverage, Scorecard binding, consent, hard links and races, privacy and caps."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import jsonschema
import pytest

from provingground.cli import main
from provingground.realtosim import (
    BundleError,
    CaptureBundle,
    MjcfImporter,
    SceneAsset,
    build,
    compose,
    import_scene_file,
    reconstruct,
)
from provingground.realtosim import bundle as bundle_mod
from provingground.realtosim import safe as safe_mod
from provingground.realtosim.pipeline import suite_name, verify_scorecard_scene
from provingground.realtosim.safe import (
    check_relpath,
    check_unique_paths,
    file_references,
    parse_xml,
    read_file,
    write_file,
)
from provingground.scorecard import load_schema, validate

from .conftest import EXAMPLES
from .test_realtosim import (
    AGENT,
    FIX,
    SAMPLE,
    file_doc,
    needs_mujoco,
    sample_doc,
    sha,
    write_bundle,
)


def mjcf_bundle(
    tmp: Path, xml: str, files: dict[str, bytes] | None = None, name: str = "m"
) -> Path:
    return write_bundle(
        tmp, file_doc("mjcf", "scene.xml"), {"scene.xml": xml.encode(), **(files or {})}, name=name
    )


# -- 1. CRITICAL: MuJoCo must not read files outside the in-memory assets ------------------------
@pytest.mark.parametrize(
    ("xml", "match"),
    [
        ('<mujoco><asset><model name="s" file="sub.xml"/></asset></mujoco>', "<model>"),
        (
            '<mujoco><worldbody><attach model="s" body="b" prefix="p"/></worldbody></mujoco>',
            "<attach>",
        ),
        ('<mujoco><include file="/etc/hostname"/></mujoco>', "<include>"),
        (
            '<mujoco><compiler meshdir="/tmp/x"/><asset><mesh file="part.obj"/></asset></mujoco>',
            "meshdir",
        ),
        ('<mujoco><compiler assetdir="/tmp/x"/></mujoco>', "assetdir"),
        ('<mujoco><extension><plugin library="/tmp/evil.so"/></extension></mujoco>', "library"),
        ('<mujoco><asset><mesh file="/etc/hostname"/></asset></mujoco>', "refused"),
        ('<mujoco><asset><hfield file="../../etc/hostname"/></asset></mujoco>', "refused"),
        ('<mujoco><asset><skin file="C:/x"/></asset></mujoco>', "refused"),
    ],
)
def test_nested_models_includes_and_dirs_refused_everywhere(
    tmp_path: Path, xml: str, match: str
) -> None:
    root = parse_xml(xml.encode())
    with pytest.raises(BundleError, match=match):
        file_references(root)
    with pytest.raises(BundleError, match=match):
        compose.verify_references(xml, {})
    with pytest.raises(BundleError, match=match):
        MjcfImporter().import_scene(CaptureBundle.load(mjcf_bundle(tmp_path, xml)))


@needs_mujoco
def test_compile_model_itself_refuses_the_reported_exploit(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "part.obj").write_bytes((FIX / "part.obj").read_bytes())
    nested = (
        '<mujoco><asset><model name="sub" file="sub.xml"/></asset><worldbody>'
        '<body name="b"><geom size="1"/></body><attach model="sub" body="b" prefix="p_"/>'
        "</worldbody></mujoco>"
    )
    sub = f'<mujoco><compiler meshdir="{outside}"/><asset><mesh file="part.obj"/></asset></mujoco>'
    with pytest.raises(BundleError, match="<model>"):
        compose.compile_model(nested, {"sub.xml": sub.encode()})
    with pytest.raises(BundleError, match="meshdir"):
        compose.compile_model(sub, {})
    with pytest.raises(BundleError, match="<include>"):
        compose.compile_model('<mujoco><include file="/etc/hostname"/></mujoco>', {})


def test_missing_asset_keys_fail_before_mujoco_sees_them() -> None:
    xml = '<mujoco><asset><mesh name="m" file="part.obj"/></asset></mujoco>'
    with pytest.raises(BundleError, match="not provided as an asset"):
        compose.verify_references(xml, {})
    compose.verify_references(xml, {"part.obj": b""})
    # Case matters: a differently-cased key is not the file MuJoCo would be asked for.
    with pytest.raises(BundleError, match="not provided as an asset"):
        compose.verify_references(xml, {"PART.obj": b""})


def test_empty_cwd_context_restores_the_directory(tmp_path: Path) -> None:
    before = os.getcwd()
    with compose.empty_cwd():
        assert os.listdir(".") == [] and os.getcwd() != before
    assert os.getcwd() == before
    with pytest.raises(RuntimeError), compose.empty_cwd():
        raise RuntimeError("boom")
    assert os.getcwd() == before


@needs_mujoco
def test_compile_runs_in_an_empty_cwd_even_if_screening_is_bypassed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth: with the screen disabled, a file in the process's directory is still
    not found by MuJoCo's disk fallback."""
    (tmp_path / "part.obj").write_bytes((FIX / "part.obj").read_bytes())
    monkeypatch.chdir(tmp_path)
    xml = (
        '<mujoco><asset><mesh name="m" file="part.obj"/></asset>'
        '<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>'
    )
    monkeypatch.setattr(compose, "verify_references", lambda *a, **k: None)
    with pytest.raises(BundleError, match="could not compile"):
        compose.compile_model(xml, {})
    assert os.getcwd() == str(tmp_path)  # restored even after a failed compile


@needs_mujoco
def test_urdf_conversion_obeys_the_same_rules(tmp_path: Path) -> None:
    urdf = (FIX / "tiny.urdf").read_bytes()
    bad = urdf.replace(
        b'<robot name="tiny">', b'<robot name="tiny"><mujoco><compiler meshdir="/tmp"/></mujoco>'
    )
    root = write_bundle(
        tmp_path,
        file_doc("urdf", "r.urdf"),
        {"r.urdf": bad, "meshes/part.obj": (FIX / "part.obj").read_bytes()},
    )
    with pytest.raises(BundleError, match="meshdir"):
        reconstruct(CaptureBundle.load(root))


# -- 2. HIGH: the scene hash covers the task and the perturbations -------------------------------
def test_hash_changes_with_task_and_perturbations(tmp_path: Path) -> None:
    h0 = reconstruct(CaptureBundle.load(SAMPLE)).scene_hash
    doc = sample_doc()
    doc["scene"]["task"]["tolerance"] = 0.2
    assert reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc, name="a"))).scene_hash != h0
    doc = sample_doc()
    doc["scene"]["perturbations"][0]["scale"] = 0.9
    assert reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc, name="b"))).scene_hash != h0
    doc = sample_doc()
    doc["scene"]["perturbations"].pop()
    assert reconstruct(CaptureBundle.load(write_bundle(tmp_path, doc, name="c"))).scene_hash != h0
    # File sources too.
    xml = '<mujoco><worldbody><geom size="1"/></worldbody></mujoco>'
    base = file_doc(
        "mjcf", "scene.xml", perturbations=[{"name": "p", "kind": "friction", "scale": 0.5}]
    )
    other = copy.deepcopy(base)
    other["scene"]["perturbations"][0]["scale"] = 0.6
    a = reconstruct(
        CaptureBundle.load(write_bundle(tmp_path, base, {"scene.xml": xml.encode()}, name="d"))
    )
    b = reconstruct(
        CaptureBundle.load(write_bundle(tmp_path, other, {"scene.xml": xml.encode()}, name="e"))
    )
    assert a.scene_hash != b.scene_hash


def test_runtime_task_and_perturbations_come_only_from_the_hashed_description(
    tmp_path: Path,
) -> None:
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    assert scene.task == scene.description["task"]
    assert scene.perturbations[0]["scale"] == scene.description["perturbations"][0]["scale"]
    out = tmp_path / "s"
    scene.save(out)
    meta_path = out / "scene.json"
    meta = json.loads(meta_path.read_text())

    # The reported attack: edit low_friction.scale and task.tolerance in scene.json.
    edited = copy.deepcopy(meta)
    edited["perturbations"][0]["scale"] = 5.0
    edited["task"]["tolerance"] = 0.25
    meta_path.write_text(json.dumps(edited))
    with pytest.raises(BundleError, match="differ from the hashed scene"):
        SceneAsset.load(out)

    # Editing the hashed description as well changes the hash: refused.
    edited["description"]["perturbations"][0]["scale"] = 5.0
    edited["description"]["task"]["tolerance"] = 0.25
    meta_path.write_text(json.dumps(edited))
    with pytest.raises(BundleError, match="hash mismatch"):
        SceneAsset.load(out)

    # A malformed task in the description is refused by the schema, not by a KeyError later.
    bad = copy.deepcopy(meta)
    del bad["description"]["task"]["workspace"]
    meta_path.write_text(json.dumps(bad))
    with pytest.raises(BundleError, match="task or perturbation invalid"):
        SceneAsset.load(out)


def test_hash_version_bumped_and_in_the_hashed_document() -> None:
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    assert scene.hash_document()["hash_version"] == "pg-scene-hash/2"
    assert "perturbations" in scene.hash_document()["description"]


@needs_mujoco
def test_tampered_scene_json_never_reaches_the_environment(tmp_path: Path) -> None:
    from provingground.realtosim.env import SceneEnv

    out = tmp_path / "s"
    build(SAMPLE, out)
    meta = json.loads((out / "scene.json").read_text())
    meta["task"]["tolerance"] = 0.25
    (out / "scene.json").write_text(json.dumps(meta))
    with pytest.raises(BundleError):
        SceneEnv({"scene_dir": str(out)})


# -- 3. MED: the scene is bound into the Scorecard -----------------------------------------------
@needs_mujoco
def test_scene_block_in_the_scorecard_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert (
        main(
            [
                "realtosim",
                "run",
                str(SAMPLE),
                "--agent",
                AGENT,
                "--out",
                str(out),
                "--episodes",
                "1",
            ]
        )
        == 0
    )
    sc = json.loads((out / "scorecard.json").read_text())
    validate(sc)
    block = sc["manifest"]["scene"]
    assert sc["schema_version"] == "1.1.0" and block["hash_version"] == "pg-scene-hash/2"
    assert set(block) <= {
        "scene_hash",
        "hash_version",
        "mjcf_sha256",
        "assets",
        "source_kind",
        "tool",
        "tool_version",
        "capture_manifest_sha256",
        "inputs",
    }
    assert main(["realtosim", "verify", str(out / "scorecard.json"), str(out / "scene")]) == 0
    assert "matches" in capsys.readouterr().out
    assert verify_scorecard_scene(sc, out / "scene") == block["scene_hash"]
    # A Scorecard whose scene block was edited no longer matches the directory.
    forged = copy.deepcopy(sc)
    forged["manifest"]["scene"]["scene_hash"] = "0" * 64
    with pytest.raises(BundleError, match="does not match"):
        verify_scorecard_scene(forged, out / "scene")
    forged = copy.deepcopy(sc)
    forged["manifest"]["scene"]["tool_version"] = "9"
    with pytest.raises(BundleError, match="does not match"):
        verify_scorecard_scene(forged, out / "scene")
    no_scene = copy.deepcopy(sc)
    del no_scene["manifest"]["scene"]
    with pytest.raises(BundleError, match=r"no manifest\.scene"):
        verify_scorecard_scene(no_scene, out / "scene")
    (out / "scorecard.json").write_text(json.dumps(forged))
    assert main(["realtosim", "verify", str(out / "scorecard.json"), str(out / "scene")]) == 1
    # The run manifest says it is unauthenticated and its scene matches the signed block.
    man = json.loads((out / "run-manifest.json").read_text())
    assert man["authenticated"] is False and man["scene"]["scene_hash"] == block["scene_hash"]


def test_scene_block_schema_is_closed() -> None:
    schema = load_schema("1.1.0")
    scene = schema["properties"]["manifest"]["properties"]["scene"]
    assert scene["additionalProperties"] is False
    props = scene["properties"]
    for forbidden in ("name", "device", "media", "path", "notes"):
        assert forbidden not in props
    v = jsonschema.Draft202012Validator(
        {
            "$ref": "#/properties/manifest/properties/scene",
            **{k: schema[k] for k in ("$defs", "properties")},
        }
    )
    good = {
        "scene_hash": "a" * 64,
        "hash_version": "pg-scene-hash/2",
        "mjcf_sha256": "b" * 64,
        "assets": {},
        "source_kind": "structured",
        "tool": "t",
        "tool_version": "1",
    }
    v.validate(good)
    for bad in (
        {**good, "name": "my-customer-site"},
        {**good, "scene_hash": "xyz"},
        {**good, "source_kind": "other"},
        {k: x for k, x in good.items() if k != "tool"},
    ):
        with pytest.raises(jsonschema.ValidationError):
            v.validate(bad)


@needs_mujoco
def test_runner_refuses_a_scene_run_with_scorecard_v0(tmp_path: Path) -> None:
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
    from provingground.realtosim.pipeline import scene_suite
    from provingground.runner import Runner

    build(SAMPLE, tmp_path / "s")
    scene = SceneAsset.load(tmp_path / "s")
    suite, h = scene_suite(scene, tmp_path / "s", episodes=1, max_steps=5, perturbations=())
    agent = GymnasiumPolicyAgent(AGENT)
    with pytest.raises(ValueError, match="scorecard_version v1"):
        Runner(suite, agent, suite_hash=h, scorecard_version="v0").run()
    agent.close()


@needs_mujoco
def test_ladder_attaches_scene_perturbations(tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert (
        main(
            [
                "realtosim",
                "run",
                str(SAMPLE),
                "--agent",
                AGENT,
                "--out",
                str(out),
                "--episodes",
                "1",
                "--ladder",
            ]
        )
        == 0
    )
    sc = json.loads((out / "scorecard.json").read_text())
    validate(sc)
    levels = {lv["level"]: lv for lv in sc["results"][0]["shift_levels"]}
    assert set(levels) == {"S0", "S1", "S4"}
    assert levels["S1"]["perturbation_ids"] == ["low_friction", "dim_lights"]
    assert levels["S4"]["perturbation_ids"] == ["shuffled_clutter"]
    assert sc["manifest"]["shift_ladder"]["levels"] == ["S0", "S1", "S4"]


@needs_mujoco
def test_ladder_needs_attachable_perturbations(tmp_path: Path) -> None:
    doc = sample_doc()
    doc["scene"]["perturbations"] = []
    root = write_bundle(tmp_path, doc)
    assert (
        main(
            [
                "realtosim",
                "run",
                str(root),
                "--agent",
                AGENT,
                "--out",
                str(tmp_path / "o"),
                "--ladder",
            ]
        )
        == 1
    )


# -- 4. MED: single-file imports record no consent ------------------------------------------------
def test_single_file_import_does_not_fabricate_consent() -> None:
    scene = import_scene_file(FIX / "tiny_scene.xml")
    p = scene.provenance
    assert p["source"] == "imported-file" and p["operator_consent"] is None
    assert "not recorded" in p["consent_status"]
    assert "capture_date" not in p and "device" not in p and "contains_identifiable_people" not in p
    assert "untrusted" in p["label"]
    assert "capture_manifest_sha256" not in scene.scorecard_block()


# -- 5. MED: hard links, races, output symlinks ----------------------------------------------------
def test_hard_linked_files_refused(tmp_path: Path) -> None:
    root = tmp_path / "b"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    os.link(outside, root / "linked.obj")
    with pytest.raises(BundleError, match="hard-linked"):
        read_file(root, "linked.obj")
    with pytest.raises(BundleError, match="hard-linked"):
        safe_mod.hash_file(root, "linked.obj")


def test_symlink_swapped_in_between_check_and_open_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "b"
    (root / "d").mkdir(parents=True)
    (root / "d" / "f.obj").write_text("inside")
    outside = tmp_path / "out"
    outside.mkdir()
    (outside / "f.obj").write_text("OUTSIDE")
    real = safe_mod._require_dir_fd

    def swap() -> None:  # runs after the path check, before the directory walk
        real()
        (root / "d" / "f.obj").unlink()
        (root / "d").rmdir()
        (root / "d").symlink_to(outside)

    monkeypatch.setattr(safe_mod, "_require_dir_fd", swap)
    with pytest.raises(BundleError, match="symlink"):
        read_file(root, "d/f.obj")


def test_file_swapped_for_symlink_after_check_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "b"
    root.mkdir()
    (root / "f.obj").write_text("inside")
    (tmp_path / "o.txt").write_text("OUTSIDE")
    real = safe_mod._require_dir_fd

    def swap() -> None:
        real()
        (root / "f.obj").unlink()
        (root / "f.obj").symlink_to(tmp_path / "o.txt")

    monkeypatch.setattr(safe_mod, "_require_dir_fd", swap)
    with pytest.raises(BundleError, match="symlink"):
        read_file(root, "f.obj")


def test_save_does_not_follow_symlinks_in_the_output_dir(tmp_path: Path) -> None:
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out = tmp_path / "out"
    out.mkdir()
    (out / "scene.mjcf").symlink_to(victim)
    with pytest.raises(BundleError, match="cannot write"):
        scene.save(out)
    assert victim.read_text() == "keep"
    # An assets/ directory that is a symlink to elsewhere.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(BundleError):
        write_file_through_linked_dir(tmp_path, elsewhere)
    assert list(elsewhere.iterdir()) == []
    # The output directory itself is a symlink.
    link = tmp_path / "link"
    link.symlink_to(elsewhere)
    with pytest.raises(BundleError, match="symlink"):
        scene.save(link)
    assert list(elsewhere.iterdir()) == []


def write_file_through_linked_dir(tmp: Path, elsewhere: Path) -> None:
    root = tmp / "o2"
    root.mkdir()
    (root / "assets").symlink_to(elsewhere)
    write_file(root, "assets/m.obj", b"x")


def test_save_refuses_hard_linked_targets_and_writes_normally(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out = tmp_path / "out"
    out.mkdir()
    os.link(victim, out / "scene.mjcf")
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    with pytest.raises(BundleError, match="hard-linked"):
        scene.save(out)
    assert victim.read_text() == "keep"
    fresh = scene.save(tmp_path / "fresh")
    assert SceneAsset.load(fresh).scene_hash == scene.scene_hash
    scene.save(fresh)  # overwriting its own regular files is fine


# -- 6. privacy -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model",
    ["John Smith's phone\nat 12 Some Street", "x" * 65, "", "<script>", "name@example.com"],
)
def test_device_model_is_restricted(model: str) -> None:
    doc = sample_doc()
    doc["provenance"]["device"]["model"] = model
    with pytest.raises(BundleError):
        bundle_mod.validate_capture(doc)
    doc["provenance"]["device"]["model"] = "Phone Model-X (2026) v1.2"
    bundle_mod.validate_capture(doc)


def test_suite_name_never_uses_the_bundle_name(tmp_path: Path) -> None:
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    assert scene.name == "sample-kitchen"
    default = suite_name(scene, None)
    assert default == f"real-to-sim-{scene.scene_hash[:12]}" and "kitchen" not in default
    assert suite_name(scene, "my-pilot-1") == "my-pilot-1"
    for bad in ("Has Space", "UPPER", "-x", "x" * 65, ""):
        with pytest.raises(BundleError):
            suite_name(scene, bad)


@needs_mujoco
def test_explicit_suite_name_is_used_and_bundle_name_is_not(tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert (
        main(
            [
                "realtosim",
                "run",
                str(SAMPLE),
                "--agent",
                AGENT,
                "--out",
                str(out),
                "--episodes",
                "1",
                "--suite-name",
                "pilot-a",
            ]
        )
        == 0
    )
    text = (out / "scorecard.json").read_text() + (out / "run-manifest.json").read_text()
    assert json.loads((out / "scorecard.json").read_text())["suite"]["name"] == "pilot-a"
    assert "sample-kitchen" not in text


# -- 7. caps, names -------------------------------------------------------------------------------
def test_asset_count_cap_matches_the_schema() -> None:
    schema = json.loads((EXAMPLES.parent / "schema" / "capture.v0.schema.json").read_text())
    assert safe_mod.MAX_ASSET_COUNT == schema["properties"]["inputs"]["maxItems"]
    doc = sample_doc()
    doc["inputs"] = [
        {"id": f"i{n}", "kind": "photo", "path": f"p{n}.jpg", "sha256": "0" * 64}
        for n in range(257)
    ]
    with pytest.raises(BundleError):
        bundle_mod.validate_capture(doc)


def test_total_hashed_bytes_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = sample_doc()
    files = {f"p{n}.bin": b"x" * 10 for n in range(3)}
    doc["inputs"] = [
        {"id": f"p{n}", "kind": "photo", "path": f"p{n}.bin", "sha256": sha(b"x" * 10)}
        for n in range(3)
    ]
    root = write_bundle(tmp_path, doc, files)
    assert CaptureBundle.load(root)
    monkeypatch.setattr(bundle_mod, "MAX_TOTAL_INPUT_BYTES", 25)
    with pytest.raises(BundleError, match="in total"):
        CaptureBundle.load(root)


@pytest.mark.parametrize("bad", ["a.obj.", "dir./a.obj", "nul", "NUL.txt", "dir/COM1.obj", "lpt9"])
def test_non_portable_names_refused(bad: str) -> None:
    with pytest.raises(BundleError):
        check_relpath(bad)


def test_case_collisions_refused(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="differ only by case"):
        check_unique_paths(["meshes/A.obj", "meshes/a.obj"])
    check_unique_paths(["a.obj", "a.obj", "b.obj"])
    doc = sample_doc()
    doc["inputs"] = [
        {"id": "a", "kind": "photo", "path": "A.jpg", "sha256": "0" * 64},
        {"id": "b", "kind": "photo", "path": "a.jpg", "sha256": "0" * 64},
    ]
    with pytest.raises(BundleError, match="differ only by case"):
        bundle_mod.validate_capture(doc)
    xml = (
        '<mujoco><asset><mesh name="a" file="A.obj"/><mesh name="b" file="a.obj"/></asset></mujoco>'
    )
    obj = (FIX / "part.obj").read_bytes()
    root = mjcf_bundle(tmp_path, xml, {"A.obj": obj, "a.obj": obj})
    with pytest.raises(BundleError, match="differ only by case"):
        MjcfImporter().import_scene(CaptureBundle.load(root))


def test_duplicate_input_paths_refused() -> None:
    doc = sample_doc()
    item = {"kind": "photo", "path": "a.jpg", "sha256": "0" * 64}
    doc["inputs"] = [{"id": "a", **item}, {"id": "b", **item}]
    with pytest.raises(BundleError, match="duplicate input paths"):
        bundle_mod.validate_capture(doc)


def test_too_many_scene_assets_refused() -> None:
    assets = {f"m{n}.obj": b"" for n in range(257)}
    scene = reconstruct(CaptureBundle.load(SAMPLE))
    with pytest.raises(BundleError, match="too many"):
        SceneAsset(**{**scene.__dict__, "assets": assets})
