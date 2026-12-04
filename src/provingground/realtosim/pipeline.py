"""Build and run: bundle to scene directory, scene directory to a scored run (offline)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from provingground.core import Scenario, Suite
from provingground.jcs import canonicalize
from provingground.realtosim.bundle import CaptureBundle
from provingground.realtosim.compose import verify_scene
from provingground.realtosim.importers import IMPORTERS, SceneImporter
from provingground.realtosim.reconstruct import MockReconstructor, Reconstructor
from provingground.realtosim.safe import BundleError, write_file
from provingground.realtosim.scene import SceneAsset

RUN_MANIFEST_VERSION = "0.1.0"
# Thresholds are the starter values of the built-in manipulation-basic suite [VALIDATE].
STARTER_THRESHOLDS = {
    "min_success_rate": 0.8,
    "max_critical_violations": 0,
    "min_robustness_ratio": 0.7,
}


def reconstruct(bundle: CaptureBundle, reconstructor: Reconstructor | None = None) -> SceneAsset:
    """Scene from a bundle: structured sources use ``reconstructor`` (the mock by default),
    file sources use the importer for their format."""
    src = bundle.scene_source
    if src["kind"] == "structured":
        return (reconstructor or MockReconstructor()).reconstruct(bundle)
    importer: SceneImporter = IMPORTERS[src["format"]]()
    return importer.import_scene(bundle)


def build(
    bundle_path: Path | str,
    out: Path | str,
    *,
    reconstructor: Reconstructor | None = None,
    compile_check: bool = True,
) -> dict[str, Any]:
    """Build the scene directory ``out`` from a bundle; return the build report."""
    bundle = CaptureBundle.load(bundle_path)
    scene = reconstruct(bundle, reconstructor)
    report: dict[str, Any] = verify_scene(scene) if compile_check else {"compiled": False}
    scene = SceneAsset(**{**scene.__dict__, "extras": {"verification": report}})
    scene.save(out)
    return {"scene_hash": scene.scene_hash, "directory": str(out), "verification": report}


SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
# Ladder levels (ADR-0012): scene perturbation kinds attached to each. The mapping is a
# suite-author judgement [VALIDATE]: S1 observation and physics-parameter shifts (lighting,
# friction), S4 a changed scene layout (clutter placement).
LADDER_KINDS = {"S1": ("lighting", "friction"), "S4": ("clutter_placement",)}


def suite_name(scene: SceneAsset, chosen: str | None) -> str:
    """The suite name written into the Scorecard.

    The bundle name is never used: it may identify a customer or site. The default is
    ``real-to-sim-`` plus the first 12 hex characters of the scene hash; an operator who wants
    a readable name chooses it explicitly (``--suite-name``, lower-case letters, digits, hyphens).
    """
    if chosen is None:
        return f"real-to-sim-{scene.scene_hash[:12]}"
    if not SLUG.match(chosen):
        raise BundleError("suite name must match [a-z0-9][a-z0-9-]{0,63}")
    return chosen


def _ladder_levels(scene: SceneAsset) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = [{"level": "S0", "description": "The scene as built."}]
    for level, kinds in LADDER_KINDS.items():
        ids = [str(p["name"]) for p in scene.perturbations if p["kind"] in kinds]
        if ids:
            levels.append(
                {
                    "level": level,
                    "description": f"Scene perturbations of kind {', '.join(kinds)}.",
                    "perturbations": [{"id": i} for i in ids],
                }
            )
    if len(levels) < 2:
        raise BundleError(
            "the scene declares no lighting, friction or clutter_placement perturbation to "
            "attach to the shift ladder"
        )
    return levels


def scene_suite(
    scene: SceneAsset,
    scene_dir: Path,
    *,
    episodes: int,
    max_steps: int,
    perturbations: Sequence[str],
    name: str | None = None,
    ladder: bool = False,
) -> tuple[Suite, str]:
    """A suite with one nominal scenario, one per requested scene perturbation (legacy
    mechanism) and, with ``ladder``, a suite v1.1 ``shift_ladder`` on the nominal scenario."""
    declared = {str(p["name"]) for p in scene.perturbations}
    for pname in perturbations:
        if pname not in declared:
            raise BundleError(f"perturbation {pname!r} is not declared by the scene")
    params = {"scene_dir": str(scene_dir), "scene_hash": scene.scene_hash}
    scenarios = [
        Scenario("nominal", "mujoco-scene", episodes, max_steps, (), params),
        *(
            Scenario(f"shift-{n}", "mujoco-scene", episodes, max_steps, (n,), params)
            for n in perturbations
        ),
    ]
    thresholds = {**STARTER_THRESHOLDS, "min_episodes": episodes}
    shift = None
    version = "0.1.0"
    if ladder:
        from provingground.shift import parse_shift_ladder

        shift = parse_shift_ladder(
            {"levels": _ladder_levels(scene), "scenarios": ["nominal"]}, [s.name for s in scenarios]
        )
        version = "1.1.0"
    suite = Suite(
        name=suite_name(scene, name),
        version="0.1.0",
        seed=0,
        scenarios=scenarios,
        thresholds=thresholds,
        description="Pick-and-place in a real-to-sim scene (imported scene; starter thresholds).",
        schema_version=version,
        shift_ladder=shift,
    )
    # The suite hash is over the scene hash, not the (machine-specific) scene path.
    doc = {
        "kind": "pg-realtosim-suite/2",
        "scene_hash": scene.scene_hash,
        "name": suite.name,
        "scenarios": [
            [s.name, s.environment, s.episodes, s.max_steps, list(s.perturbations)]
            for s in scenarios
        ],
        "thresholds": thresholds,
        "ladder": None
        if shift is None
        else [str(lv.level) + ":" + ",".join(lv.perturbation_ids) for lv in shift.levels],
    }
    return suite, hashlib.sha256(canonicalize(doc)).hexdigest()


def run_manifest(scene: SceneAsset, scorecard: dict[str, Any]) -> dict[str, Any]:
    """``run-manifest.json``: a convenience record next to the Scorecard. **Unauthenticated.**

    The authoritative scene record is the Scorecard's ``manifest.scene`` block (Scorecard
    1.1.0, covered by its signature). This file repeats it and adds provenance flags; anyone
    can edit it, so check it against the Scorecard: ``scene.scene_hash`` must equal
    ``manifest.scene.scene_hash``, and ``pg realtosim verify`` recomputes the hash from the scene
    directory. The scene name is deliberately not recorded.
    """
    sc_bytes = canonicalize({k: v for k, v in scorecard.items() if k != "signature"})
    return {
        "realtosim_run_manifest_version": RUN_MANIFEST_VERSION,
        "authenticated": False,
        "scorecard_id": scorecard["scorecard_id"],
        "scorecard_sha256": hashlib.sha256(sc_bytes).hexdigest(),
        "scene": {
            **scene.scorecard_block(),
            "provenance": dict(scene.provenance),
            "defaulted": list(scene.defaulted),
            "simulator": {
                "name": "mujoco",
                "version": scene.extras.get("verification", {}).get("mujoco_version"),
            },
        },
    }


def verify_scorecard_scene(scorecard: Mapping[str, Any], scene_dir: Path | str) -> str:
    """Check that a Scorecard's ``manifest.scene.scene_hash`` matches the scene directory.

    Recomputes the hash from the directory (``SceneAsset.load`` also refuses an edited
    directory) and returns it; raises :class:`BundleError` on any mismatch or if the Scorecard
    has no scene block.
    """
    block = scorecard.get("manifest", {}).get("scene")
    if not isinstance(block, Mapping):
        raise BundleError("the Scorecard has no manifest.scene block")
    scene = SceneAsset.load(scene_dir)
    if block.get("scene_hash") != scene.scene_hash or block != scene.scorecard_block():
        raise BundleError("the Scorecard's scene block does not match the scene directory")
    return scene.scene_hash


def write_json(path: Path, doc: Any) -> None:
    write_file(path.parent, path.name, (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode())
