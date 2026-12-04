"""Build and run: bundle to scene directory, scene directory to a scored run (offline)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from provingground.core import Scenario, Suite
from provingground.jcs import canonicalize
from provingground.realtosim.bundle import CaptureBundle
from provingground.realtosim.compose import verify_scene
from provingground.realtosim.importers import IMPORTERS, SceneImporter
from provingground.realtosim.reconstruct import MockReconstructor, Reconstructor
from provingground.realtosim.safe import BundleError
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


def scene_suite(
    scene: SceneAsset,
    scene_dir: Path,
    *,
    episodes: int,
    max_steps: int,
    perturbations: Sequence[str],
) -> tuple[Suite, str]:
    """A suite with one nominal scenario plus one per requested scene perturbation."""
    declared = {str(p["name"]) for p in scene.perturbations}
    for name in perturbations:
        if name not in declared:
            raise BundleError(f"perturbation {name!r} is not declared by the scene")
    params = {"scene_dir": str(scene_dir), "scene_hash": scene.scene_hash}
    scenarios = [
        Scenario("nominal", "mujoco-scene", episodes, max_steps, (), params),
        *(
            Scenario(f"shift-{n}", "mujoco-scene", episodes, max_steps, (n,), params)
            for n in perturbations
        ),
    ]
    suite = Suite(
        name=f"real-to-sim-{scene.name}"[:64],
        version="0.1.0",
        seed=0,
        scenarios=scenarios,
        thresholds={**STARTER_THRESHOLDS, "min_episodes": episodes},
        description="Pick-and-place in a real-to-sim scene (imported scene; starter thresholds).",
    )
    # The suite hash is over the scene hash, not the (machine-specific) scene path.
    doc = {
        "kind": "pg-realtosim-suite/1",
        "scene_hash": scene.scene_hash,
        "scenarios": [
            [s.name, s.environment, s.episodes, s.max_steps, list(s.perturbations)]
            for s in scenarios
        ],
        "thresholds": dict(suite.thresholds),
    }
    return suite, hashlib.sha256(canonicalize(doc)).hexdigest()


def run_manifest(scene: SceneAsset, scorecard: dict[str, Any]) -> dict[str, Any]:
    """The run manifest: scene provenance beside the Scorecard (which has no field for it).

    Pending Scorecard 1.1.0: when the Scorecard manifest gains an optional scene field, this
    block moves there unchanged. Only hashes of the capture inputs appear; no raw media.
    """
    sc_bytes = canonicalize({k: v for k, v in scorecard.items() if k != "signature"})
    return {
        "realtosim_run_manifest_version": RUN_MANIFEST_VERSION,
        "scorecard_id": scorecard["scorecard_id"],
        "scorecard_sha256": hashlib.sha256(sc_bytes).hexdigest(),
        "scene": {
            "scene_hash": scene.scene_hash,
            "scene_hash_algorithm": "sha256 over JCS (pg-scene-hash/1)",
            "name": scene.name,
            "mjcf_sha256": scene.mjcf_sha256,
            "assets": scene.asset_hashes,
            "provenance": dict(scene.provenance),
            "defaulted": list(scene.defaulted),
            "simulator": {
                "name": "mujoco",
                "version": scene.extras.get("verification", {}).get("mujoco_version"),
            },
        },
        "pending": "Scorecard 1.1.0 manifest field for scene provenance",
    }


def write_json(path: Path, doc: Any) -> None:
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
