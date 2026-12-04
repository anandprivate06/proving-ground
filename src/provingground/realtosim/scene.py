"""``SceneAsset``: a simulation scene built from a capture, plus its provenance and hash.

The scene hash is SHA-256 over the RFC 8785 (JCS) form of ``{hash_version, description,
mjcf_sha256, assets}``: the canonical scene description (the structured manifest or the source
file hash, the **complete task and the complete list of perturbations**), the hash of the
generated or imported MJCF, and the hash of every asset by path. The runtime task and
perturbations are read from the hashed ``description`` only: ``task`` and ``perturbations`` are
properties of it, and copies in ``scene.json`` that disagree are refused on load.

Provenance (tool, versions, capture hashes) is stored beside the hash and is not part of it, so
the same scene built by a newer tool version keeps its hash when its content is unchanged. The
hash goes into the Scorecard ``manifest.scene`` block (Scorecard 1.1.0) and the run manifest.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from provingground.jcs import canonicalize
from provingground.realtosim.safe import (
    MAX_ASSET_BYTES,
    MAX_ASSET_COUNT,
    MAX_XML_BYTES,
    BundleError,
    bundle_root,
    check_relpath,
    check_unique_paths,
    read_file,
    sha256_hex,
    write_file,
)
from provingground.schemas import load_json_schema

HASH_VERSION = "pg-scene-hash/2"
BUILD_VERSION = "0.1.0"
SCENE_JSON = "scene.json"
SCENE_MJCF = "scene.mjcf"


def _validate_parts(description: Mapping[str, Any]) -> None:
    """The task and perturbations in a description must match the capture schema."""
    schema = load_json_schema("capture.v0.schema.json")
    defs = schema["$defs"]
    try:
        task = description.get("task")
        if task is not None:
            jsonschema.Draft202012Validator({"$ref": "#/$defs/task", "$defs": defs}).validate(task)
        for p in description.get("perturbations", ()):
            jsonschema.Draft202012Validator(
                {"$ref": "#/$defs/perturbation", "$defs": defs}
            ).validate(p)
    except jsonschema.ValidationError as exc:
        raise BundleError(f"scene task or perturbation invalid: {exc.message[:200]}") from exc


@dataclass(frozen=True)
class SceneAsset:
    name: str
    mjcf: str
    """Scene MJCF text without a robot; meshes are referenced by keys of ``assets``."""
    assets: Mapping[str, bytes]
    description: Mapping[str, Any]
    """Hashed: source, ``task`` (or None) and ``perturbations`` (a list)."""
    provenance: Mapping[str, Any]
    defaulted: tuple[str, ...] = ()
    """Values the importer filled in because the source did not state them (reported)."""
    extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.assets) > MAX_ASSET_COUNT:
            raise BundleError("too many assets")
        check_unique_paths(self.assets)
        _validate_parts(self.description)

    @property
    def task(self) -> Mapping[str, Any] | None:
        """The runtime task; always the hashed one."""
        task = self.description.get("task")
        return None if task is None else dict(task)

    @property
    def perturbations(self) -> tuple[Mapping[str, Any], ...]:
        """The runtime perturbations; always the hashed ones."""
        return tuple(dict(p) for p in self.description.get("perturbations", ()))

    @property
    def asset_hashes(self) -> dict[str, str]:
        return {k: sha256_hex(v) for k, v in sorted(self.assets.items())}

    @property
    def mjcf_sha256(self) -> str:
        return sha256_hex(self.mjcf.encode("utf-8"))

    def hash_document(self) -> dict[str, Any]:
        return {
            "hash_version": HASH_VERSION,
            "description": dict(self.description),
            "mjcf_sha256": self.mjcf_sha256,
            "assets": self.asset_hashes,
        }

    @property
    def scene_hash(self) -> str:
        return sha256_hex(canonicalize(self.hash_document()))

    def scorecard_block(self) -> dict[str, Any]:
        """``manifest.scene`` of a Scorecard 1.1.0: hashes and labels only. No scene name, no
        device, no media, no free text."""
        src = self.description["source"]
        block: dict[str, Any] = {
            "scene_hash": self.scene_hash,
            "hash_version": HASH_VERSION,
            "mjcf_sha256": self.mjcf_sha256,
            "assets": self.asset_hashes,
            "source_kind": src["format"] if src.get("kind") == "file" else src["kind"],
            "tool": str(self.provenance.get("tool", "unknown")),
            "tool_version": str(self.provenance.get("tool_version", "unknown")),
        }
        cap = self.provenance.get("capture_manifest_sha256")
        if cap:
            block["capture_manifest_sha256"] = cap
        inputs = [
            {"id": i["id"], "kind": i["kind"], "sha256": i["sha256"]}
            for i in self.provenance.get("inputs", ())
        ]
        if inputs:
            block["inputs"] = inputs
        return block

    def metadata(self) -> dict[str, Any]:
        return {
            "scene_build_version": BUILD_VERSION,
            "name": self.name,
            "scene_hash": self.scene_hash,
            "scene_hash_algorithm": f"sha256 over JCS ({HASH_VERSION})",
            "mjcf_sha256": self.mjcf_sha256,
            "assets": self.asset_hashes,
            "description": dict(self.description),
            "task": self.task,
            "perturbations": [dict(p) for p in self.perturbations],
            "provenance": dict(self.provenance),
            "defaulted": list(self.defaulted),
            "extras": dict(self.extras),
        }

    def save(self, out: Path | str) -> Path:
        """Write ``scene.json``, ``scene.mjcf`` and ``assets/`` into ``out`` (created)."""
        out_dir = Path(out)
        write_file(out_dir, SCENE_MJCF, self.mjcf.encode("utf-8"))
        for rel, data in self.assets.items():
            write_file(out_dir, f"assets/{rel}", data)
        write_file(
            out_dir,
            SCENE_JSON,
            (json.dumps(self.metadata(), indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        return out_dir

    @classmethod
    def load(cls, directory: Path | str) -> SceneAsset:
        """Load a built scene directory and recompute its hash; a mismatch is refused."""
        root = bundle_root(Path(directory))
        try:
            meta = json.loads(read_file(root, SCENE_JSON, max_bytes=MAX_XML_BYTES))
            mjcf = read_file(root, SCENE_MJCF, max_bytes=MAX_XML_BYTES).decode("utf-8")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError(f"scene directory is not readable: {str(exc)[:200]}") from exc
        if not isinstance(meta, dict) or not isinstance(meta.get("assets"), dict):
            raise BundleError("scene.json is malformed")
        if len(meta["assets"]) > MAX_ASSET_COUNT:
            raise BundleError("too many assets")
        check_unique_paths(meta["assets"])
        assets = {
            check_relpath(rel): read_file(root, f"assets/{rel}", max_bytes=MAX_ASSET_BYTES)
            for rel in meta["assets"]
        }
        scene = cls(
            name=str(meta["name"]),
            mjcf=mjcf,
            assets=assets,
            description=meta["description"],
            provenance=meta.get("provenance", {}),
            defaulted=tuple(meta.get("defaulted", ())),
            extras=meta.get("extras", {}),
        )
        if scene.scene_hash != meta.get("scene_hash"):
            raise BundleError("scene hash mismatch: the scene directory was modified")
        # The copies in scene.json are informational; they are never used at run time. If they
        # disagree with the hashed description the directory was edited: refuse.
        if meta.get("task") != scene.task or meta.get("perturbations") != [
            dict(p) for p in scene.perturbations
        ]:
            raise BundleError("scene.json task or perturbations differ from the hashed scene")
        return scene
