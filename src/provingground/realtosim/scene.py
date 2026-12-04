"""``SceneAsset``: a simulation scene built from a capture, plus its provenance and hash.

The scene hash is SHA-256 over the RFC 8785 (JCS) form of ``{hash_version, description,
mjcf_sha256, assets}``: the canonical scene description (the structured manifest or the source
file hash, the task and the perturbations), the hash of the generated or imported MJCF, and
the hash of every asset by path. Provenance (tool, versions, capture hashes) is stored beside
it and is not part of the hash, so the same scene built by a newer tool version keeps its hash
when its content is unchanged. The hash goes into the run manifest, not the Scorecard (the
published Scorecard v0 and v1 schemas have no field for it; pending Scorecard 1.1.0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from provingground.jcs import canonicalize
from provingground.realtosim.safe import (
    MAX_ASSET_BYTES,
    MAX_ASSET_COUNT,
    MAX_XML_BYTES,
    BundleError,
    bundle_root,
    check_relpath,
    read_file,
    sha256_hex,
)

HASH_VERSION = "pg-scene-hash/1"
BUILD_VERSION = "0.1.0"
SCENE_JSON = "scene.json"
SCENE_MJCF = "scene.mjcf"


@dataclass(frozen=True)
class SceneAsset:
    name: str
    mjcf: str
    """Scene MJCF text without a robot; meshes are referenced by keys of ``assets``."""
    assets: Mapping[str, bytes]
    description: Mapping[str, Any]
    task: Mapping[str, Any] | None
    perturbations: tuple[Mapping[str, Any], ...]
    provenance: Mapping[str, Any]
    defaulted: tuple[str, ...] = ()
    """Values the importer filled in because the source did not state them (reported)."""
    extras: Mapping[str, Any] = field(default_factory=dict)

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

    def metadata(self) -> dict[str, Any]:
        return {
            "scene_build_version": BUILD_VERSION,
            "name": self.name,
            "scene_hash": self.scene_hash,
            "scene_hash_algorithm": f"sha256 over JCS ({HASH_VERSION})",
            "mjcf_sha256": self.mjcf_sha256,
            "assets": self.asset_hashes,
            "description": dict(self.description),
            "task": None if self.task is None else dict(self.task),
            "perturbations": [dict(p) for p in self.perturbations],
            "provenance": dict(self.provenance),
            "defaulted": list(self.defaulted),
            "extras": dict(self.extras),
        }

    def save(self, out: Path | str) -> Path:
        """Write ``scene.json``, ``scene.mjcf`` and ``assets/`` into ``out`` (created)."""
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / SCENE_MJCF).write_text(self.mjcf, encoding="utf-8")
        for rel, data in self.assets.items():
            check_relpath(rel)
            dest = out_dir / "assets" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (out_dir / SCENE_JSON).write_text(
            json.dumps(self.metadata(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
        assets = {
            check_relpath(rel): read_file(root, f"assets/{rel}", max_bytes=MAX_ASSET_BYTES)
            for rel in meta["assets"]
        }
        scene = cls(
            name=str(meta["name"]),
            mjcf=mjcf,
            assets=assets,
            description=meta["description"],
            task=meta.get("task"),
            perturbations=tuple(meta.get("perturbations", ())),
            provenance=meta.get("provenance", {}),
            defaulted=tuple(meta.get("defaulted", ())),
            extras=meta.get("extras", {}),
        )
        if scene.scene_hash != meta.get("scene_hash"):
            raise BundleError("scene hash mismatch: the scene directory was modified")
        return scene
