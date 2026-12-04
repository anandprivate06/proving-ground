"""Capture bundle: the inputs of a real-to-sim build (ADR-0017).

A bundle is a directory holding ``capture.json`` (schema ``schema/capture.v0.schema.json``)
and the files it references by relative path. Loading validates the manifest, refuses a
bundle without operator consent, and hashes every declared input (streaming; raw media is
never loaded into memory or copied anywhere) and compares it with the declared SHA-256.
Only hashes travel on to the scene build and run manifest.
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
    MAX_TOTAL_ASSET_BYTES,
    MAX_TOTAL_INPUT_BYTES,
    MAX_XML_BYTES,
    BundleError,
    bundle_root,
    check_relpath,
    check_unique_paths,
    hash_file,
    read_file,
    sha256_hex,
)
from provingground.schemas import load_json_schema

SCHEMA_FILE = "capture.v0.schema.json"
MANIFEST_NAME = "capture.json"
MAX_MANIFEST_BYTES = MAX_XML_BYTES


def validate_capture(doc: object) -> dict[str, Any]:
    """Validate a capture manifest against the schema and its cross-field rules."""
    schema = load_json_schema(SCHEMA_FILE)
    try:
        jsonschema.Draft202012Validator(schema).validate(doc)
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "<root>"
        raise BundleError(f"capture manifest invalid at {where}: {exc.message[:300]}") from exc
    assert isinstance(doc, dict)
    ids = [i["id"] for i in doc.get("inputs", [])]
    if len(set(ids)) != len(ids):
        raise BundleError("capture manifest: duplicate input ids")
    paths = [i["path"] for i in doc.get("inputs", [])]
    if len(set(paths)) != len(paths):
        raise BundleError("capture manifest: duplicate input paths")
    check_unique_paths(paths)
    scene = doc["scene"]
    src = scene["source"]
    if src["kind"] == "structured":
        _validate_structured(doc, src, scene)
    names = [p["name"] for p in scene.get("perturbations", [])]
    if len(set(names)) != len(names):
        raise BundleError("capture manifest: duplicate perturbation names")
    return doc


def _validate_structured(doc: Mapping[str, Any], src: Mapping[str, Any], scene: Any) -> None:
    objs = {o["id"]: o for o in src["objects"]}
    if len(objs) != len(src["objects"]):
        raise BundleError("capture manifest: duplicate object ids")
    reserved = {"floor", "wall_n", "wall_s", "wall_e", "wall_w"}
    if reserved & objs.keys():
        raise BundleError(f"capture manifest: object ids {sorted(reserved & objs.keys())} reserved")
    mats = src["materials"]
    for key in ("floor_material", "wall_material"):
        if src["room"][key] not in mats:
            raise BundleError(f"capture manifest: room {key} {src['room'][key]!r} is not defined")
    input_kinds = {i["id"]: i["kind"] for i in doc.get("inputs", [])}
    for o in objs.values():
        if o["material"] not in mats:
            raise BundleError(f"capture manifest: object {o['id']!r} material is not defined")
        n = len(o["size"])
        want = {"box": 3, "cylinder": 2, "sphere": 1, "mesh": 1}[o["shape"]]
        if n != want:
            raise BundleError(f"capture manifest: object {o['id']!r} needs {want} size values")
        if o["shape"] == "mesh":
            if input_kinds.get(o.get("mesh_input")) != "mesh":
                raise BundleError(f"capture manifest: object {o['id']!r} needs a mesh_input")
        elif "mesh_input" in o:
            raise BundleError(f"capture manifest: object {o['id']!r} mesh_input needs shape mesh")
    task = scene.get("task")
    if task is not None:
        if task["object"] not in objs or not objs[task["object"]].get("movable", False):
            raise BundleError("capture manifest: task.object must be a movable object")
        if task["surface"] not in objs:
            raise BundleError("capture manifest: task.surface must be an object id")
        if objs[task["object"]]["shape"] != "box" or objs[task["surface"]]["shape"] != "box":
            raise BundleError("capture manifest: task object and surface must be boxes")
    for p in scene.get("perturbations", []):
        for t in p.get("targets", []):
            if t not in objs:
                raise BundleError(f"capture manifest: perturbation target {t!r} is unknown")
        if p["kind"] in {"lighting", "friction"} and "scale" not in p:
            raise BundleError(f"capture manifest: perturbation {p['name']!r} needs a scale")
        if p["kind"] == "clutter_placement":
            if "radius" not in p or not p.get("targets"):
                raise BundleError(f"perturbation {p['name']!r} needs a radius and targets")
            if any(not objs[t].get("movable", False) for t in p["targets"]):
                raise BundleError(f"perturbation {p['name']!r} targets must be movable objects")


@dataclass(frozen=True)
class CaptureInput:
    id: str
    kind: str
    path: str
    sha256: str
    bytes: int


@dataclass
class CaptureBundle:
    """A loaded, validated and hash-checked capture bundle."""

    root: Path
    document: dict[str, Any]
    inputs: dict[str, CaptureInput]
    _asset_budget: int = field(default=0, repr=False)

    @classmethod
    def load(cls, path: Path | str, *, verify_inputs: bool = True) -> CaptureBundle:
        root = bundle_root(Path(path))
        raw = read_file(root, MANIFEST_NAME, max_bytes=MAX_MANIFEST_BYTES)
        try:
            doc = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise BundleError(f"capture.json is not valid JSON: {str(exc)[:200]}") from exc
        validate_capture(doc)
        if doc["provenance"]["operator_consent"] is not True:
            raise BundleError(
                "operator_consent is false: a bundle without recorded consent is not processed"
            )
        if len(doc.get("inputs", [])) > MAX_ASSET_COUNT:
            raise BundleError("too many inputs")
        inputs: dict[str, CaptureInput] = {}
        total = 0
        for item in doc.get("inputs", []):
            check_relpath(item["path"])
            if verify_inputs:
                digest, size = hash_file(root, item["path"])
                total += size
                if total > MAX_TOTAL_INPUT_BYTES:
                    raise BundleError(f"inputs exceed {MAX_TOTAL_INPUT_BYTES} bytes in total")
                if digest != item["sha256"]:
                    raise BundleError(f"input {item['id']!r} does not match its declared sha256")
            else:
                digest, size = item["sha256"], 0
            inputs[item["id"]] = CaptureInput(item["id"], item["kind"], item["path"], digest, size)
        return cls(root, doc, inputs)

    @classmethod
    def single_file(cls, root: Path, fmt: str, filename: str) -> CaptureBundle:
        """A synthetic bundle for one scene file. It records **no consent and no PII review**:
        ``operator_consent`` is ``None`` and the provenance is labelled ``imported-file``.
        Not produced by :meth:`load`; only :func:`import_scene_file` uses it."""
        return cls(
            root=root,
            document={
                "name": "single-file",
                "provenance": {"source": "imported-file", "operator_consent": None},
                "scene": {"source": {"kind": "file", "format": fmt, "path": filename}},
            },
            inputs={},
        )

    @property
    def name(self) -> str:
        return str(self.document["name"])

    @property
    def scene_source(self) -> dict[str, Any]:
        return dict(self.document["scene"]["source"])

    @property
    def manifest_sha256(self) -> str:
        """SHA-256 of the JCS form of capture.json (stable under whitespace and key order)."""
        return sha256_hex(canonicalize(self.document))

    def read_asset(self, rel: str) -> bytes:
        """Read a scene asset (mesh, MJCF, URDF), counting it against the total budget."""
        data = read_file(self.root, rel, max_bytes=MAX_ASSET_BYTES)
        self._asset_budget += len(data)
        if self._asset_budget > MAX_TOTAL_ASSET_BYTES:
            raise BundleError(f"scene assets exceed {MAX_TOTAL_ASSET_BYTES} bytes in total")
        return data

    def provenance_summary(self) -> dict[str, Any]:
        """Provenance for the build and run manifest: hashes and flags, no free text, no media."""
        p = self.document["provenance"]
        if p.get("source") == "imported-file":
            return {
                "source": "imported-file",
                "capture_manifest_sha256": None,
                "operator_consent": None,
                "consent_status": "not recorded: single-file import, treat as untrusted",
                "inputs": [],
            }
        return {
            "source": "capture-bundle",
            "capture_manifest_sha256": self.manifest_sha256,
            "capture_date": p["capture_date"],
            "device": dict(p["device"]),
            "operator_consent": True,
            "contains_identifiable_people": p["pii"]["contains_identifiable_people"],
            "inputs": [
                {"id": i.id, "kind": i.kind, "sha256": i.sha256, "bytes": i.bytes}
                for i in self.inputs.values()
            ],
        }
